from __future__ import annotations

from pathlib import Path

import numpy as np

from ch4.diagnostics import record_metric, summarize_metrics
from ch4.algorithms.runtime import _compute_cached_layer_ratio, _estimate_pull_time_ms
from foundation.contracts.runtime import ReconfigurationAction, ReconfigurationActionType

from ch4.algorithms.actor_critic import MLP, RolloutBuffer, RolloutTransition, RunningRewardNormalizer, TORCH_AVAILABLE, compute_gae_grouped, masked_categorical

if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F
    import torch.optim as optim
else:  # pragma: no cover - optional dependency
    torch = None
    F = None
    optim = None


class ContainerMigrationAgent:
    def __init__(self, *, config):
        self.config = config
        self.num_nodes: int | None = None
        self.top_k: int = int(getattr(config, "container_top_k_nodes", 8))
        self.no_op_index: int = self.top_k
        self.evaluation_mode = False
        self.last_migration_time: dict[int, float] = {}
        self.rollout_buffer = RolloutBuffer()
        self.actor = None
        self.critic = None
        self.actor_optimizer = None
        self.critic_optimizer = None
        self.actor_scheduler = None
        self.critic_scheduler = None
        self.update_step = 0
        self.total_episodes: int = int(getattr(config, "episodes", 200))
        self.current_episode: int = 0
        self._reward_normalizer = RunningRewardNormalizer(clip=5.0)
        self._pending_rollouts: dict[int, dict[str, object]] = {}
        self._checkpoint_payload: dict[str, object] | None = None
        self._training_metrics: dict[str, list[float]] = {}
        self._training_update_count = 0
        self._last_action_priorities: dict[tuple[str, str, int, int], float] = {}
        self._current_tick_id: float = 0.0

    def decide(self, state, context, *, service_id: str | None = None, cloud_guidance=None) -> tuple[ReconfigurationAction, ...]:
        self._last_action_priorities.clear()
        if self.num_nodes is None:
            self.num_nodes = len(context.runtime.edge_nodes)
        if self.config.force_rule_based or not TORCH_AVAILABLE:
            return tuple(self._rule_based_actions(state, context, service_id=service_id))

        obs_batch = getattr(state, "migration_actor_obs_batch", {}) or {}
        candidate_map = getattr(state, "migration_candidate_map", {}) or {}
        if getattr(self.config, "use_cloud_guidance", False):
            obs_batch = self._augment_obs_with_cloud_guidance(obs_batch, state, cloud_guidance)
        sample_obs = next(iter(obs_batch.values()), None)
        if sample_obs is None:
            return ()
        actor_dim = len(sample_obs)
        critic_dim = len(self._build_critic_observation(state))
        self._ensure_networks(actor_dim=actor_dim, critic_dim=critic_dim)
        if self.actor is None or self.critic is None:
            return tuple(self._rule_based_actions(state, context, service_id=service_id))

        self._current_tick_id = float(getattr(context.simpy_env, "now", 0.0))
        device = self._device()
        critic_obs = self._build_critic_observation(state)
        critic_tensor = torch.as_tensor(critic_obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            critic_value = float(self.critic(critic_tensor).item())

        action_dim = self.top_k + 1
        actions: list[ReconfigurationAction] = []
        self._pending_rollouts.clear()
        for instance_observation in state.snapshot.instances.values():
            if service_id is not None and instance_observation.service_id != service_id:
                continue
            if not self._can_migrate(instance_observation.instance_id, float(context.simpy_env.now)):
                continue
            inst_id = int(instance_observation.instance_id)
            actor_obs = obs_batch.get(inst_id)
            if actor_obs is None:
                continue
            actor_obs = np.asarray(actor_obs, dtype=np.float32)
            candidates = candidate_map.get(inst_id, ())

            action_mask = self._build_topk_action_mask(candidates)
            actor_tensor = torch.as_tensor(actor_obs, dtype=torch.float32, device=device).unsqueeze(0)
            mask_tensor = torch.as_tensor(action_mask, dtype=torch.float32, device=device).unsqueeze(0)
            logits = self.actor(actor_tensor)
            if self.evaluation_mode:
                temperature = max(float(getattr(self.config, "eval_temperature", 0.5)), 0.01)
                scaled_logits = logits / temperature
                dist = masked_categorical(scaled_logits, mask_tensor)
                sampled_action = dist.sample()
            else:
                dist = masked_categorical(logits, mask_tensor)
                sampled_action = dist.sample()
            log_prob = dist.log_prob(sampled_action)
            action_index = int(sampled_action.item())
            logits_np = logits.squeeze(0).detach().cpu().numpy()
            priority = float(logits_np[action_index] - logits_np[self.no_op_index])

            self._pending_rollouts[inst_id] = {
                "actor_obs": actor_obs,
                "critic_obs": np.asarray(critic_obs, dtype=np.float32),
                "action": np.asarray([action_index], dtype=np.int64),
                "log_prob": np.asarray([float(log_prob.item())], dtype=np.float32),
                "value": np.asarray([critic_value], dtype=np.float32),
                "action_mask": np.asarray(action_mask, dtype=np.float32),
                "candidates": candidates,
            }

            if action_index == self.no_op_index or priority <= 0.0:
                continue

            target_node_id = int(candidates[action_index]) if action_index < len(candidates) else -1
            if target_node_id < 0:
                continue
            action = ReconfigurationAction(
                action_type=ReconfigurationActionType.MOVE,
                service_id=instance_observation.service_id,
                instance_id=inst_id,
                source_node_id=int(instance_observation.node_id),
                target_node_id=target_node_id,
            )
            self._store_action_priority(action, priority)
            actions.append(action)
        return tuple(actions)

    def update(self, state, actions, reward, next_state, done, context=None, reward_by_instance=None):
        if self.config.force_rule_based or not TORCH_AVAILABLE or not self._pending_rollouts:
            return
        executed_by_instance = {int(action.instance_id): action for action in actions if action.instance_id is not None}
        tick_id = self._current_tick_id

        for instance_id, payload in list(self._pending_rollouts.items()):
            executed_action = executed_by_instance.get(instance_id)
            effective_action, effective_log_prob = self._effective_rollout_action(payload, executed_action=executed_action)
            did_migrate = executed_action is not None
            if reward_by_instance is None:
                instance_reward = float(reward)
            else:
                instance_reward = float(reward_by_instance.get(int(instance_id), reward))
            if did_migrate:
                self.last_migration_time[int(instance_id)] = float(getattr(context.simpy_env, "now", 0.0) if context is not None else 0.0)

            self._reward_normalizer.update(instance_reward)
            normed_reward = self._reward_normalizer.normalize(instance_reward)

            self.rollout_buffer.append(
                RolloutTransition(
                    actor_obs=np.asarray(payload["actor_obs"], dtype=np.float32),
                    critic_obs=np.asarray(payload["critic_obs"], dtype=np.float32),
                    action=effective_action,
                    log_prob=effective_log_prob,
                    value=np.asarray(payload["value"], dtype=np.float32),
                    reward=float(normed_reward),
                    done=bool(done),
                    action_mask=np.asarray(payload["action_mask"], dtype=np.float32),
                    tick_id=tick_id,
                )
            )
        self._pending_rollouts.clear()
        if len(self.rollout_buffer) >= int(self.config.rollout_horizon_steps) or done:
            self._ppo_update(next_state=next_state, done=done)
            self.rollout_buffer.clear()

    def reset(self):
        self._pending_rollouts.clear()
        self.rollout_buffer.clear()
        self.last_migration_time.clear()
        self._last_action_priorities.clear()

    def set_eval_mode(self, enabled: bool = True) -> None:
        self.evaluation_mode = bool(enabled)

    def finalize_episode(self, final_state, context=None) -> None:
        _ = context
        self.current_episode += 1
        if self.config.force_rule_based or not TORCH_AVAILABLE:
            self._pending_rollouts.clear()
            self.rollout_buffer.clear()
            return
        if self.rollout_buffer:
            self._ppo_update(next_state=final_state, done=True)
            self.rollout_buffer.clear()
        self._pending_rollouts.clear()

    def action_priority(self, action) -> float:
        return float(self._last_action_priorities.get(self._action_key(action), 0.0))

    def training_diagnostics(self, reset: bool = False) -> dict[str, float | int | None]:
        diagnostics = {"update_count": int(self._training_update_count)}
        diagnostics.update(summarize_metrics(self._training_metrics))
        if reset:
            self._training_metrics.clear()
            self._training_update_count = 0
        return diagnostics

    def save_model(self, path: Path) -> None:
        if not TORCH_AVAILABLE or self.actor is None or self.critic is None:
            return
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "num_nodes": self.num_nodes,
                "top_k": self.top_k,
                "update_step": self.update_step,
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict() if self.actor_optimizer is not None else None,
                "critic_optimizer": self.critic_optimizer.state_dict() if self.critic_optimizer is not None else None,
            },
            target,
        )

    def load_model(self, path: Path) -> None:
        if not TORCH_AVAILABLE:
            return
        source = Path(path)
        if not source.exists():
            return
        self._checkpoint_payload = torch.load(source, map_location="cpu")
        self.num_nodes = int(self._checkpoint_payload.get("num_nodes", self.num_nodes or 0))
        loaded_top_k = self._checkpoint_payload.get("top_k")
        if loaded_top_k is not None:
            self.top_k = int(loaded_top_k)
            self.no_op_index = self.top_k

    def _build_topk_action_mask(self, candidates: tuple[int, ...]) -> np.ndarray:
        action_dim = self.top_k + 1
        mask = np.zeros(action_dim, dtype=np.float32)
        for i in range(min(len(candidates), self.top_k)):
            if int(candidates[i]) >= 0:
                mask[i] = 1.0
        mask[self.no_op_index] = 1.0
        return mask

    def _ensure_networks(self, *, actor_dim: int, critic_dim: int) -> None:
        if self.actor is not None and self.critic is not None:
            return
        if not TORCH_AVAILABLE:
            return
        action_dim = self.top_k + 1
        hidden_dim = int(getattr(self.config, "container_hidden_dim", self.config.hidden_dim))
        self.actor = MLP(actor_dim, hidden_dim, action_dim)
        self.critic = MLP(critic_dim, hidden_dim, 1)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=float(self.config.learning_rate))
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=float(self.config.learning_rate))
        min_lr = float(getattr(self.config, "min_learning_rate", 1e-5))
        if getattr(self.config, "lr_schedule", "cosine") == "cosine":
            ticks_per_ep = max(int(getattr(self.config, "episode_time_ms", 60000)) // max(int(getattr(self.config, "container_decision_interval_ms", 2000)), 1), 1)
            avg_instances = max(int(float(getattr(self.config, "num_services", 12)) * float(getattr(self.config, "target_instances_per_service", 2.5))), 1)
            samples_per_ep = ticks_per_ep * avg_instances
            updates_per_ep = max(samples_per_ep // max(int(getattr(self.config, "rollout_horizon_steps", 256)), 1), 1) + 1
            estimated_total_updates = max(self.total_episodes * updates_per_ep, 1)
            self.actor_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.actor_optimizer,
                T_max=estimated_total_updates,
                eta_min=min_lr,
            )
            self.critic_scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.critic_optimizer,
                T_max=estimated_total_updates,
                eta_min=min_lr,
            )
        device = self._device()
        self.actor.to(device)
        self.critic.to(device)
        if self._checkpoint_payload:
            self.actor.load_state_dict(self._checkpoint_payload["actor"])
            self.critic.load_state_dict(self._checkpoint_payload["critic"])
            if self.actor_optimizer is not None and self._checkpoint_payload.get("actor_optimizer"):
                self.actor_optimizer.load_state_dict(self._checkpoint_payload["actor_optimizer"])
            if self.critic_optimizer is not None and self._checkpoint_payload.get("critic_optimizer"):
                self.critic_optimizer.load_state_dict(self._checkpoint_payload["critic_optimizer"])
            self.update_step = int(self._checkpoint_payload.get("update_step", 0))
            self._checkpoint_payload = None

    def _build_critic_observation(self, state) -> np.ndarray:
        critic_obs = getattr(state, "global_critic_state", None)
        if critic_obs:
            return np.asarray(critic_obs, dtype=np.float32)
        sample_instance = next(iter(state.snapshot.instances.values()), None)
        if sample_instance is None:
            return np.zeros((1,), dtype=np.float32)
        return self._build_fallback_state_vector(sample_instance, state)

    def _build_fallback_state_vector(self, instance_observation, state) -> np.ndarray:
        source_resources = state.node_resources.get(instance_observation.node_id, {})
        features = [
            float(instance_observation.queue_length) / max(float(self.config.scale_up_queue_threshold), 1.0),
            float(instance_observation.active_requests) / max(float(self.config.scale_up_queue_threshold), 1.0),
            float(source_resources.get("cpu_util", 0.0)),
            float(source_resources.get("mem_util", 0.0)),
            float(state.pending_rate),
            max(0.0, 1.0 - float(state.global_qos_satisfaction)),
            float(state.cross_node_call_ratio),
            float(state.deployment_quality),
        ]
        for node_id in sorted(state.node_container_counts.keys()):
            node_observation = state.snapshot.nodes.get(node_id)
            capacity = max(float(state.node_resources.get(node_id, {}).get("max_containers", 1.0)), 1.0)
            features.extend(
                [
                    float(state.node_container_counts.get(node_id, 0)) / capacity,
                    float(node_observation.local_user_density if node_observation is not None else 0.0),
                    float(node_observation.headroom if node_observation is not None else 0.0),
                ]
            )
        return np.asarray(features, dtype=np.float32)

    @staticmethod
    def _augment_obs_with_cloud_guidance(
        obs_batch: dict[int, tuple[float, ...]],
        state,
        cloud_guidance: dict | None,
    ) -> dict[int, tuple[float, ...]]:
        """Append a cloud-guidance scalar (+1 scale-up, -1 scale-down, 0 none) per instance."""
        if not obs_batch:
            return obs_batch
        guidance = cloud_guidance or {}
        if not guidance:
            return {
                inst_id: tuple(obs) + (0.0,)
                for inst_id, obs in obs_batch.items()
            }
        augmented: dict[int, tuple[float, ...]] = {}
        for inst_id, obs in obs_batch.items():
            inst_obs = state.snapshot.instances.get(inst_id)
            svc_id = inst_obs.service_id if inst_obs is not None else None
            signal = float(np.clip(guidance.get(svc_id, 0.0), -1.0, 1.0))
            augmented[inst_id] = tuple(obs) + (signal,)
        return augmented

    def _rule_based_actions(self, state, context, *, service_id: str | None = None) -> list[ReconfigurationAction]:
        actions: list[ReconfigurationAction] = []
        service_by_id = {svc.service_id: svc for svc in context.runtime.scene.services}
        for instance_observation in state.snapshot.instances.values():
            if service_id is not None and instance_observation.service_id != service_id:
                continue
            if not self._can_migrate(instance_observation.instance_id, float(getattr(context.simpy_env, "now", 0.0))):
                continue
            source_resources = state.node_resources.get(instance_observation.node_id, {})
            source_pressure = float(instance_observation.queue_length + instance_observation.active_requests)
            source_load = max(float(source_resources.get("cpu_util", 0.0)), float(source_resources.get("mem_util", 0.0)))
            if source_pressure <= float(self.config.scale_down_queue_threshold) and source_load < 0.75:
                continue
            service = service_by_id.get(instance_observation.service_id)
            best_target = None
            best_score = float("-inf")
            for node_id in self._valid_targets(instance_observation, state):
                node_observation = state.snapshot.nodes.get(node_id)
                target_resources = state.node_resources.get(node_id, {})
                target_load = max(float(target_resources.get("cpu_util", 0.0)), float(target_resources.get("mem_util", 0.0)))
                target_node = next((n for n in context.runtime.edge_nodes if n.node_id == node_id), None)
                cached_ratio = _compute_cached_layer_ratio(service, target_node) if service and target_node else 0.0
                _missing_mb, pull_time_ms = _estimate_pull_time_ms(service, target_node, context) if service and target_node else (0.0, 0.0)
                score = (
                    0.35 * float(node_observation.headroom if node_observation is not None else 0.0)
                    + 0.25 * float(node_observation.local_user_density if node_observation is not None else 0.0)
                    + 0.30 * cached_ratio
                    - 0.30 * target_load
                    - 0.20 * (float(pull_time_ms) / 100.0)
                )
                if score > best_score:
                    best_score = score
                    best_target = node_id
            if best_target is None:
                continue
            action = ReconfigurationAction(
                action_type=ReconfigurationActionType.MOVE,
                service_id=instance_observation.service_id,
                instance_id=int(instance_observation.instance_id),
                source_node_id=int(instance_observation.node_id),
                target_node_id=int(best_target),
            )
            self._store_action_priority(action, best_score)
            actions.append(action)
        return actions

    def _valid_targets(self, instance_observation, state) -> list[int]:
        valid_targets = []
        for node_id, node_observation in state.snapshot.nodes.items():
            if node_id == instance_observation.node_id or node_observation.headroom <= 0.0:
                continue
            valid_targets.append(int(node_id))
        return valid_targets

    def _rebuild_next_value(self, next_state) -> float:
        if self.critic is None:
            return 0.0
        device = self._device()
        critic_obs = torch.as_tensor(self._build_critic_observation(next_state), dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            return float(self.critic(critic_obs).item())

    def _can_migrate(self, instance_id: int, now_ms: float) -> bool:
        last_time = float(self.last_migration_time.get(int(instance_id), -1e9))
        return now_ms - last_time >= float(self.config.migration_cooldown_ms)

    @staticmethod
    def _action_key(action) -> tuple[str, str, int, int]:
        return (
            str(getattr(action.action_type, "name", action.action_type)),
            str(action.service_id or ""),
            int(action.instance_id if action.instance_id is not None else -1),
            int(action.target_node_id if action.target_node_id is not None else -1),
        )

    def _store_action_priority(self, action, priority: float) -> None:
        self._last_action_priorities[self._action_key(action)] = float(priority)

    def _effective_rollout_action(self, payload: dict[str, object], *, executed_action) -> tuple[np.ndarray, np.ndarray]:
        action = np.asarray(payload["action"], dtype=np.int64)
        action_index = int(action[0])
        if action_index == self.no_op_index or executed_action is not None:
            return action, np.asarray(payload["log_prob"], dtype=np.float32)
        return (
            np.asarray([self.no_op_index], dtype=np.int64),
            np.asarray([self._recompute_logprob_for_noop(payload)], dtype=np.float32),
        )

    def _recompute_logprob_for_noop(self, payload: dict[str, object]) -> float:
        if self.actor is None:
            return float(np.asarray(payload["log_prob"], dtype=np.float32)[0])
        device = self._device()
        actor_obs = torch.as_tensor(np.asarray(payload["actor_obs"], dtype=np.float32), dtype=torch.float32, device=device).unsqueeze(0)
        action_mask = torch.as_tensor(np.asarray(payload["action_mask"], dtype=np.float32), dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            logits = self.actor(actor_obs)
            dist = masked_categorical(logits, action_mask)
            noop_action = torch.as_tensor([self.no_op_index], dtype=torch.int64, device=device)
            return float(dist.log_prob(noop_action).item())

    def _current_entropy_coef(self) -> float:
        ce_start = float(getattr(self.config, "container_entropy_start", 0.0))
        ce_end = float(getattr(self.config, "container_entropy_end", 0.0))
        if ce_start > 0.0:
            entropy_start, entropy_end = ce_start, ce_end
        else:
            entropy_start = float(getattr(self.config, "entropy_start", 0.05))
            entropy_end = float(getattr(self.config, "entropy_end", 0.005))
        progress = min(float(self.current_episode) / max(float(self.total_episodes), 1.0), 1.0)
        coef = entropy_end + (entropy_start - entropy_end) * (1.0 - progress)
        floor = float(getattr(self.config, "container_entropy_floor", 0.0))
        return max(coef, floor)

    def _ppo_update(self, *, next_state, done: bool) -> None:
        if not TORCH_AVAILABLE or self.actor is None or self.critic is None:
            return
        batch = self.rollout_buffer.as_batch()
        if batch["actor_obs"].size == 0:
            return
        device = self._device()
        last_value = 0.0 if done else self._rebuild_next_value(next_state)
        returns, advantages = compute_gae_grouped(
            rewards=batch["reward"],
            values=batch["value"].reshape(-1),
            dones=batch["done"],
            tick_ids=batch["tick_id"],
            last_value=last_value,
            gamma=float(self.config.container_gamma),
            gae_lambda=float(self.config.gae_lambda),
        )
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-6)
        actor_obs = torch.as_tensor(batch["actor_obs"], dtype=torch.float32, device=device)
        critic_obs = torch.as_tensor(batch["critic_obs"], dtype=torch.float32, device=device)
        actions = torch.as_tensor(batch["action"].reshape(-1), dtype=torch.int64, device=device)
        old_log_probs = torch.as_tensor(batch["log_prob"].reshape(-1), dtype=torch.float32, device=device)
        returns_t = torch.as_tensor(returns, dtype=torch.float32, device=device)
        advantages_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)
        masks = torch.as_tensor(batch["action_mask"], dtype=torch.float32, device=device)
        entropy_coef = self._current_entropy_coef()
        actor_loss_value = None
        critic_loss_value = None
        entropy_value = None
        for _epoch in range(int(self.config.update_epochs)):
            for indices in self.rollout_buffer.minibatch_indices(int(self.config.num_minibatches)):
                mb_indices = torch.as_tensor(indices, dtype=torch.long, device=device)
                logits = self.actor(actor_obs.index_select(0, mb_indices))
                dist = masked_categorical(logits, masks.index_select(0, mb_indices))
                log_probs = dist.log_prob(actions.index_select(0, mb_indices))
                entropy = dist.entropy().mean()
                values = self.critic(critic_obs.index_select(0, mb_indices)).squeeze(-1)
                ratio = torch.exp(log_probs - old_log_probs.index_select(0, mb_indices))
                clipped_ratio = torch.clamp(ratio, 1.0 - float(self.config.ppo_clip_ratio), 1.0 + float(self.config.ppo_clip_ratio))
                actor_loss = -torch.min(
                    ratio * advantages_t.index_select(0, mb_indices),
                    clipped_ratio * advantages_t.index_select(0, mb_indices),
                ).mean()
                value_loss = F.mse_loss(values, returns_t.index_select(0, mb_indices))

                self.actor_optimizer.zero_grad()
                (actor_loss - entropy_coef * entropy).backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), float(self.config.max_grad_norm))
                self.actor_optimizer.step()

                self.critic_optimizer.zero_grad()
                (float(self.config.value_coef) * value_loss).backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.config.max_grad_norm))
                self.critic_optimizer.step()
                actor_loss_value = float(actor_loss.item())
                critic_loss_value = float(value_loss.item())
                entropy_value = float(entropy.item())
        if self.actor_scheduler is not None:
            self.actor_scheduler.step()
        if self.critic_scheduler is not None:
            self.critic_scheduler.step()
        self.update_step += 1
        self._training_update_count += 1
        record_metric(self._training_metrics, "actor_loss", actor_loss_value)
        record_metric(self._training_metrics, "critic_loss", critic_loss_value)
        record_metric(self._training_metrics, "entropy", entropy_value)
        record_metric(self._training_metrics, "advantage", float(np.mean(advantages)) if len(advantages) else None)
        record_metric(self._training_metrics, "return", float(np.mean(returns)) if len(returns) else None)
        record_metric(self._training_metrics, "samples_used", int(batch["reward"].shape[0]))

    @staticmethod
    def _device():
        return torch.device("cpu") if TORCH_AVAILABLE else None
