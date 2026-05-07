from __future__ import annotations

from pathlib import Path

import numpy as np

from ch4.diagnostics import record_metric, summarize_metrics
from ch4.algorithms.runtime import (
    _estimate_pull_time_ms,
    _compute_cached_layer_ratio,
    build_per_service_actor_obs,
    compute_per_service_reward,
)
from foundation.contracts.runtime import ReconfigurationAction, ReconfigurationActionType

from ch4.algorithms.actor_critic import (
    MLP,
    RolloutBuffer,
    RolloutTransition,
    RunningRewardNormalizer,
    TORCH_AVAILABLE,
    compute_gae_grouped,
    masked_categorical,
)

if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F
    import torch.optim as optim
else:  # pragma: no cover - optional dependency
    torch = None
    F = None
    optim = None


class CentralCapacityAgent:
    """Per-service parameter-sharing PPO agent for cloud scaling decisions.

    Uses a single shared actor network that is called once per service each tick,
    producing a 3-way decision (scale-down / no-op / scale-up). Each service gets
    its own observation and reward, yielding N training samples per tick instead of 1.
    """

    ACTION_DOWN = 0
    ACTION_NOOP = 1
    ACTION_UP = 2
    ACTION_DIM = 3

    def __init__(self, *, config):
        self.config = config
        self.service_ids: list[str] = []
        self.evaluation_mode = False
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
        self._pending_per_service: dict[str, dict[str, object]] = {}
        self._checkpoint_payload: dict[str, object] | None = None
        self._training_metrics: dict[str, list[float]] = {}
        self._training_update_count = 0
        self._last_action_priorities: dict[tuple[str, str, int, int], float] = {}
        self._current_tick_id: float = 0.0

    def decide(self, state, context) -> tuple[ReconfigurationAction, ...]:
        self.service_ids = sorted(state.service_instances.keys())
        self._last_action_priorities.clear()
        if not self.service_ids:
            return ()
        if self.config.force_rule_based or not TORCH_AVAILABLE:
            return tuple(self._rule_based_actions(state, context))

        sample_obs = self._build_per_service_obs(state, context, self.service_ids[0])
        critic_obs = self._build_critic_observation(state)
        self._ensure_networks(actor_dim=len(sample_obs), critic_dim=len(critic_obs))
        if self.actor is None or self.critic is None:
            return tuple(self._rule_based_actions(state, context))

        device = self._device()
        self._current_tick_id = float(getattr(context.simpy_env, "now", getattr(state.snapshot, "timestamp_ms", 0.0)))
        critic_tensor = torch.as_tensor(critic_obs, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            critic_value = float(self.critic(critic_tensor).item())

        actions: list[ReconfigurationAction] = []
        self._pending_per_service.clear()

        for service_id in self.service_ids:
            actor_obs = self._build_per_service_obs(state, context, service_id)
            mask = self._build_per_service_mask(state, service_id, context)
            actor_tensor = torch.as_tensor(actor_obs, dtype=torch.float32, device=device).unsqueeze(0)
            mask_tensor = torch.as_tensor(mask, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                logits = self.actor(actor_tensor)
            if self.evaluation_mode:
                temperature = max(float(getattr(self.config, "eval_temperature", 0.5)), 0.01)
                scaled_logits = logits / temperature
                dist = masked_categorical(scaled_logits, mask_tensor)
                action_idx = dist.sample()
            else:
                dist = masked_categorical(logits, mask_tensor)
                action_idx = dist.sample()
            log_prob = dist.log_prob(action_idx)
            action_int = int(action_idx.item())

            self._pending_per_service[service_id] = {
                "actor_obs": np.asarray(actor_obs, dtype=np.float32),
                "critic_obs": np.asarray(critic_obs, dtype=np.float32),
                "action": np.asarray([action_int], dtype=np.int64),
                "log_prob": np.asarray([float(log_prob.item())], dtype=np.float32),
                "value": np.asarray([critic_value], dtype=np.float32),
                "action_mask": np.asarray(mask, dtype=np.float32),
            }

            logits_np = logits.squeeze(0).detach().cpu().numpy()
            priority = float(logits_np[action_int] - logits_np[self.ACTION_NOOP])

            if action_int == self.ACTION_UP:
                target = self._select_scale_up_target(service_id, state, context)
                if target is not None:
                    action = ReconfigurationAction(
                        action_type=ReconfigurationActionType.SCALE_UP,
                        service_id=service_id,
                        target_node_id=target,
                        num_instances=1,
                    )
                    self._store_action_priority(action, priority)
                    actions.append(action)
            elif action_int == self.ACTION_DOWN:
                current = int(state.service_instances.get(service_id, 0))
                instance_id = self._select_scale_down_instance(service_id, state) if current > int(self.config.min_instances_per_service) else None
                if instance_id is not None:
                    action = ReconfigurationAction(
                        action_type=ReconfigurationActionType.SCALE_DOWN,
                        service_id=service_id,
                        instance_id=instance_id,
                        source_node_id=state.snapshot.instances[instance_id].node_id,
                    )
                    self._store_action_priority(action, priority)
                    actions.append(action)

        return tuple(self._limit_actions(actions))

    def update(self, state, actions, reward, next_state, done, context=None, reward_by_service=None):
        if self.config.force_rule_based or not TORCH_AVAILABLE or not self._pending_per_service:
            return
        executed_services = {a.service_id for a in actions if a.service_id is not None}

        for service_id, pending in list(self._pending_per_service.items()):
            action_int = int(pending["action"][0])
            was_executed = service_id in executed_services
            effective_action = np.asarray([action_int if was_executed or action_int == self.ACTION_NOOP else self.ACTION_NOOP], dtype=np.int64)

            if reward_by_service is None:
                per_svc_reward = float(reward)
            else:
                per_svc_reward = float(reward_by_service.get(service_id, reward))
            self._reward_normalizer.update(per_svc_reward)
            normed_reward = self._reward_normalizer.normalize(per_svc_reward)

            self.rollout_buffer.append(
                RolloutTransition(
                    actor_obs=np.asarray(pending["actor_obs"], dtype=np.float32),
                    critic_obs=np.asarray(pending["critic_obs"], dtype=np.float32),
                    action=effective_action,
                    log_prob=np.asarray(pending["log_prob"], dtype=np.float32),
                    value=np.asarray(pending["value"], dtype=np.float32),
                    reward=float(normed_reward),
                    done=bool(done),
                    action_mask=np.asarray(pending["action_mask"], dtype=np.float32),
                    tick_id=float(self._current_tick_id),
                )
            )
        self._pending_per_service.clear()

        central_horizon = int(getattr(self.config, "central_rollout_horizon_steps", self.config.rollout_horizon_steps))
        if len(self.rollout_buffer) >= central_horizon or done:
            next_critic_obs = self._build_critic_observation(next_state)
            self._ppo_update(next_critic_obs=next_critic_obs, done=done)
            self.rollout_buffer.clear()

    def reset(self):
        self._pending_per_service.clear()
        self.rollout_buffer.clear()
        self._last_action_priorities.clear()

    def set_eval_mode(self, enabled: bool = True) -> None:
        self.evaluation_mode = bool(enabled)

    def finalize_episode(self, final_state, context=None) -> None:
        _ = context
        self.current_episode += 1
        if self.config.force_rule_based or not TORCH_AVAILABLE:
            self._pending_per_service.clear()
            self.rollout_buffer.clear()
            return
        if self.rollout_buffer:
            next_critic_obs = self._build_critic_observation(final_state)
            self._ppo_update(next_critic_obs=next_critic_obs, done=True)
            self.rollout_buffer.clear()
        self._pending_per_service.clear()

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
                "service_ids": self.service_ids,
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
        self.service_ids = list(self._checkpoint_payload.get("service_ids", self.service_ids))

    # ---------- observation builders ----------

    def _build_per_service_obs(self, state, context, service_id: str) -> np.ndarray:
        obs = build_per_service_actor_obs(
            snapshot=state.snapshot,
            context=context,
            config=self.config,
            service_id=service_id,
            service_instances=state.service_instances,
            service_loads=state.service_loads,
            service_qos_violations=state.service_qos_violations,
            total_operating_cost=state.total_operating_cost,
            timeout_virtual_queue=state.timeout_virtual_queue,
            cost_virtual_queue=float(getattr(state, "cost_virtual_queue", 0.0)),
        )
        return np.asarray(obs, dtype=np.float32)

    def _build_critic_observation(self, state) -> np.ndarray:
        if getattr(state, "global_critic_state", None):
            return np.asarray(state.global_critic_state, dtype=np.float32)
        return self._build_fallback_critic(state)

    def _build_fallback_critic(self, state) -> np.ndarray:
        features = []
        max_instances = max(int(self.config.max_instances_per_service), 1)
        for service_id in sorted(state.service_instances):
            features.extend([
                float(state.service_instances.get(service_id, 0)) / float(max_instances),
                float(state.service_loads.get(service_id, 0.0)) / max(float(self.config.scale_up_queue_threshold), 1.0),
                float(state.service_qos_violations.get(service_id, 0.0)),
            ])
        features.extend([
            float(state.pending_rate),
            max(0.0, 1.0 - float(state.global_qos_satisfaction)),
            float(state.cross_node_call_ratio),
            float(state.deployment_quality),
        ])
        return np.asarray(features, dtype=np.float32)

    # ---------- action mask (per-service) ----------

    def _build_per_service_mask(self, state, service_id: str, context) -> np.ndarray:
        mask = np.ones((self.ACTION_DIM,), dtype=np.float32)
        current = int(state.service_instances.get(service_id, 0))
        if current >= int(self.config.max_instances_per_service) or self._select_scale_up_target(service_id, state, context) is None:
            mask[self.ACTION_UP] = 0.0
        num_services = max(len(state.service_instances), 1)
        total_instances = sum(int(v) for v in state.service_instances.values())
        target_total = float(getattr(self.config, "target_instances_per_service", 2.5)) * num_services
        hard_cap_ratio = float(getattr(self.config, "instance_budget_hard_cap_ratio", 1.3))
        if total_instances >= target_total * hard_cap_ratio:
            mask[self.ACTION_UP] = 0.0
        if current <= int(self.config.min_instances_per_service):
            mask[self.ACTION_DOWN] = 0.0
        if mask.sum() <= 0.0:
            mask[self.ACTION_NOOP] = 1.0
        return mask

    # ---------- network init ----------

    def _ensure_networks(self, *, actor_dim: int, critic_dim: int) -> None:
        if self.actor is not None and self.critic is not None:
            return
        if not TORCH_AVAILABLE:
            return
        self.actor = MLP(actor_dim, int(self.config.hidden_dim), self.ACTION_DIM)
        self.critic = MLP(critic_dim, int(self.config.hidden_dim), 1)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=float(self.config.learning_rate))
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=float(self.config.learning_rate))
        min_lr = float(getattr(self.config, "min_learning_rate", 1e-5))
        if getattr(self.config, "lr_schedule", "cosine") == "cosine":
            ticks_per_ep = max(int(getattr(self.config, "episode_time_ms", 60000)) // max(int(getattr(self.config, "central_decision_interval_ms", 3000)), 1), 1)
            samples_per_ep = ticks_per_ep * max(int(getattr(self.config, "num_services", 12)), 1)
            central_horizon = int(getattr(self.config, "central_rollout_horizon_steps", getattr(self.config, "rollout_horizon_steps", 72)))
            updates_per_ep = max(samples_per_ep // max(central_horizon, 1), 1) + 1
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
            try:
                self.actor.load_state_dict(self._checkpoint_payload["actor"])
                self.critic.load_state_dict(self._checkpoint_payload["critic"])
                if self.actor_optimizer is not None and self._checkpoint_payload.get("actor_optimizer"):
                    self.actor_optimizer.load_state_dict(self._checkpoint_payload["actor_optimizer"])
                if self.critic_optimizer is not None and self._checkpoint_payload.get("critic_optimizer"):
                    self.critic_optimizer.load_state_dict(self._checkpoint_payload["critic_optimizer"])
                self.update_step = int(self._checkpoint_payload.get("update_step", 0))
            except RuntimeError:
                pass
            self._checkpoint_payload = None

    # ---------- rule-based fallback ----------

    def _rule_based_actions(self, state, context) -> list[ReconfigurationAction]:
        actions: list[ReconfigurationAction] = []
        for service_id in self.service_ids:
            instances = int(state.service_instances.get(service_id, 0))
            if instances <= 0:
                continue
            load = float(state.service_loads.get(service_id, 0.0))
            qos_violation = float(state.service_qos_violations.get(service_id, 0.0))
            per_instance_load = load / float(max(instances, 1))
            if instances < int(self.config.max_instances_per_service) and (
                per_instance_load >= float(self.config.scale_up_queue_threshold)
                or qos_violation >= float(self.config.qos_violation_threshold)
            ):
                target_node_id = self._select_scale_up_target(service_id, state, context)
                if target_node_id is not None:
                    action = ReconfigurationAction(
                        action_type=ReconfigurationActionType.SCALE_UP,
                        service_id=service_id,
                        target_node_id=target_node_id,
                        num_instances=1,
                    )
                    self._store_action_priority(action, per_instance_load + 100.0 * qos_violation)
                    actions.append(action)
                    continue
            if instances > int(self.config.min_instances_per_service) and per_instance_load <= float(self.config.scale_down_queue_threshold):
                instance_id = self._select_scale_down_instance(service_id, state)
                if instance_id is not None:
                    action = ReconfigurationAction(
                        action_type=ReconfigurationActionType.SCALE_DOWN,
                        service_id=service_id,
                        instance_id=instance_id,
                        source_node_id=state.snapshot.instances[instance_id].node_id,
                    )
                    self._store_action_priority(
                        action,
                        max(0.0, float(self.config.scale_down_queue_threshold) - per_instance_load),
                    )
                    actions.append(action)
        return actions

    # ---------- node selection ----------

    def _select_scale_up_target(self, service_id: str, state, context) -> int | None:
        service = next((c for c in context.runtime.scene.services if c.service_id == service_id), None)
        if service is None:
            return None
        best_node_id = None
        best_score = float("-inf")
        for node in context.runtime.edge_nodes:
            node_observation = state.snapshot.nodes.get(node.node_id)
            if node_observation is None or node_observation.headroom <= 0.0:
                continue
            total_layers = len(getattr(service, "image_layers", ()) or ())
            cached_layers = sum(1 for layer in getattr(service, "image_layers", ()) if node.has_cached_layer(layer.layer_id))
            cached_ratio = (cached_layers / total_layers) if total_layers else 0.0
            _missing_mb, pull_time_ms = _estimate_pull_time_ms(service, node, context)
            score = (
                0.30 * float(node_observation.headroom)
                + 0.40 * float(node_observation.local_user_density)
                + 0.20 * float(cached_ratio)
                - 0.10 * (float(pull_time_ms) / 100.0)
            )
            if score > best_score:
                best_score = score
                best_node_id = int(node.node_id)
        return best_node_id

    @staticmethod
    def _select_scale_down_instance(service_id: str, state, context=None) -> int | None:
        candidates = [obs for obs in state.snapshot.instances.values() if obs.service_id == service_id]
        if not candidates:
            return None
        node_service_counts: dict[int, int] = {}
        for c in candidates:
            node_service_counts[c.node_id] = node_service_counts.get(c.node_id, 0) + 1

        def eviction_score(item):
            colocated = node_service_counts.get(item.node_id, 0)
            layer_redundancy = 1.0 if colocated > 1 else 0.0
            return (item.queue_length, item.active_requests, -layer_redundancy, item.instance_id)

        selected = min(candidates, key=eviction_score)
        return int(selected.instance_id)

    # ---------- action limiting ----------

    def _limit_actions(self, actions: list[ReconfigurationAction]) -> list[ReconfigurationAction]:
        up = sorted(
            [a for a in actions if a.action_type == ReconfigurationActionType.SCALE_UP],
            key=lambda a: self._last_action_priorities.get(self._action_key(a), 0.0),
            reverse=True,
        )
        down = sorted(
            [a for a in actions if a.action_type == ReconfigurationActionType.SCALE_DOWN],
            key=lambda a: self._last_action_priorities.get(self._action_key(a), 0.0),
            reverse=True,
        )
        max_up = int(self.config.max_scale_up_per_tick)
        max_down = int(self.config.max_scale_down_per_tick)
        return up[:max_up] + down[:max_down]

    # ---------- PPO update ----------

    def _current_entropy_coef(self) -> float:
        entropy_start = float(getattr(self.config, "entropy_start", 0.05))
        entropy_end = float(getattr(self.config, "entropy_end", 0.005))
        progress = min(float(self.current_episode) / max(float(self.total_episodes), 1.0), 1.0)
        return entropy_end + (entropy_start - entropy_end) * (1.0 - progress)

    def _ppo_update(self, *, next_critic_obs: np.ndarray, done: bool) -> None:
        if not TORCH_AVAILABLE or self.actor is None or self.critic is None:
            return
        batch = self.rollout_buffer.as_batch()
        if batch["actor_obs"].size == 0:
            return
        device = self._device()
        last_value = 0.0
        if not done:
            critic_tensor = torch.as_tensor(next_critic_obs, dtype=torch.float32, device=device).unsqueeze(0)
            with torch.no_grad():
                last_value = float(self.critic(critic_tensor).item())
        returns, advantages = compute_gae_grouped(
            rewards=batch["reward"],
            values=batch["value"].reshape(-1),
            dones=batch["done"],
            tick_ids=batch["tick_id"],
            last_value=last_value,
            gamma=float(self.config.central_gamma),
            gae_lambda=float(self.config.gae_lambda),
        )
        if len(advantages) > 1:
            advantages = (advantages - advantages.mean()) / max(float(advantages.std()), 1e-6)
        actor_obs = torch.as_tensor(batch["actor_obs"], dtype=torch.float32, device=device)
        critic_obs = torch.as_tensor(batch["critic_obs"], dtype=torch.float32, device=device)
        actions_t = torch.as_tensor(batch["action"].reshape(-1), dtype=torch.int64, device=device)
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
                mb = torch.as_tensor(indices, dtype=torch.long, device=device)
                logits = self.actor(actor_obs.index_select(0, mb))
                dist = masked_categorical(logits, masks.index_select(0, mb))
                log_probs = dist.log_prob(actions_t.index_select(0, mb))
                entropy = dist.entropy().mean()
                values = self.critic(critic_obs.index_select(0, mb)).squeeze(-1)
                ratio = torch.exp(log_probs - old_log_probs.index_select(0, mb))
                clipped_ratio = torch.clamp(ratio, 1.0 - float(self.config.ppo_clip_ratio), 1.0 + float(self.config.ppo_clip_ratio))
                actor_loss = -torch.min(
                    ratio * advantages_t.index_select(0, mb),
                    clipped_ratio * advantages_t.index_select(0, mb),
                ).mean()
                value_loss = F.mse_loss(values, returns_t.index_select(0, mb))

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

    # ---------- helpers ----------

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

    @staticmethod
    def _device():
        return torch.device("cpu") if TORCH_AVAILABLE else None
