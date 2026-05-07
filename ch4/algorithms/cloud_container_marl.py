from __future__ import annotations

import json
from pathlib import Path

from ch4.diagnostics import prefixed_keys, record_metric, summarize_metrics
from foundation.contracts.runtime import ReconfigurationActionType

from ch4.algorithms.central_agent import CentralCapacityAgent
from ch4.algorithms.container_agent_bank import ServiceScopedContainerAgentBank
from ch4.algorithms.runtime import compute_role_rewards


class CloudContainerMARLPolicy:
    name = "cloud_container_marl_scaling"

    def __init__(self, *, config, central_agent=None, container_agent_bank=None):
        self.config = config
        self.central_agent = central_agent or CentralCapacityAgent(config=config)
        self.container_agent_bank = container_agent_bank or ServiceScopedContainerAgentBank(config=config)
        self.evaluation_mode = False
        self.last_central_decision_time: float | None = None
        self.last_container_decision_time: float | None = None
        self.last_service_scale_action: dict[str, float] = {}
        self._reward_metrics: dict[str, list[float]] = {}

    def decide(self, state, context) -> tuple:
        now_ms = float(getattr(state.snapshot, "timestamp_ms", 0.0))
        actions = []
        cloud_guidance = {}
        if self._should_run(now_ms, self.last_central_decision_time, self.config.central_decision_interval_ms):
            if hasattr(self.central_agent, "set_eval_mode"):
                self.central_agent.set_eval_mode(self.evaluation_mode or not bool(getattr(self.config, "train_central_agent", True)))
            central_actions = tuple(self.central_agent.decide(state, context))
            for action in central_actions:
                if action.service_id is None:
                    continue
                if action.action_type == ReconfigurationActionType.SCALE_UP:
                    cloud_guidance[action.service_id] = cloud_guidance.get(action.service_id, 0.0) + 1.0
                elif action.action_type == ReconfigurationActionType.SCALE_DOWN:
                    cloud_guidance[action.service_id] = cloud_guidance.get(action.service_id, 0.0) - 1.0
            actions.extend(central_actions)
            self.last_central_decision_time = now_ms
        if self._should_run(now_ms, self.last_container_decision_time, self.config.container_decision_interval_ms):
            if hasattr(self.container_agent_bank, "set_eval_mode"):
                self.container_agent_bank.set_eval_mode(self.evaluation_mode or not bool(getattr(self.config, "train_container_agent", True)))
            actions.extend(self.container_agent_bank.decide(state, context, cloud_guidance=cloud_guidance))
            self.last_container_decision_time = now_ms
        actions = self._apply_service_cooldown(actions, now_ms)
        actions = self._limit_actions(actions)
        actions = self._resolve_action_conflicts(actions)
        for action in actions:
            if action.service_id is not None and action.action_type in (ReconfigurationActionType.SCALE_UP, ReconfigurationActionType.SCALE_DOWN):
                self.last_service_scale_action[action.service_id] = now_ms
            if action.action_type == ReconfigurationActionType.MOVE:
                self.container_agent_bank.record_executed_migration(action, now_ms)
        return tuple(actions)

    def update(self, state, actions, reward, next_state, done, context=None):
        scale_actions = [action for action in actions if action.action_type in (ReconfigurationActionType.SCALE_UP, ReconfigurationActionType.SCALE_DOWN)]
        move_actions = [action for action in actions if action.action_type == ReconfigurationActionType.MOVE]
        if isinstance(reward, dict):
            reward_payload = dict(reward)
            team_reward = float(reward_payload.get("team_reward", 0.0))
            cloud_reward = float(reward_payload.get("cloud_reward", team_reward))
            container_reward = float(reward_payload.get("container_reward", team_reward))
            reward_by_service = reward_payload.get("per_service_rewards")
            reward_by_instance = reward_payload.get("per_instance_rewards")
        else:
            team_reward = float(reward)
            cloud_reward, container_reward = self._split_rewards(
                state=state,
                next_state=next_state,
                team_reward=team_reward,
                scale_actions=scale_actions,
                move_actions=move_actions,
            )
            reward_by_service = None
            reward_by_instance = None
        record_metric(self._reward_metrics, "team_reward", team_reward)
        record_metric(self._reward_metrics, "cloud_reward", cloud_reward)
        record_metric(self._reward_metrics, "container_reward", container_reward)
        if bool(getattr(self.config, "train_central_agent", True)):
            central_kwargs = {"context": context}
            if reward_by_service is not None:
                central_kwargs["reward_by_service"] = reward_by_service
            self.central_agent.update(
                state,
                scale_actions,
                cloud_reward,
                next_state,
                done,
                **central_kwargs,
            )
        if bool(getattr(self.config, "train_container_agent", True)):
            container_kwargs = {"context": context}
            if reward_by_instance is not None:
                container_kwargs["reward_by_instance"] = reward_by_instance
            self.container_agent_bank.update(
                state,
                move_actions,
                container_reward,
                next_state,
                done,
                **container_kwargs,
            )

    def reset(self):
        self.central_agent.reset()
        self.container_agent_bank.reset()
        self.last_central_decision_time = None
        self.last_container_decision_time = None
        self.last_service_scale_action.clear()

    def set_eval_mode(self, enabled: bool = True) -> None:
        self.evaluation_mode = bool(enabled)
        if hasattr(self.central_agent, "set_eval_mode"):
            self.central_agent.set_eval_mode(enabled)
        if hasattr(self.container_agent_bank, "set_eval_mode"):
            self.container_agent_bank.set_eval_mode(enabled)

    def training_diagnostics(self, reset: bool = False) -> dict[str, float | int | None]:
        diagnostics = summarize_metrics(self._reward_metrics)
        if hasattr(self.central_agent, "training_diagnostics"):
            diagnostics.update(prefixed_keys(self.central_agent.training_diagnostics(reset=reset), "central_"))
        if hasattr(self.container_agent_bank, "training_diagnostics"):
            diagnostics.update(prefixed_keys(self.container_agent_bank.training_diagnostics(reset=reset), "container_"))
        if reset:
            self._reward_metrics.clear()
        return diagnostics

    def finalize_episode(self, final_state, context=None) -> None:
        if hasattr(self.central_agent, "finalize_episode"):
            self.central_agent.finalize_episode(final_state, context=context)
        if hasattr(self.container_agent_bank, "finalize_episode"):
            self.container_agent_bank.finalize_episode(final_state, context=context)

    def save_model(self, run_root: Path) -> Path:
        root = Path(run_root)
        manifest_path = root / "strategy" / "checkpoints" / "cloud_container_marl_latest.pt"
        cloud_model = root / "cloud_agent" / "checkpoints" / "cloud_agent_latest.pt"
        container_root = root / "container_agents"
        self.central_agent.save_model(cloud_model)
        service_model_paths = self.container_agent_bank.save_models(container_root)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(
            json.dumps(
                {
                    "cloud_model_path": str(cloud_model),
                    "service_model_paths": service_model_paths,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return manifest_path

    def load_model(self, manifest_path: Path | str) -> None:
        source = Path(manifest_path)
        if not source.exists():
            return
        payload = json.loads(source.read_text(encoding="utf-8"))
        cloud_model = payload.get("cloud_model_path")
        if cloud_model:
            self.central_agent.load_model(Path(cloud_model))
        self.container_agent_bank.load_models(payload.get("service_model_paths", {}))

    @staticmethod
    def _should_run(now_ms: float, last_time: float | None, interval_ms: int) -> bool:
        return last_time is None or now_ms - float(last_time) >= float(interval_ms)

    def _apply_service_cooldown(self, actions, now_ms: float):
        filtered = []
        for action in actions:
            if action.service_id is None or action.action_type not in (ReconfigurationActionType.SCALE_UP, ReconfigurationActionType.SCALE_DOWN):
                filtered.append(action)
                continue
            last_action_time = self.last_service_scale_action.get(action.service_id)
            if last_action_time is None or now_ms - float(last_action_time) >= float(self.config.service_scale_cooldown_ms):
                filtered.append(action)
        return filtered

    def _compute_container_reward(self, *, state, next_state, team_reward: float, move_actions) -> float:
        _ = move_actions
        _cloud_reward, container_reward = self._split_rewards(
            state=state,
            next_state=next_state,
            team_reward=team_reward,
            scale_actions=(),
            move_actions=move_actions,
        )
        return float(container_reward)

    def _split_rewards(self, *, state, next_state, team_reward: float, scale_actions, move_actions) -> tuple[float, float]:
        return compute_role_rewards(
            state=state,
            next_state=next_state,
            config=self.config,
            team_reward=float(team_reward),
            scale_actions=tuple(scale_actions),
            move_actions=tuple(move_actions),
        )

    def _limit_actions(self, actions):
        scale_up_actions = [action for action in actions if action.action_type == ReconfigurationActionType.SCALE_UP]
        scale_down_actions = [action for action in actions if action.action_type == ReconfigurationActionType.SCALE_DOWN]
        move_actions = [action for action in actions if action.action_type == ReconfigurationActionType.MOVE]

        selected = []
        selected.extend(
            self._select_top_k(scale_up_actions, limit=int(self.config.max_scale_up_per_tick))
        )
        selected.extend(
            self._select_top_k(scale_down_actions, limit=int(self.config.max_scale_down_per_tick))
        )
        selected.extend(
            self._select_top_k(move_actions, limit=int(self.config.max_migrations_per_tick))
        )
        return selected

    def _select_top_k(self, actions, *, limit: int):
        if limit <= 0:
            return []
        ranked = sorted(
            actions,
            key=lambda action: (self._action_priority(action), getattr(action, "service_id", "") or "", getattr(action, "instance_id", -1) or -1),
            reverse=True,
        )
        return ranked[:limit]

    def _action_priority(self, action) -> float:
        if action.action_type in (ReconfigurationActionType.SCALE_UP, ReconfigurationActionType.SCALE_DOWN):
            if hasattr(self.central_agent, "action_priority"):
                return float(self.central_agent.action_priority(action))
            return 0.0
        if action.action_type == ReconfigurationActionType.MOVE:
            if hasattr(self.container_agent_bank, "action_priority"):
                return float(self.container_agent_bank.action_priority(action))
            return 0.0
        return 0.0

    @staticmethod
    def _resolve_action_conflicts(actions):
        resolved = []
        touched_instances = set()
        service_action_type = {}
        for action in actions:
            if action.instance_id is not None:
                if action.instance_id in touched_instances:
                    continue
                touched_instances.add(action.instance_id)
            if action.service_id is not None and action.action_type in (ReconfigurationActionType.SCALE_UP, ReconfigurationActionType.SCALE_DOWN):
                previous = service_action_type.get(action.service_id)
                if previous is not None and previous != action.action_type:
                    continue
                service_action_type[action.service_id] = action.action_type
            resolved.append(action)
        return resolved
