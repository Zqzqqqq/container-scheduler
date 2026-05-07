from __future__ import annotations

from pathlib import Path

from ch4.algorithms.container_agent import ContainerMigrationAgent


class ServiceScopedContainerAgentBank:
    def __init__(self, *, config):
        self.config = config
        self._agent = ContainerMigrationAgent(config=self.config)
        self._evaluation_mode = False

    def decide(self, state, context, *, cloud_guidance=None) -> tuple:
        self._agent.set_eval_mode(self._evaluation_mode)
        return tuple(self._agent.decide(state, context, service_id=None, cloud_guidance=cloud_guidance))

    def update(self, state, actions, reward, next_state, done, context=None, **kwargs):
        self._agent.update(state, actions, reward, next_state, done, context=context, **kwargs)

    def record_executed_migration(self, action, current_time: float) -> None:
        if action.instance_id is None:
            return
        self._agent.last_migration_time[int(action.instance_id)] = float(current_time)

    def reset(self):
        self._agent.reset()

    def set_eval_mode(self, enabled: bool = True) -> None:
        self._evaluation_mode = bool(enabled)
        self._agent.set_eval_mode(enabled)

    def training_diagnostics(self, reset: bool = False) -> dict[str, float | int | None]:
        return self._agent.training_diagnostics(reset=reset)

    def finalize_episode(self, final_state, context=None) -> None:
        self._agent.finalize_episode(final_state, context=context)

    def action_priority(self, action) -> float:
        return self._agent.action_priority(action)

    def save_models(self, root: Path) -> dict[str, str]:
        root = Path(root)
        model_path = root / "shared_container_agent" / "checkpoints" / "container_agent_latest.pt"
        self._agent.save_model(model_path)
        return {"shared": str(model_path)} if model_path.exists() else {}

    def load_models(self, model_paths: dict[str, str]) -> None:
        raw_path = (model_paths or {}).get("shared")
        if raw_path is None:
            return
        self._agent.set_eval_mode(self._evaluation_mode)
        self._agent.load_model(Path(raw_path))
