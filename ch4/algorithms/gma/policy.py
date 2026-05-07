"""GMA policy wrapper: scaling-only, no migration; same interface as CloudContainerMARLPolicy."""
from __future__ import annotations

from pathlib import Path

from ch4.algorithms.gma.agent import GMAScalingAgent


class _NoOpContainerAgentBank:
    def decide(self, state, context, cloud_guidance=None):
        return ()
    def update(self, *args, **kwargs):
        pass
    def reset(self):
        pass
    def set_eval_mode(self, enabled=True):
        pass
    def record_executed_migration(self, action, now_ms):
        pass


class GMAPolicy:
    name = "gma"

    def __init__(self, *, config, checkpoint_path: Path | None = None):
        self.config = config
        self.central_agent = GMAScalingAgent(config=config)
        self.container_agent_bank = _NoOpContainerAgentBank()
        self.evaluation_mode = False
        self.last_central_decision_time: float | None = None
        self.last_container_decision_time: float | None = None
        self._central_interval_ms = float(getattr(config, "central_decision_interval_ms", 3000))

        if checkpoint_path is not None:
            self.central_agent.load_model(checkpoint_path)
            self.set_eval_mode(True)

    def _should_run(self, now_ms: float, last_time: float | None, interval_ms: float) -> bool:
        if last_time is None:
            return True
        return (now_ms - last_time) >= interval_ms

    def decide(self, state, context) -> tuple:
        now_ms = float(getattr(state.snapshot, "timestamp_ms", 0.0))
        if not self._should_run(now_ms, self.last_central_decision_time, self._central_interval_ms):
            return ()
        actions = list(self.central_agent.decide(state, context))
        self.last_central_decision_time = now_ms
        return tuple(actions)

    def update(self, state, actions, reward, next_state, done, context=None, **kwargs):
        self.central_agent.update(state, actions, reward, next_state, done, context=context, **kwargs)

    def reset(self):
        self.central_agent.reset()
        self.container_agent_bank.reset()
        self.last_central_decision_time = None
        self.last_container_decision_time = None

    def set_eval_mode(self, enabled: bool = True) -> None:
        self.evaluation_mode = bool(enabled)
        self.central_agent.set_eval_mode(enabled)

    def load_model(self, path: Path) -> None:
        self.central_agent.load_model(path)

    def save_model(self, path: Path) -> None:
        self.central_agent.save_model(path)
