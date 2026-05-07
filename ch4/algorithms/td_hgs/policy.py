"""Trajectory Dependency HGS Policy: migration-only policy using HGS optimization."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from foundation.contracts.runtime import ReconfigurationAction, ReconfigurationActionType

from ch4.algorithms.td_hgs.candidates import get_migration_candidates
from ch4.algorithms.td_hgs.hgs import solve_migration_plan


class TrajectoryDependencyHGSPolicy:
    """Migration-only policy using HGS optimization with dependency awareness."""

    name = "trajectory_dependency_hgs"

    def __init__(
        self,
        *,
        config: Any = None,
        max_migrations_per_tick: int = 2,
        alpha: float = 1.0,
        beta: float = 4.0,
        gamma: float = 1.0,
        hgs_population_size: int = 10,
        hgs_max_iterations: int = 20,
        max_candidates: int = 20,
    ):
        self.config = config
        self.max_migrations_per_tick = int(max_migrations_per_tick)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.hgs_population_size = int(hgs_population_size)
        self.hgs_max_iterations = int(hgs_max_iterations)
        self.max_candidates = int(max_candidates)
        self.evaluation_mode = False

    def decide(self, state: Any, context: Any) -> tuple[ReconfigurationAction, ...]:
        """
        Decide migration actions using HGS optimization.

        Returns:
            Tuple of ReconfigurationAction(MOVE, ...) actions
        """
        # Get migration candidates
        candidates = get_migration_candidates(
            state,
            context,
            max_candidates=self.max_candidates,
            migration_cooldown_ms=float(getattr(self.config, "migration_cooldown_ms", 10000.0) if self.config else 10000.0),
        )

        if not candidates:
            return ()

        # Solve using HGS
        migration_plan = solve_migration_plan(
            candidates,
            state,
            context,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
            population_size=self.hgs_population_size,
            max_iterations=self.hgs_max_iterations,
        )

        # Convert plan to actions
        actions: list[ReconfigurationAction] = []
        snapshot = getattr(state, "snapshot", None)
        if not snapshot:
            return ()

        for instance_id, target_node_id in migration_plan.items():
            if target_node_id is None:
                continue
            instance_obs = snapshot.instances.get(instance_id)
            if instance_obs is None:
                continue

            actions.append(
                ReconfigurationAction(
                    action_type=ReconfigurationActionType.MOVE,
                    instance_id=instance_id,
                    target_node_id=target_node_id,
                    service_id=instance_obs.service_id,
                )
            )

        # Limit by max_migrations_per_tick
        if len(actions) > self.max_migrations_per_tick:
            # Sort by priority (could use queue length, etc.)
            def action_priority(a):
                if not snapshot or not snapshot.instances:
                    return 0.0
                inst_obs = snapshot.instances.get(a.instance_id)
                if inst_obs:
                    return float(getattr(inst_obs, "queue_length", 0) or 0)
                return 0.0

            actions.sort(key=action_priority, reverse=True)
            actions = actions[: self.max_migrations_per_tick]

        return tuple(actions)

    def reset(self) -> None:
        """Reset policy state (no-op for rule-based policy)."""
        pass

    def set_eval_mode(self, enabled: bool = True) -> None:
        """Set evaluation mode (no-op for rule-based policy)."""
        self.evaluation_mode = bool(enabled)

    def load_model(self, path: Path) -> None:
        """Load model (no-op for rule-based policy)."""
        pass

    def save_model(self, path: Path) -> None:
        """Save model (no-op for rule-based policy)."""
        pass
