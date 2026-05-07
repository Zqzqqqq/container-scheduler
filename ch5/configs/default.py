from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from foundation.contracts.scenes import SceneSpec


DEFAULT_METHODS: tuple[str, ...] = (
    "dr_slg_cache",
    "setcover_greedy",
    "retention_aware",
    "tsic_adp",
    "rpm_mc",
    "random",
)

DEFAULT_LAMBDA_VALUES: tuple[float, ...] = (
    0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9,
)

DEFAULT_EPSILON: float = 0.3
DEFAULT_NUM_SCENARIOS: int = 5
DEFAULT_GAMMA_FRACTION: float = 0.4
DEFAULT_FOLLOWER_SOLVER: str = "lp"
DEFAULT_WORST_CASE_MAX_EVAL: int = 150


@dataclass(frozen=True, slots=True)
class Chapter5Config:
    dataset_root: Path
    seed: int = 42
    num_edge_servers: int = 50
    num_users: int = 300
    num_services: int = 20
    arrival_pattern: str = "deterministic"
    mobility_enabled: bool = False
    dynamic_user_activity_enabled: bool = False

    guard_ratio: float = 0.20
    scenario_set: str = "smoke"
    methods: tuple[str, ...] = DEFAULT_METHODS
    lambda_tradeoff: float = 0.6
    lambda_sweep: tuple[float, ...] = DEFAULT_LAMBDA_VALUES
    epsilon: float = DEFAULT_EPSILON
    num_scenarios: int = DEFAULT_NUM_SCENARIOS
    gamma_fraction: float = DEFAULT_GAMMA_FRACTION
    follower_solver: str = DEFAULT_FOLLOWER_SOLVER
    worst_case_max_eval: int = DEFAULT_WORST_CASE_MAX_EVAL
    output_dir: str = "results/ch5_analytic"

    def to_scene_spec(self) -> SceneSpec:
        return SceneSpec(
            dataset_root=self.dataset_root,
            num_edge_servers=self.num_edge_servers,
            num_users=self.num_users,
            num_services=self.num_services,
            seed=self.seed,
            workload_profile="standard",
            arrival_pattern=self.arrival_pattern,
            mobility_enabled=self.mobility_enabled,
            dynamic_user_activity_enabled=self.dynamic_user_activity_enabled,
            edge_connection_density=0.18,
        )
