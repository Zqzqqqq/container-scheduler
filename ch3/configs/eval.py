from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from foundation.contracts.scenes import SceneSpec


@dataclass(frozen=True, slots=True)
class Chapter3EvaluationConfig:
    dataset_root: Path
    seed: int = 42
    num_edge_servers: int = 28
    num_users: int = 280
    num_services: int = 12
    workload_profile: str = "heavy"
    arrival_pattern: str = "deterministic"
    mobility_enabled: bool = False
    dynamic_user_activity_enabled: bool = False
    episode_time_ms: int = 10000
    edge_connection_density: float = 0.04
    cache_capacity_ratio: float | None = 0.10
    edge_host_bounds: tuple[int, int] | None = (2, 5)
    edge_frequency_bounds_ghz: tuple[int, int] | None = None
    base_wired_delay_ms: float = 4.0
    distance_delay_scale: float = 80.0
    base_bandwidth_mbps: float = 90.0
    distance_bandwidth_scale: float = 140.0
    episodes: int = 5
    algorithms: tuple[str, ...] = ("random", "greedy", "genetic", "simulated_annealing")
    output_dir: Path | None = None
    output_formats: tuple[str, ...] = ("json", "csv")
    scene_seeds: tuple[int, ...] | None = None
    model_path: Path | None = None

    def to_scene_spec(self, *, seed: int | None = None) -> SceneSpec:
        return SceneSpec(
            dataset_root=self.dataset_root,
            num_edge_servers=self.num_edge_servers,
            num_users=self.num_users,
            num_services=self.num_services,
            seed=self.seed if seed is None else seed,
            workload_profile=self.workload_profile,
            arrival_pattern=self.arrival_pattern,
            mobility_enabled=self.mobility_enabled,
            dynamic_user_activity_enabled=self.dynamic_user_activity_enabled,
            episode_time_ms=self.episode_time_ms,
            edge_connection_density=self.edge_connection_density,
            cache_capacity_ratio=self.cache_capacity_ratio,
            edge_host_bounds=self.edge_host_bounds,
            edge_frequency_bounds_ghz=self.edge_frequency_bounds_ghz,
            base_wired_delay_ms=self.base_wired_delay_ms,
            distance_delay_scale=self.distance_delay_scale,
            base_bandwidth_mbps=self.base_bandwidth_mbps,
            distance_bandwidth_scale=self.distance_bandwidth_scale,
        )
