from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

WorkloadProfile = Literal["light", "standard", "heavy"]
ArrivalPattern = Literal["deterministic", "poisson", "bursty", "time_varying", "mixed"]


@dataclass(frozen=True, slots=True)
class SceneSpec:
    dataset_root: Path
    num_edge_servers: int
    num_users: int
    num_services: int
    seed: int
    workload_profile: WorkloadProfile = "standard"
    arrival_pattern: ArrivalPattern = "deterministic"
    mobility_enabled: bool = False
    dynamic_user_activity_enabled: bool = False
    episode_time_ms: int = 10000
    edge_connection_density: float = 0.05
    cache_capacity_ratio: float | None = None
    edge_host_bounds: tuple[int, int] | None = None
    edge_frequency_bounds_ghz: tuple[int, int] | None = None
    base_wired_delay_ms: float = 2.0
    distance_delay_scale: float = 50.0
    base_bandwidth_mbps: float = 100.0
    distance_bandwidth_scale: float = 100.0

    def resolved_dataset_root(self) -> Path:
        return self.dataset_root.expanduser().resolve()
