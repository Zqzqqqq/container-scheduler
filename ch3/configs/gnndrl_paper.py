from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from foundation.contracts.scenes import SceneSpec


@dataclass(frozen=True, slots=True)
class Chapter3GNNDRLPaperConfig:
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
    episodes: int = 500
    train_seeds: tuple[int, ...] = (42, 43, 44, 45, 46, 47, 48, 49)
    eval_seeds: tuple[int, ...] = (142, 143, 144, 145, 146)
    heuristic_max_instances: int = 5
    learning_rate: float = 1e-3
    gamma: float = 0.9
    gae_k: int = 5
    gae_lambda: float = 0.95
    entropy_beta: float = 0.01
    hidden_dim: int = 64
    system_feature_dim: int = 32
    service_feature_dim: int = 32
    batch_size: int = 8
    warmup_episodes: int = 10
    num_workers: int = 1
    eval_interval: int = 1
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    replay_capacity: int = 2048
    episode_horizon: float = 300.0
    arrival_rate_lambda: float = 10.0
    max_training_arrivals: int = 64
    lifetime_mu: float = 0.5
    lifetime_sigma: float = 0.05
    min_microservices: int = 2
    max_microservices: int = 6
    node_capacity_min: int = 500
    node_capacity_max: int = 1500
    link_capacity_min: int = 400
    link_capacity_max: int = 600
    microservice_demand_min: int = 80
    microservice_demand_max: int = 120
    invocation_bandwidth_min: int = 10
    invocation_bandwidth_max: int = 50
    invocation_probability: float = 0.5
    node_resource_coefficients: tuple[float, float] = (1.0, 1.0)
    load_balance_coefficients: tuple[float, float] = (0.5, 0.5)
    link_resource_coefficients: tuple[float, ...] = (1.0,)
    model_dir: Path | None = None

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
