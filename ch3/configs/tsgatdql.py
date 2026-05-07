from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ch3.algorithms.tsgatdql_reward import RewardWeights
from foundation.contracts.scenes import SceneSpec


@dataclass(frozen=True, slots=True)
class Chapter3TSGATDQLConfig:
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
    episodes: int = 600
    train_seeds: tuple[int, ...] = (42, 43, 44, 45, 46, 47, 48, 49)
    eval_seeds: tuple[int, ...] = (142, 143, 144, 145, 146)
    success_threshold: float = 0.90
    max_instances: int = 5
    embed_dim: int = 32
    hidden_dim: int = 64
    num_heads: int = 2
    learning_rate: float = 1e-4
    batch_size: int = 8
    replay_capacity: int = 4096
    warmup_episodes: int = 48
    epsilon_start: float = 1.0
    epsilon_min: float = 0.10
    epsilon_decay: float = 0.995
    gamma: float = 0.95
    target_update_interval: int = 5
    fixed_instance_count_ablation: bool = False
    disable_layer_features: bool = False
    disable_collaborative_prewarm: bool = False
    disable_cloud_coordinator: bool = False
    disable_unified_reward: bool = False
    disable_dueling: bool = False
    disable_double_dqn: bool = False
    phase1_distill_weight: float = 0.5
    eval_interval: int = 1
    base_wired_delay_ms: float = 4.0
    distance_delay_scale: float = 80.0
    base_bandwidth_mbps: float = 90.0
    distance_bandwidth_scale: float = 140.0
    latency_reference_ratio: float = 1.0
    model_dir: Path | None = None
    reward_weights: RewardWeights = field(default_factory=RewardWeights)

    def to_scene_spec(self, *, seed: int | None = None, workload_profile: str | None = None) -> SceneSpec:
        return SceneSpec(
            dataset_root=self.dataset_root,
            num_edge_servers=self.num_edge_servers,
            num_users=self.num_users,
            num_services=self.num_services,
            seed=self.seed if seed is None else seed,
            workload_profile=workload_profile or self.workload_profile,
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
