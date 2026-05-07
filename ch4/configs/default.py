from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from foundation.contracts.scenes import SceneSpec


@dataclass(frozen=True, slots=True)
class Chapter4ScenarioConfig:
    dataset_root: Path
    seed: int = 42
    num_edge_servers: int = 50
    num_users: int = 300
    num_services: int = 12
    workload_profile: str = "standard"
    arrival_pattern: str = "mixed"
    mobility_enabled: bool = True
    dynamic_user_activity_enabled: bool = True
    episode_time_ms: int = 60_000
    edge_connection_density: float = 0.05
    scenario_profile: str = "coupled"
    initial_placement: str = "round_robin"
    runtime_control_interval_ms: int = 2000
    container_decision_interval_ms: int = 2000
    central_decision_interval_ms: int = 3000
    burst_period_ms: int = 3000
    burst_duty_cycle: float = 0.2
    hotspot_group_count: int = 4
    hotspot_rotation_period_ms: int = 6000
    hotspot_pull_strength: float = 0.85
    distance_delay_scale: float = 20.0

    def to_scene_spec(self, *, seed: int | None = None) -> SceneSpec:
        return SceneSpec(
            dataset_root=self.dataset_root,
            num_edge_servers=self.num_edge_servers,
            num_users=self.num_users,
            num_services=self.num_services,
            seed=self.seed if seed is None else int(seed),
            workload_profile=self.workload_profile,
            arrival_pattern=self.arrival_pattern,
            mobility_enabled=self.mobility_enabled,
            dynamic_user_activity_enabled=self.dynamic_user_activity_enabled,
            episode_time_ms=self.episode_time_ms,
            edge_connection_density=self.edge_connection_density,
            distance_delay_scale=self.distance_delay_scale,
        )


@dataclass(frozen=True, slots=True)
class Chapter4EvaluationConfig(Chapter4ScenarioConfig):
    episode_time_ms: int = 60_000
    episodes: int = 5
    algorithms: tuple[str, ...] = (
        "no_scaling",
        "threshold_scaling",
        "threshold_scaling_with_migration",
        "greedy_cost",
        "gma",
        "trajectory_dependency_hgs",
        "cloud_scaling_rl",
        "container_migration_rl",
        "cloud_container_marl_scaling",
    )
    output_dir: Path | None = None
    output_formats: tuple[str, ...] = ("json", "csv")
    scene_seeds: tuple[int, ...] = tuple()
    checkpoint_path: Path | None = None
    response_time_target_ms: float = 250.0
    response_time_weight: float = 0.15
    resource_time_cost_weight: float = 1.0
    pull_cost_weight: float = 1.0
    migration_cost_weight: float = 1.0
    cloud_resource_penalty_weight: float = 1.0
    cloud_pull_penalty_weight: float = 0.8
    cloud_action_penalty_weight: float = 0.05
    container_locality_gain_weight: float = 0.5
    container_migration_penalty_weight: float = 0.5
    container_action_penalty_weight: float = 0.05
    container_cache_gain_weight: float = 0.4
    layer_bonus_weight: float = 0.3
    reward_clip: float = 0.0
    eval_temperature: float = 0.5


@dataclass(frozen=True, slots=True)
class Chapter4MARLPolicyConfig(Chapter4ScenarioConfig):
    algorithm_name: str = "cloud_container_marl_scaling"
    force_rule_based: bool = False
    max_instances_per_service: int = 8
    min_instances_per_service: int = 1
    max_scale_up_per_tick: int = 1
    max_scale_down_per_tick: int = 2
    max_migrations_per_tick: int = 2
    scale_up_queue_threshold: float = 18.0
    scale_down_queue_threshold: float = 4.0
    qos_violation_threshold: float = 0.08
    qos_target_timeout_rate: float = 0.02
    response_time_target_ms: float = 250.0
    migration_cooldown_ms: int = 10_000
    service_scale_cooldown_ms: int = 6_000
    lyapunov_v: float = 2.0
    qos_base_weight: float = 4.0
    qos_queue_sensitivity: float = 0.5
    cost_base_weight: float = 2.0
    cost_queue_sensitivity: float = 0.3
    cost_budget_per_tick: float = 0.5
    cost_queue_cap: float = 3.0
    resource_time_cost_weight: float = 1.0
    pull_cost_weight: float = 1.0
    migration_cost_weight: float = 1.0
    cloud_resource_penalty_weight: float = 1.0
    cloud_pull_penalty_weight: float = 0.8
    cloud_action_penalty_weight: float = 0.05
    container_locality_gain_weight: float = 0.5
    container_migration_penalty_weight: float = 0.5
    container_action_penalty_weight: float = 0.05
    container_cache_gain_weight: float = 0.4
    layer_bonus_weight: float = 0.3
    response_time_weight: float = 0.15
    eval_epsilon: float = 0.0
    eval_temperature: float = 0.5
    rollout_horizon_steps: int = 256
    central_rollout_horizon_steps: int = 72
    reward_window_steps: int = 3
    gae_lambda: float = 0.95
    ppo_clip_ratio: float = 0.2
    entropy_coef: float = 0.05
    value_coef: float = 0.5
    update_epochs: int = 6
    num_minibatches: int = 4
    max_grad_norm: float = 0.5
    reward_clip: float = 0.0
    reward_instance_penalty_weight: float = 0.05
    reward_migration_penalty_weight: float = 0.1
    reward_deployment_gain_weight: float = 0.2
    reward_locality_gain_weight: float = 0.1
    central_gamma: float = 0.95
    container_gamma: float = 0.97
    learning_rate: float = 5e-5
    batch_size: int = 64
    replay_buffer_size: int = 5_000
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995
    target_update_interval: int = 20
    hidden_dim: int = 128
    lr_schedule: str = "cosine"
    min_learning_rate: float = 5e-6
    entropy_start: float = 0.03
    entropy_end: float = 0.003
    container_entropy_start: float = 0.0
    container_entropy_end: float = 0.0
    container_entropy_floor: float = 0.0
    early_stop_patience: int = 0
    warmup_episodes: int = 20
    timeout_queue_cap: float = 5.0
    response_queue_cap: float = 3.0
    target_instances_per_service: float = 2.5
    instance_budget_hard_cap_ratio: float = 1.3
    container_top_k_nodes: int = 8
    container_hidden_dim: int = 64
    use_cloud_guidance: bool = False
    curriculum_profiles: tuple[str, ...] = ("coupled",)
    checkpoint_path: Path | None = None
    train_central_agent: bool = True
    train_container_agent: bool = True
    training_schedule: str = "joint"
    staged_central_episodes: int = 0
    alternating_block_episodes: int = 0


@dataclass(frozen=True, slots=True)
class Chapter4TrainingConfig(Chapter4MARLPolicyConfig):
    episodes: int = 200
    train_seeds: tuple[int, ...] = (42, 123, 456)
    eval_seeds: tuple[int, ...] = (42,)
    eval_interval: int = 20
    model_dir: Path = Path(__file__).resolve().parents[2] / "models" / "ch4" / "cloud_container_marl_scaling"
    resume_from: Path | None = None
