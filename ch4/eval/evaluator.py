from __future__ import annotations

import random
from pathlib import Path
from statistics import fmean

import numpy as np

from ch4.algorithms import Chapter4RuntimeController, RoundRobinPlacementHook, build_policy
from ch4.configs import Chapter4MARLPolicyConfig
from ch4.reports import write_summary_files
from foundation.scenes import SceneBuilder
from foundation.simulator import SimulationRunner

TIMEOUT_PENALTY_WEIGHT = 400.0

SUMMARY_COLUMNS = (
    "algorithm",
    "episodes",
    "runtime_objective",
    "success_rate",
    "timeout_rate",
    "avg_response_time_ms",
    "num_instances",
    "image_pull_cost",
    "resource_cost",
    "resource_time_cost",
    "migration_cost_total",
    "total_operating_cost",
    "resource_footprint_final",
    "qos_feasible",
    "lyapunov_queue_mean",
    "lyapunov_queue_max",
    "temporal_pressure_mean",
    "spatial_imbalance_mean",
    "deployment_quality_mean",
    "scale_up_count",
    "scale_down_count",
    "migration_count",
    "estimated_reconfiguration_cost",
)


class Chapter4Evaluator:
    def __init__(self, *, config):
        self.config = config
        self.repo_root = Path(__file__).resolve().parents[2]

    def evaluate(self, policies: dict[str, object] | None = None) -> tuple[list[dict[str, float | int | str]], dict[str, Path]]:
        policy_suite = policies or self._build_policies()
        scene_seeds = tuple(self.config.scene_seeds) if self.config.scene_seeds else tuple(
            self.config.seed + episode_index for episode_index in range(self.config.episodes)
        )
        summary_rows: list[dict[str, float | int | str]] = []
        for algorithm_name, policy in policy_suite.items():
            episode_rows: list[dict[str, float | int | str]] = []
            if hasattr(policy, "set_eval_mode"):
                policy.set_eval_mode(True)
            try:
                for episode_seed in scene_seeds:
                    random.seed(episode_seed)
                    np.random.seed(episode_seed)
                    try:
                        import torch
                        torch.manual_seed(episode_seed)
                    except ImportError:
                        pass
                    scene = SceneBuilder(self.config.dataset_root).build(self.config.to_scene_spec(seed=episode_seed))
                    controller = Chapter4RuntimeController(config=self.config, policy=policy, training_enabled=False)
                    metrics = SimulationRunner().run(
                        scene,
                        RoundRobinPlacementHook(),
                        runtime_control_hook=controller,
                        post_episode_hook=controller,
                    )
                    episode_rows.append(metrics.to_dict())
            finally:
                if hasattr(policy, "set_eval_mode"):
                    policy.set_eval_mode(False)
            summary_rows.append(self._aggregate_episode_rows(algorithm_name, episode_rows))

        output_dir = self.config.output_dir or (self.repo_root / "results" / "ch4")
        written = write_summary_files(summary_rows, Path(output_dir), formats=self.config.output_formats)
        return summary_rows, written

    def _build_policies(self) -> dict[str, object]:
        checkpoint_path = getattr(self.config, "checkpoint_path", None)
        policy_config = Chapter4MARLPolicyConfig(
            dataset_root=self.config.dataset_root,
            seed=self.config.seed,
            num_edge_servers=self.config.num_edge_servers,
            num_users=self.config.num_users,
            num_services=self.config.num_services,
            workload_profile=self.config.workload_profile,
            arrival_pattern=self.config.arrival_pattern,
            mobility_enabled=self.config.mobility_enabled,
            dynamic_user_activity_enabled=self.config.dynamic_user_activity_enabled,
            episode_time_ms=self.config.episode_time_ms,
            edge_connection_density=self.config.edge_connection_density,
            scenario_profile=self.config.scenario_profile,
            initial_placement=self.config.initial_placement,
            runtime_control_interval_ms=self.config.runtime_control_interval_ms,
            burst_period_ms=self.config.burst_period_ms,
            burst_duty_cycle=self.config.burst_duty_cycle,
            hotspot_group_count=self.config.hotspot_group_count,
            hotspot_rotation_period_ms=self.config.hotspot_rotation_period_ms,
            hotspot_pull_strength=self.config.hotspot_pull_strength,
            response_time_target_ms=self.config.response_time_target_ms,
            response_time_weight=self.config.response_time_weight,
            resource_time_cost_weight=self.config.resource_time_cost_weight,
            pull_cost_weight=self.config.pull_cost_weight,
            migration_cost_weight=self.config.migration_cost_weight,
            cloud_resource_penalty_weight=self.config.cloud_resource_penalty_weight,
            cloud_pull_penalty_weight=self.config.cloud_pull_penalty_weight,
            cloud_action_penalty_weight=self.config.cloud_action_penalty_weight,
            container_locality_gain_weight=self.config.container_locality_gain_weight,
            container_migration_penalty_weight=self.config.container_migration_penalty_weight,
            container_action_penalty_weight=self.config.container_action_penalty_weight,
            reward_clip=float(getattr(self.config, "reward_clip", 20.0)),
            eval_temperature=float(getattr(self.config, "eval_temperature", 0.5)),
            force_rule_based=checkpoint_path is None,
        )
        return {
            name: build_policy(name, config=policy_config, checkpoint_path=checkpoint_path)
            for name in self.config.algorithms
        }

    def _aggregate_episode_rows(self, algorithm_name: str, episode_rows: list[dict[str, float | int | str]]) -> dict[str, float | int | str]:
        def mean_of(key: str) -> float:
            values = [float(row.get(key, 0.0) or 0.0) for row in episode_rows]
            return float(fmean(values)) if values else 0.0

        avg_rt = mean_of("avg_response_time_ms")
        timeout_rate = mean_of("timeout_rate")
        pull_cost = mean_of("image_pull_cost")
        rtc = mean_of("resource_time_cost")
        runtime_obj = avg_rt + TIMEOUT_PENALTY_WEIGHT * timeout_rate * 100.0 + pull_cost + rtc

        row = {
            "algorithm": algorithm_name,
            "episodes": len(episode_rows),
            "runtime_objective": runtime_obj,
            "success_rate": mean_of("success_rate"),
            "timeout_rate": timeout_rate,
            "avg_response_time_ms": avg_rt,
            "num_instances": mean_of("num_instances"),
            "image_pull_cost": pull_cost,
            "resource_cost": mean_of("resource_cost"),
            "resource_time_cost": rtc,
            "migration_cost_total": mean_of("migration_cost_total"),
            "total_operating_cost": mean_of("total_operating_cost"),
            "resource_footprint_final": mean_of("resource_footprint_final"),
            "qos_feasible": 1.0 if episode_rows and all(bool(row.get("qos_feasible", 0.0)) for row in episode_rows) else 0.0,
            "lyapunov_queue_mean": mean_of("lyapunov_queue_mean"),
            "lyapunov_queue_max": mean_of("lyapunov_queue_max"),
            "temporal_pressure_mean": mean_of("temporal_pressure_mean"),
            "spatial_imbalance_mean": mean_of("spatial_imbalance_mean"),
            "deployment_quality_mean": mean_of("deployment_quality_mean"),
            "scale_up_count": mean_of("scale_up_count"),
            "scale_down_count": mean_of("scale_down_count"),
            "migration_count": mean_of("migration_count"),
            "estimated_reconfiguration_cost": mean_of("estimated_reconfiguration_cost"),
        }
        return {key: row[key] for key in SUMMARY_COLUMNS}
