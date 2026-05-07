from __future__ import annotations

from pathlib import Path

from ch3.algorithms import (
    Chapter3GNNDRLPaperPlacementAlgorithm,
    Chapter3RSDQLPaperPlacementAlgorithm,
    Chapter3TSGATDQLPlacementAlgorithm,
    build_algorithm_suite,
)
from ch3.configs import Chapter3GNNDRLPaperConfig, Chapter3RSDQLPaperConfig, Chapter3TSGATDQLConfig
from ch3.objectives import aggregate_episode_metrics, build_constrained_ranking_key, collect_episode_metrics
from ch3.reports import write_summary_files
from foundation.scenes import SceneBuilder
from foundation.simulator import SimulationRunner

SUMMARY_COLUMNS = (
    "algorithm",
    "episodes",
    "success_sla_feasible",
    "success_gap",
    "latency_gap",
    "latency_violation_rate",
    "normalized_latency",
    "secondary_objective_score",
    "normalized_image_cost",
    "normalized_resource_cost",
    "runtime_objective",
    "runtime_objective_std",
    "success_rate",
    "success_rate_std",
    "avg_response_time_ms",
    "avg_response_time_ms_std",
    "image_pull_cost",
    "image_pull_cost_std",
    "resource_cost",
    "resource_cost_std",
)


class Chapter3PlacementEvaluator:
    def __init__(self, *, config):
        self.config = config
        self.repo_root = Path(__file__).resolve().parents[2]

    def evaluate(self, algorithms: dict[str, object] | None = None) -> list[dict[str, float | int | str]]:
        suite = algorithms or self._build_algorithms()
        summary_rows: list[dict[str, float | int | str]] = []
        scene_seeds = tuple(self.config.scene_seeds) if self.config.scene_seeds else tuple(
            self.config.seed + episode_index for episode_index in range(self.config.episodes)
        )
        for algorithm_name, algorithm in suite.items():
            episode_rows = []
            for episode_index, episode_seed in enumerate(scene_seeds):
                scene = SceneBuilder(self.config.dataset_root).build(self.config.to_scene_spec(seed=episode_seed))
                capture: dict[str, object] = {}

                class _Hook:
                    def on_episode_end(self, context, metrics):
                        capture["accounting"] = context.deployment_accounting
                        capture["metrics"] = metrics

                if hasattr(algorithm, "prepare_episode"):
                    algorithm.prepare_episode(scene_seed=episode_seed, training=False, episode_index=episode_index)
                plan = algorithm.plan(scene)

                class _PlanHook:
                    name = algorithm.name

                    def plan(self, _scene):
                        return plan

                metrics = SimulationRunner().run(scene, _PlanHook(), post_episode_hook=_Hook())
                episode_rows.append(
                    collect_episode_metrics(
                        scene=scene,
                        deployment_plan=plan,
                        runtime_metrics=metrics,
                        episode=episode_index + 1,
                        deployment_accounting=capture.get("accounting"),
                    )
                )
            summary_rows.append(self._project_summary_row(aggregate_episode_metrics(episode_rows, algorithm=algorithm_name)))

        summary_rows.sort(key=build_constrained_ranking_key)

        output_dir = self.config.output_dir or (self.repo_root / "results" / "ch3")
        write_summary_files(summary_rows, Path(output_dir), formats=self.config.output_formats)
        return summary_rows

    def _build_algorithms(self) -> dict[str, object]:
        suite = build_algorithm_suite(seed=self.config.seed)
        algorithms = {}
        for name in self.config.algorithms:
            if name in suite:
                algorithms[name] = suite[name]
                continue
            if name == "ts_gat_dql":
                algorithms[name] = Chapter3TSGATDQLPlacementAlgorithm(
                    config=Chapter3TSGATDQLConfig(
                        dataset_root=self.config.dataset_root,
                        num_edge_servers=self.config.num_edge_servers,
                        num_users=self.config.num_users,
                        num_services=self.config.num_services,
                        workload_profile=self.config.workload_profile,
                        arrival_pattern=self.config.arrival_pattern,
                        mobility_enabled=self.config.mobility_enabled,
                        dynamic_user_activity_enabled=self.config.dynamic_user_activity_enabled,
                        episode_time_ms=self.config.episode_time_ms,
                        edge_connection_density=self.config.edge_connection_density,
                        cache_capacity_ratio=self.config.cache_capacity_ratio,
                        edge_host_bounds=self.config.edge_host_bounds,
                        edge_frequency_bounds_ghz=self.config.edge_frequency_bounds_ghz,
                        base_wired_delay_ms=self.config.base_wired_delay_ms,
                        distance_delay_scale=self.config.distance_delay_scale,
                        base_bandwidth_mbps=self.config.base_bandwidth_mbps,
                        distance_bandwidth_scale=self.config.distance_bandwidth_scale,
                    ),
                    model_path=self.config.model_path,
                )
                continue
            if name == "rsdql_paper":
                algorithms[name] = Chapter3RSDQLPaperPlacementAlgorithm(
                    config=Chapter3RSDQLPaperConfig(
                        dataset_root=self.config.dataset_root,
                        num_edge_servers=self.config.num_edge_servers,
                        num_users=self.config.num_users,
                        num_services=self.config.num_services,
                        workload_profile=self.config.workload_profile,
                        arrival_pattern=self.config.arrival_pattern,
                        mobility_enabled=self.config.mobility_enabled,
                        dynamic_user_activity_enabled=self.config.dynamic_user_activity_enabled,
                        episode_time_ms=self.config.episode_time_ms,
                        edge_connection_density=self.config.edge_connection_density,
                        cache_capacity_ratio=self.config.cache_capacity_ratio,
                        edge_host_bounds=self.config.edge_host_bounds,
                        edge_frequency_bounds_ghz=self.config.edge_frequency_bounds_ghz,
                        base_wired_delay_ms=self.config.base_wired_delay_ms,
                        distance_delay_scale=self.config.distance_delay_scale,
                        base_bandwidth_mbps=self.config.base_bandwidth_mbps,
                        distance_bandwidth_scale=self.config.distance_bandwidth_scale,
                    ),
                    model_path=self.config.model_path,
                )
                continue
            if name == "gnndrl_paper":
                algorithms[name] = Chapter3GNNDRLPaperPlacementAlgorithm(
                    config=Chapter3GNNDRLPaperConfig(
                        dataset_root=self.config.dataset_root,
                        num_edge_servers=self.config.num_edge_servers,
                        num_users=self.config.num_users,
                        num_services=self.config.num_services,
                        workload_profile=self.config.workload_profile,
                        arrival_pattern=self.config.arrival_pattern,
                        mobility_enabled=self.config.mobility_enabled,
                        dynamic_user_activity_enabled=self.config.dynamic_user_activity_enabled,
                        episode_time_ms=self.config.episode_time_ms,
                        edge_connection_density=self.config.edge_connection_density,
                        cache_capacity_ratio=self.config.cache_capacity_ratio,
                        edge_host_bounds=self.config.edge_host_bounds,
                        edge_frequency_bounds_ghz=self.config.edge_frequency_bounds_ghz,
                        base_wired_delay_ms=self.config.base_wired_delay_ms,
                        distance_delay_scale=self.config.distance_delay_scale,
                        base_bandwidth_mbps=self.config.base_bandwidth_mbps,
                        distance_bandwidth_scale=self.config.distance_bandwidth_scale,
                    ),
                    model_path=self.config.model_path,
                )
                continue
            raise KeyError(f"Unknown chapter 3 algorithm: {name}")
        return algorithms

    @staticmethod
    def _project_summary_row(row: dict[str, float | int | str]) -> dict[str, float | int | str]:
        return {key: row[key] for key in SUMMARY_COLUMNS if key in row}
