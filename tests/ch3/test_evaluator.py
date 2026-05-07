from pathlib import Path

from ch3.algorithms import Chapter3RandomPlacementAlgorithm
from ch3.configs.eval import Chapter3EvaluationConfig
from ch3.eval.evaluator import Chapter3PlacementEvaluator
from foundation.scenes import SceneBuilder


def test_evaluator_aggregates_episode_metrics_by_algorithm(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3EvaluationConfig(
        dataset_root=repo_root / "data",
        num_edge_servers=8,
        num_users=16,
        num_services=4,
        episodes=2,
        seed=9,
        output_dir=tmp_path,
        algorithms=("random",),
    )
    evaluator = Chapter3PlacementEvaluator(config=config)

    summary = evaluator.evaluate(algorithms={"random": Chapter3RandomPlacementAlgorithm(seed=9)})

    assert len(summary) == 1
    row = summary[0]
    assert row["algorithm"] == "random"
    assert row["episodes"] == 2
    assert set(row.keys()) == {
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
    }
    assert row["avg_response_time_ms"] >= 0.0
    assert row["runtime_objective"] >= 0.0


def test_evaluator_supports_rsdql_paper(tmp_path):
    from ch3.algorithms import Chapter3RSDQLPaperPlacementAlgorithm
    from ch3.configs import Chapter3RSDQLPaperConfig

    repo_root = Path(__file__).resolve().parents[2]
    eval_config = Chapter3EvaluationConfig(
        dataset_root=repo_root / "data",
        num_edge_servers=8,
        num_users=12,
        num_services=4,
        episodes=1,
        seed=7,
        output_dir=tmp_path,
        algorithms=("rsdql_paper",),
    )
    algorithm = Chapter3RSDQLPaperPlacementAlgorithm(
        config=Chapter3RSDQLPaperConfig(
            dataset_root=repo_root / "data",
            num_edge_servers=8,
            num_users=12,
            num_services=4,
        )
    )

    summary = Chapter3PlacementEvaluator(config=eval_config).evaluate(algorithms={"rsdql_paper": algorithm})

    assert summary[0]["algorithm"] == "rsdql_paper"


def test_evaluator_supports_gnndrl_paper(tmp_path):
    from ch3.algorithms import Chapter3GNNDRLPaperPlacementAlgorithm
    from ch3.configs import Chapter3GNNDRLPaperConfig

    repo_root = Path(__file__).resolve().parents[2]
    eval_config = Chapter3EvaluationConfig(
        dataset_root=repo_root / "data",
        num_edge_servers=8,
        num_users=12,
        num_services=4,
        episodes=1,
        seed=7,
        output_dir=tmp_path,
        algorithms=("gnndrl_paper",),
    )
    algorithm = Chapter3GNNDRLPaperPlacementAlgorithm(
        config=Chapter3GNNDRLPaperConfig(
            dataset_root=repo_root / "data",
            num_edge_servers=8,
            num_users=12,
            num_services=4,
            num_workers=1,
            episode_horizon=5.0,
        )
    )

    summary = Chapter3PlacementEvaluator(config=eval_config).evaluate(algorithms={"gnndrl_paper": algorithm})

    assert summary[0]["algorithm"] == "gnndrl_paper"


def test_evaluation_config_propagates_weighted_topology_parameters_to_scene_spec():
    config = Chapter3EvaluationConfig(
        dataset_root=Path("."),
        base_wired_delay_ms=3.5,
        distance_delay_scale=75.0,
        base_bandwidth_mbps=120.0,
        distance_bandwidth_scale=180.0,
    )

    scene_spec = config.to_scene_spec(seed=99)

    assert scene_spec.seed == 99
    assert scene_spec.base_wired_delay_ms == 3.5
    assert scene_spec.distance_delay_scale == 75.0
    assert scene_spec.base_bandwidth_mbps == 120.0
    assert scene_spec.distance_bandwidth_scale == 180.0


def test_scene_builder_applies_cache_and_capacity_overrides():
    repo_root = Path(__file__).resolve().parents[2]
    scene_spec = Chapter3EvaluationConfig(
        dataset_root=repo_root / "data",
        num_edge_servers=4,
        num_users=8,
        num_services=4,
        cache_capacity_ratio=0.15,
        edge_host_bounds=(5, 6),
        edge_frequency_bounds_ghz=(3, 3),
    ).to_scene_spec(seed=99)

    scene = SceneBuilder(repo_root / "data").build(scene_spec)

    assert all(node.max_containers == 5 for node in scene.edge_nodes)
    assert all(node.frequency_hz == 3_000_000_000 for node in scene.edge_nodes)
    for node in scene.edge_nodes:
        assert node.cache_capacity_bytes == round(node.storage_capacity_mb * 1024 * 1024 * 0.15)
