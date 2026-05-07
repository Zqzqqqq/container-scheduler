from pathlib import Path
from types import SimpleNamespace

from ch3.algorithms import Chapter3RandomPlacementAlgorithm
from ch3.configs.eval import Chapter3EvaluationConfig
from ch3.objectives.evaluation import (
    build_success_sla_ranking_key,
    build_constrained_ranking_key,
    build_interaction_matrix,
    calculate_runtime_breakdown,
    calculate_static_breakdown,
)
from foundation.contracts.algorithm import DeploymentPlan
from foundation.contracts.scenes import SceneSpec
from foundation.entities import CloudNodeDefinition, Coordinate, EdgeNodeDefinition, JobTaskDefinition, JobTypeDefinition, ServiceDefinition, UserDefinition
from foundation.metrics import DeploymentAccounting
from foundation.network import NetworkTopology
from foundation.scenes import BuiltScene
from foundation.scenes import SceneBuilder
from foundation.simulator import SimulationRunner


def _build_scene():
    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3EvaluationConfig(dataset_root=repo_root / "data", num_edge_servers=10, num_users=20, num_services=5, seed=5)
    return SceneBuilder(config.dataset_root).build(config.to_scene_spec())


def test_interaction_matrix_uses_dag_edges():
    scene = _build_scene()

    matrix, service_ids = build_interaction_matrix(scene)

    assert matrix.shape == (len(service_ids), len(service_ids))
    assert matrix.max() <= 1.0
    assert matrix.sum() > 0.0


def test_static_breakdown_prefers_recorded_deployment_accounting():
    scene = _build_scene()
    plan = Chapter3RandomPlacementAlgorithm(seed=3).plan(scene)
    accounting = DeploymentAccounting()
    accounting.image_pull_cost = 123.0
    accounting.resource_cost = 45.0

    breakdown = calculate_static_breakdown(scene=scene, deployment_plan=plan, deployment_accounting=accounting)

    assert breakdown["image_pull_cost"] == 123.0
    assert breakdown["resource_cost"] == 45.0
    assert breakdown["deployment_cost"] > 0.0


def test_runtime_breakdown_includes_qos_first_and_static_costs():
    scene = _build_scene()
    algorithm = Chapter3RandomPlacementAlgorithm(seed=2)
    plan = algorithm.plan(scene)

    class _PlanHook:
        name = "fixed"

        def plan(self, _scene):
            return plan

    capture = {}

    class _Hook:
        def on_episode_end(self, context, metrics):
            capture["accounting"] = context.deployment_accounting
            capture["metrics"] = metrics

    metrics = SimulationRunner().run(scene, _PlanHook(), post_episode_hook=_Hook())
    breakdown = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=plan,
        runtime_metrics=metrics,
        deployment_accounting=capture["accounting"],
    )

    assert breakdown["runtime_objective"] > 0.0
    assert "qos_first_score" in breakdown
    assert "qos_primary_penalty" in breakdown
    assert "success_sla_feasible" in breakdown
    assert "success_gap" in breakdown
    assert "latency_gap" in breakdown
    assert "secondary_objective_score" in breakdown
    assert "normalized_latency" in breakdown
    assert "latency_violation_rate" in breakdown


def test_constrained_ranking_prefers_qos_feasible_plan_even_when_costlier():
    scene = _build_scene()
    plan = Chapter3RandomPlacementAlgorithm(seed=2).plan(scene)

    feasible_metrics = SimpleNamespace(
        avg_response_time_ms=80.0,
        success_rate=1.0,
        timeout_rate=0.0,
    )
    infeasible_metrics = SimpleNamespace(
        avg_response_time_ms=80.0,
        success_rate=0.95,
        timeout_rate=0.05,
    )
    costly_accounting = DeploymentAccounting()
    costly_accounting.image_pull_cost = 500.0
    costly_accounting.resource_cost = 80.0
    cheap_accounting = DeploymentAccounting()
    cheap_accounting.image_pull_cost = 40.0
    cheap_accounting.resource_cost = 10.0

    feasible = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=plan,
        runtime_metrics=feasible_metrics,
        deployment_accounting=costly_accounting,
    )
    infeasible = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=plan,
        runtime_metrics=infeasible_metrics,
        deployment_accounting=cheap_accounting,
    )

    assert feasible["success_sla_feasible"] == 1.0
    assert infeasible["success_sla_feasible"] == 0.0
    assert build_success_sla_ranking_key(feasible) < build_success_sla_ranking_key(infeasible)


def test_success_sla_feasibility_ignores_latency_threshold_when_success_rate_is_high():
    scene = _build_scene()
    plan = Chapter3RandomPlacementAlgorithm(seed=2).plan(scene)
    high_latency_metrics = SimpleNamespace(
        avg_response_time_ms=240.0,
        success_rate=0.99,
        timeout_rate=0.0,
    )
    accounting = DeploymentAccounting()
    accounting.image_pull_cost = 180.0
    accounting.resource_cost = 40.0

    breakdown = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=plan,
        runtime_metrics=high_latency_metrics,
        deployment_accounting=accounting,
    )

    assert breakdown["success_sla_feasible"] == 1.0
    assert breakdown["success_gap"] == 0.0
    assert breakdown["latency_gap"] > 0.0


def test_secondary_objective_score_prefers_lower_cost_when_success_sla_matches():
    scene = _build_scene()
    plan = Chapter3RandomPlacementAlgorithm(seed=2).plan(scene)
    runtime_metrics = SimpleNamespace(
        avg_response_time_ms=75.0,
        success_rate=1.0,
        timeout_rate=0.0,
    )
    lower_cost = DeploymentAccounting()
    lower_cost.image_pull_cost = 120.0
    lower_cost.resource_cost = 35.0
    higher_cost = DeploymentAccounting()
    higher_cost.image_pull_cost = 420.0
    higher_cost.resource_cost = 90.0

    preferred = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=plan,
        runtime_metrics=runtime_metrics,
        deployment_accounting=lower_cost,
    )
    worse = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=plan,
        runtime_metrics=runtime_metrics,
        deployment_accounting=higher_cost,
    )

    assert preferred["success_sla_feasible"] == 1.0
    assert worse["success_sla_feasible"] == 1.0
    assert preferred["secondary_objective_score"] < worse["secondary_objective_score"]
    assert build_success_sla_ranking_key(preferred) < build_success_sla_ranking_key(worse)


def test_secondary_objective_penalizes_latency_when_success_sla_matches():
    scene = _build_scene()
    plan = Chapter3RandomPlacementAlgorithm(seed=2).plan(scene)
    lower_latency = SimpleNamespace(
        avg_response_time_ms=75.0,
        success_rate=1.0,
        timeout_rate=0.0,
    )
    higher_latency = SimpleNamespace(
        avg_response_time_ms=175.0,
        success_rate=1.0,
        timeout_rate=0.0,
    )
    accounting = DeploymentAccounting()
    accounting.image_pull_cost = 200.0
    accounting.resource_cost = 40.0

    preferred = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=plan,
        runtime_metrics=lower_latency,
        deployment_accounting=accounting,
    )
    worse = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=plan,
        runtime_metrics=higher_latency,
        deployment_accounting=accounting,
    )

    assert preferred["secondary_objective_score"] < worse["secondary_objective_score"]
    assert build_success_sla_ranking_key(preferred) < build_success_sla_ranking_key(worse)


def test_static_breakdown_uses_weighted_path_delay_for_service_communication():
    scene = BuiltScene(
        spec=SceneSpec(dataset_root=Path("."), num_edge_servers=3, num_users=1, num_services=2, seed=1),
        edge_nodes=(
            EdgeNodeDefinition(node_id=0, coordinate=Coordinate(x=0, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
            EdgeNodeDefinition(node_id=1, coordinate=Coordinate(x=10, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
            EdgeNodeDefinition(node_id=2, coordinate=Coordinate(x=20, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
        ),
        users=(
            UserDefinition(
                user_id=0,
                coordinate=Coordinate(x=0, y=0),
                start_ms=0,
                interval_ms=10_000,
                closest_node_id=0,
                job_type_id="job-1",
            ),
        ),
        services=(
            ServiceDefinition(service_id="svc-a", original_id="svc-a", total_calls=1, image_layers=tuple()),
            ServiceDefinition(service_id="svc-b", original_id="svc-b", total_calls=1, image_layers=tuple()),
        ),
        job_types=(
            JobTypeDefinition(
                job_type_id="job-1",
                tasks=(
                    JobTaskDefinition(task_id="task_0", service_id="svc-a"),
                    JobTaskDefinition(task_id="task_1", service_id="svc-b", predecessors=("task_0",)),
                ),
                stage_task_ids=(("task_0",), ("task_1",)),
                timeout_ms=500.0,
                frequency=1,
                avg_response_time_ms=0.0,
            ),
        ),
        topology=NetworkTopology(
            adjacency={0: (1, 2), 1: (0, 2), 2: (0, 1)},
            edge_metrics={
                (0, 1): {"wired_delay_ms": 4.0, "bandwidth_mbps": 100.0},
                (1, 2): {"wired_delay_ms": 3.0, "bandwidth_mbps": 100.0},
                (0, 2): {"wired_delay_ms": 20.0, "bandwidth_mbps": 10.0},
            },
        ),
        cloud=CloudNodeDefinition(),
    )
    plan = DeploymentPlan(placements={"svc-a": (0,), "svc-b": (2,)})

    breakdown = calculate_static_breakdown(scene=scene, deployment_plan=plan)

    assert breakdown["static_comm_cost"] == 7.0
