from pathlib import Path

from ch3.algorithms import (
    Chapter3GeneticPlacementAlgorithm,
    Chapter3GreedyPlacementAlgorithm,
    Chapter3RandomPlacementAlgorithm,
    Chapter3SimulatedAnnealingPlacementAlgorithm,
)
from ch3.configs.eval import Chapter3EvaluationConfig
from ch3.objectives.evaluation import calculate_static_proxy_breakdown
from foundation.contracts.algorithm import DeploymentPlan
from foundation.contracts.scenes import SceneSpec
from foundation.entities import CloudNodeDefinition, Coordinate, EdgeNodeDefinition, JobTaskDefinition, JobTypeDefinition, ServiceDefinition, UserDefinition
from foundation.network import NetworkTopology
from foundation.scenes import BuiltScene
from foundation.scenes import SceneBuilder


def _build_scene():
    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3EvaluationConfig(dataset_root=repo_root / "data", num_edge_servers=12, num_users=24, num_services=6, seed=7)
    return SceneBuilder(config.dataset_root).build(config.to_scene_spec())


def _assert_plan_is_valid(scene, plan):
    assert plan.instance_count() > 0
    nodes_by_id = {node.node_id: node for node in scene.edge_nodes}
    placements_by_node = {node.node_id: 0 for node in scene.edge_nodes}
    for service in scene.services:
        node_ids = plan.placements[service.service_id]
        assert node_ids
        for node_id in node_ids:
            assert node_id in nodes_by_id
            placements_by_node[node_id] += 1
    for node_id, count in placements_by_node.items():
        assert count <= nodes_by_id[node_id].max_containers


def test_random_baseline_produces_reproducible_valid_plan():
    scene = _build_scene()
    plan_a = Chapter3RandomPlacementAlgorithm(seed=11).plan(scene)
    plan_b = Chapter3RandomPlacementAlgorithm(seed=11).plan(scene)

    assert plan_a.placements == plan_b.placements
    _assert_plan_is_valid(scene, plan_a)


def test_greedy_baseline_produces_valid_plan():
    scene = _build_scene()
    plan = Chapter3GreedyPlacementAlgorithm().plan(scene)

    _assert_plan_is_valid(scene, plan)
    assert plan.metadata["strategy"] == "greedy"


def test_genetic_baseline_produces_valid_plan():
    scene = _build_scene()
    plan = Chapter3GeneticPlacementAlgorithm(seed=13, population_size=8, generations=6).plan(scene)

    _assert_plan_is_valid(scene, plan)
    assert plan.metadata["strategy"] == "genetic"


def test_simulated_annealing_baseline_produces_valid_plan():
    scene = _build_scene()
    plan = Chapter3SimulatedAnnealingPlacementAlgorithm(seed=17, max_iterations=20).plan(scene)

    _assert_plan_is_valid(scene, plan)
    assert plan.metadata["strategy"] == "simulated_annealing"


def test_baseline_feasibility_respects_explicit_resource_capacities():
    scene = BuiltScene(
        spec=SceneSpec(dataset_root=Path("."), num_edge_servers=2, num_users=1, num_services=1, seed=1),
        edge_nodes=(
            EdgeNodeDefinition(
                node_id=0,
                coordinate=Coordinate(x=0, y=0),
                coverage=100,
                max_containers=4,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=1,
                memory_capacity_mb=1000,
                storage_capacity_mb=1000,
            ),
            EdgeNodeDefinition(
                node_id=1,
                coordinate=Coordinate(x=10, y=0),
                coverage=100,
                max_containers=4,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=8,
                memory_capacity_mb=8000,
                storage_capacity_mb=8000,
            ),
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
            ServiceDefinition(
                service_id="svc-a",
                original_id="svc-a",
                total_calls=1,
                image_layers=tuple(),
                cpu_units=2,
                memory_mb=2000,
                storage_mb=2000,
            ),
        ),
        job_types=(
            JobTypeDefinition(
                job_type_id="job-1",
                tasks=(JobTaskDefinition(task_id="task_0", service_id="svc-a"),),
                stage_task_ids=(("task_0",),),
                timeout_ms=500.0,
                frequency=1,
                avg_response_time_ms=0.0,
            ),
        ),
        topology=NetworkTopology(adjacency={0: (1,), 1: (0,)}),
        cloud=CloudNodeDefinition(),
    )
    algorithm = Chapter3GreedyPlacementAlgorithm()

    feasible = algorithm._feasible_node_ids(
        scene,
        node_loads={0: 0, 1: 0},
        resource_loads={
            0: {"cpu": 0, "memory": 0, "storage": 0},
            1: {"cpu": 0, "memory": 0, "storage": 0},
        },
        service=scene.services[0],
        count=1,
    )

    assert feasible == [1]


def test_greedy_baseline_score_uses_static_proxy_secondary_objective():
    scene = _build_scene()
    algorithm = Chapter3GreedyPlacementAlgorithm()
    plan = DeploymentPlan(
        placements={service.service_id: (scene.edge_nodes[0].node_id,) for service in scene.services}
    )

    score = algorithm._score_plan(scene=scene, plan=dict(plan.placements))
    proxy = calculate_static_proxy_breakdown(scene=scene, deployment_plan=plan)

    assert score == proxy["secondary_objective_score"]
