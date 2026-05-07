from pathlib import Path

from foundation.contracts.scenes import SceneSpec
from foundation.entities import CloudNodeDefinition, Coordinate, EdgeNodeDefinition, JobTaskDefinition, JobTypeDefinition, ServiceDefinition, UserDefinition
from foundation.network import NetworkTopology
from foundation.scenes import BuiltScene, SceneBuilder
from foundation.simulator import NoOpPlacementAlgorithm, SimulationRunner
from foundation.simulator.routing import NearestHopRoutingPolicy


class _CaptureHook:
    def __init__(self):
        self.metrics = None
        self.context = None

    def on_episode_end(self, context, metrics):
        self.context = context
        self.metrics = metrics


def test_simulation_runner_returns_raw_runtime_metrics_shape():
    repo_root = Path(__file__).resolve().parents[2]
    scene = SceneBuilder(repo_root / "data").build(
        SceneSpec(dataset_root=repo_root / "data", num_edge_servers=8, num_users=30, num_services=5, seed=7)
    )
    metrics = SimulationRunner().run(scene, NoOpPlacementAlgorithm())
    as_dict = metrics.to_dict()
    assert "avg_response_time_ms" in as_dict
    assert "success_rate" in as_dict
    assert "timeout_rate" in as_dict
    assert "image_pull_cost" in as_dict
    assert "resource_cost" in as_dict
    assert "scene_fingerprint" in as_dict
    assert "qos_first_score" not in as_dict
    assert metrics.num_instances > 0


def test_post_episode_hook_receives_metrics_and_accounting():
    repo_root = Path(__file__).resolve().parents[2]
    scene = SceneBuilder(repo_root / "data").build(
        SceneSpec(dataset_root=repo_root / "data", num_edge_servers=8, num_users=20, num_services=4, seed=11)
    )
    hook = _CaptureHook()
    metrics = SimulationRunner().run(scene, NoOpPlacementAlgorithm(), post_episode_hook=hook)
    assert hook.metrics is metrics
    assert hook.context is not None
    assert hook.context.deployment_accounting.pull_events
    assert hook.context.runtime.requests


def test_nearest_hop_routing_policy_prefers_fewer_hops():
    scene = _build_manual_scene(
        job_type=JobTypeDefinition(
            job_type_id="Job1",
            tasks=(JobTaskDefinition(task_id="task_0", service_id="svc-a"),),
            stage_task_ids=(("task_0",),),
            timeout_ms=500.0,
            frequency=1,
            avg_response_time_ms=0.0,
        ),
        services=(ServiceDefinition(service_id="svc-a", original_id="svc-a", total_calls=1, image_layers=tuple()),),
        adjacency={0: (1,), 1: (0, 2), 2: (1,)},
    )
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("PlacementPlan", (), {"placements": {"svc-a": (1, 2)}})()
    runner._materialize_placement(context)

    far_handle = context.placement_resources["svc-a"][1]
    far_handle.instance.active_requests = 100
    selected = NearestHopRoutingPolicy().select_handle(context, "svc-a", origin_node_id=0)

    assert selected.instance.node_id == 1


def test_nearest_hop_routing_policy_prefers_lower_weighted_delay_when_hops_tie():
    scene = _build_manual_scene(
        job_type=JobTypeDefinition(
            job_type_id="Job1",
            tasks=(JobTaskDefinition(task_id="task_0", service_id="svc-a"),),
            stage_task_ids=(("task_0",),),
            timeout_ms=500.0,
            frequency=1,
            avg_response_time_ms=0.0,
        ),
        services=(ServiceDefinition(service_id="svc-a", original_id="svc-a", total_calls=1, image_layers=tuple()),),
        adjacency={0: (1, 2), 1: (0,), 2: (0,)},
        edge_metrics={
            (0, 1): {"wired_delay_ms": 10.0, "bandwidth_mbps": 100.0},
            (0, 2): {"wired_delay_ms": 4.0, "bandwidth_mbps": 100.0},
        },
    )
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("PlacementPlan", (), {"placements": {"svc-a": (1, 2)}})()
    runner._materialize_placement(context)

    selected = NearestHopRoutingPolicy().select_handle(context, "svc-a", origin_node_id=0)

    assert selected.instance.node_id == 2


def test_simulation_runner_executes_parallel_stage_as_barrier():
    scene = _build_manual_scene(
        job_type=JobTypeDefinition(
            job_type_id="Job1",
            tasks=(
                JobTaskDefinition(task_id="task_0", service_id="svc-a"),
                JobTaskDefinition(task_id="task_1", service_id="svc-b", predecessors=("task_0",)),
                JobTaskDefinition(task_id="task_2", service_id="svc-c", predecessors=("task_0",)),
                JobTaskDefinition(task_id="task_3", service_id="svc-d", predecessors=("task_1", "task_2")),
            ),
            stage_task_ids=(("task_0",), ("task_1", "task_2"), ("task_3",)),
            timeout_ms=500.0,
            frequency=1,
            avg_response_time_ms=0.0,
        ),
        services=(
            ServiceDefinition(service_id="svc-a", original_id="svc-a", total_calls=1, image_layers=tuple(), cpu_units=2),
            ServiceDefinition(service_id="svc-b", original_id="svc-b", total_calls=1, image_layers=tuple(), cpu_units=2),
            ServiceDefinition(service_id="svc-c", original_id="svc-c", total_calls=1, image_layers=tuple(), cpu_units=2),
            ServiceDefinition(service_id="svc-d", original_id="svc-d", total_calls=1, image_layers=tuple(), cpu_units=2),
        ),
        adjacency={0: (1,), 1: (0,)},
    )

    class _Plan:
        name = "manual"

        def plan(self, _scene):
            return type(
                "DeploymentPlan",
                (),
                {
                    "placements": {
                        "svc-a": (0,),
                        "svc-b": (0,),
                        "svc-c": (0,),
                        "svc-d": (0,),
                    }
                },
            )()

    hook = _CaptureHook()
    metrics = SimulationRunner().run(scene, _Plan(), post_episode_hook=hook)

    assert metrics.total_requests == 1
    assert metrics.avg_response_time_ms < 70.0
    assert hook.context is not None
    assert len(hook.context.runtime.requests) == 4


def test_simulation_runner_uses_weighted_shortest_path_for_wired_delay():
    scene = _build_manual_scene(
        job_type=JobTypeDefinition(
            job_type_id="Job1",
            tasks=(JobTaskDefinition(task_id="task_0", service_id="svc-a"),),
            stage_task_ids=(("task_0",),),
            timeout_ms=500.0,
            frequency=1,
            avg_response_time_ms=0.0,
        ),
        services=(ServiceDefinition(service_id="svc-a", original_id="svc-a", total_calls=1, image_layers=tuple()),),
        adjacency={0: (1, 2), 1: (0, 2), 2: (0, 1)},
        edge_metrics={
            (0, 1): {"wired_delay_ms": 4.0, "bandwidth_mbps": 100.0},
            (1, 2): {"wired_delay_ms": 3.0, "bandwidth_mbps": 100.0},
            (0, 2): {"wired_delay_ms": 20.0, "bandwidth_mbps": 10.0},
        },
    )

    class _Plan:
        name = "weighted"

        def plan(self, _scene):
            return type("DeploymentPlan", (), {"placements": {"svc-a": (2,)}})()

    metrics = SimulationRunner().run(scene, _Plan())

    assert metrics.avg_wired_delay_ms == 7.0


def _build_manual_scene(*, job_type, services, adjacency, edge_metrics=None):
    spec = SceneSpec(
        dataset_root=Path("."),
        num_edge_servers=3,
        num_users=1,
        num_services=len(services),
        seed=1,
        episode_time_ms=200,
    )
    return BuiltScene(
        spec=spec,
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
                job_type_id=job_type.job_type_id,
            ),
        ),
        services=services,
        job_types=(job_type,),
        topology=NetworkTopology(adjacency=adjacency, edge_metrics=edge_metrics or {}),
        cloud=CloudNodeDefinition(),
    )
