from pathlib import Path

from foundation.contracts.algorithm import DeploymentPlan
from foundation.contracts.scenes import SceneSpec
from foundation.entities import CloudNodeDefinition, Coordinate, EdgeNodeDefinition, ImageLayer, JobTaskDefinition, JobTypeDefinition, ServiceDefinition, UserDefinition
from foundation.network import NetworkTopology
from foundation.scenes import BuiltScene
from foundation.simulator import SimulationRunner


def test_simulation_runner_materializes_layer_prewarms_and_records_pull_cost():
    scene = BuiltScene(
        spec=SceneSpec(dataset_root=Path("."), num_edge_servers=1, num_users=1, num_services=1, seed=1),
        edge_nodes=(
            EdgeNodeDefinition(
                node_id=0,
                coordinate=Coordinate(x=0, y=0),
                coverage=100,
                max_containers=2,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=4,
                memory_capacity_mb=4000,
                storage_capacity_mb=4000,
                cache_capacity_bytes=200_000_000,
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
                image_layers=(
                    ImageLayer(layer_id="L_BASE_OS", size_bytes=80_000_000),
                    ImageLayer(layer_id="L_RT_PYTHON", size_bytes=55_000_000),
                    ImageLayer(layer_id="L_APP_svc-a", size_bytes=12_000_000),
                ),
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
        topology=NetworkTopology(adjacency={0: tuple()}, edge_metrics={}),
        cloud=CloudNodeDefinition(),
    )
    plan = DeploymentPlan(
        placements={"svc-a": (0,)},
        prewarm_layers={0: ("L_BASE_OS", "L_RT_PYTHON")},
    )

    class _PlanHook:
        name = "prewarm"

        def plan(self, _scene):
            return plan

    captured = {}

    class _Hook:
        def on_episode_end(self, context, metrics):
            captured["accounting"] = context.deployment_accounting
            captured["node"] = context.runtime.edge_nodes[0]

    SimulationRunner().run(scene, _PlanHook(), post_episode_hook=_Hook())

    accounting = captured["accounting"]
    cached_layers = captured["node"].cached_layers
    assert accounting.image_pull_cost > 0.0
    assert "L_BASE_OS" in cached_layers
    assert "L_RT_PYTHON" in cached_layers
    assert len([event for event in accounting.pull_events if event.layer_id == "L_BASE_OS"]) == 1
    assert len([event for event in accounting.pull_events if event.layer_id == "L_RT_PYTHON"]) == 1
