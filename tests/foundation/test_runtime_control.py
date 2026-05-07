from __future__ import annotations

from pathlib import Path

from foundation.contracts.runtime import ReconfigurationAction, ReconfigurationActionType
from foundation.entities import (
    CloudNodeDefinition,
    Coordinate,
    EdgeNodeDefinition,
    JobTaskDefinition,
    JobTypeDefinition,
    ServiceDefinition,
    UserDefinition,
)
from foundation.metrics import DeploymentAccounting, RuntimeMetricsCollector
from foundation.network import NetworkTopology
from foundation.scenes import BuiltScene
from foundation.simulator.reconfiguration import ReconfigurationExecutor
from foundation.simulator.runner import SimulationRunner


def test_runtime_observation_snapshot_tracks_service_node_and_cross_node_stats():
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
        adjacency={0: (1,), 1: (0,)},
    )

    class _Plan:
        name = "manual"

        def plan(self, _scene):
            return type("DeploymentPlan", (), {"placements": {"svc-a": (1,)}})()

    class _CaptureHook:
        tick_interval_ms = 5

        def __init__(self):
            self.snapshots = []

        def on_tick(self, context):
            self.snapshots.append(context.telemetry.build_snapshot(context))

    hook = _CaptureHook()
    SimulationRunner().run(scene, _Plan(), runtime_control_hook=hook)

    snapshot = hook.snapshots[-1]
    assert snapshot.services["svc-a"].instance_count == 1
    assert snapshot.nodes[1].instance_count == 1
    assert snapshot.instances
    assert snapshot.recent_cross_node_ratio > 0.0
    assert snapshot.recent_request_count > 0
    assert snapshot.recent_avg_response_time_ms > 0.0
    assert snapshot.backlog_pressure >= 0.0
    assert snapshot.nodes[0].user_count == 1


def test_reconfiguration_executor_scale_up_and_scale_down_updates_runtime_and_diagnostics():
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
        adjacency={0: (1,), 1: (0,)},
    )
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("DeploymentPlan", (), {"placements": {"svc-a": (0,)}})()
    runner._materialize_placement(context)

    executor = ReconfigurationExecutor(context)
    scale_up = ReconfigurationAction(
        action_type=ReconfigurationActionType.SCALE_UP,
        service_id="svc-a",
        target_node_id=1,
        num_instances=1,
    )
    assert executor.execute(scale_up) is True
    assert len(context.runtime.containers) == 2
    assert len(context.placement_resources["svc-a"]) == 2
    assert context.runtime_diagnostics["scale_up_count"] == 1

    newest_instance_id = max(instance.instance_id for instance in context.runtime.containers)
    scale_down = ReconfigurationAction(
        action_type=ReconfigurationActionType.SCALE_DOWN,
        service_id="svc-a",
        instance_id=newest_instance_id,
        source_node_id=1,
    )
    assert executor.execute(scale_down) is True
    assert len(context.runtime.containers) == 1
    assert len(context.placement_resources["svc-a"]) == 1
    assert context.runtime_diagnostics["scale_down_count"] == 1


def test_reconfiguration_executor_move_relocates_instance_without_losing_service():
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
        adjacency={0: (1,), 1: (0,)},
    )
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("DeploymentPlan", (), {"placements": {"svc-a": (0,)}})()
    runner._materialize_placement(context)

    executor = ReconfigurationExecutor(context)
    instance_id = context.runtime.containers[0].instance_id
    move = ReconfigurationAction(
        action_type=ReconfigurationActionType.MOVE,
        service_id="svc-a",
        instance_id=instance_id,
        source_node_id=0,
        target_node_id=1,
    )

    assert executor.execute(move) is True
    assert all(container.node_id != 0 for container in context.runtime.containers)
    assert any(container.node_id == 1 for container in context.runtime.containers)
    assert context.runtime_diagnostics["migration_count"] == 1


def test_reconfiguration_executor_execute_batch_returns_feedback_and_cost_terms():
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
        adjacency={0: (1,), 1: (0,)},
    )
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("DeploymentPlan", (), {"placements": {"svc-a": (0,)}})()
    runner._materialize_placement(context)

    executor = ReconfigurationExecutor(context)
    instance_id = context.runtime.containers[0].instance_id
    feedback = executor.execute_batch(
        (
            ReconfigurationAction(
                action_type=ReconfigurationActionType.SCALE_UP,
                service_id="svc-a",
                target_node_id=1,
                num_instances=1,
            ),
            ReconfigurationAction(
                action_type=ReconfigurationActionType.MOVE,
                service_id="svc-a",
                instance_id=instance_id,
                source_node_id=0,
                target_node_id=1,
            ),
            ReconfigurationAction(
                action_type=ReconfigurationActionType.SCALE_DOWN,
                service_id="svc-a",
                instance_id=999,
                source_node_id=0,
            ),
        )
    )

    assert len(feedback.proposed_actions) == 3
    assert len(feedback.successful_actions) == 2
    assert len(feedback.failed_actions) == 1
    assert feedback.blocked_counts_by_reason["execution_failed"] == 1
    assert feedback.action_cost_term_raw > 0.0
    assert feedback.migration_cost_term_raw > 0.0


def test_runtime_metrics_collector_merges_runtime_diagnostics():
    collector = RuntimeMetricsCollector()
    collector.record_request(
        response_time_ms=10.0,
        wired_delay_ms=1.0,
        wireless_delay_ms=1.0,
        queueing_delay_ms=2.0,
        processing_delay_ms=6.0,
        timed_out=False,
    )

    metrics = collector.finalize(
        accounting=DeploymentAccounting(),
        num_instances=1,
        scene_fingerprint="scene-1",
        runtime_diagnostics={"scale_up_count": 2, "scene_phase": "burst_on"},
    )

    assert metrics.to_dict()["scale_up_count"] == 2
    assert metrics.to_dict()["scene_phase"] == "burst_on"


def _build_manual_scene(*, job_type, services, adjacency):
    return BuiltScene(
        spec=type(
            "Spec",
            (),
            {
                "dataset_root": Path("."),
                "num_edge_servers": 2,
                "num_users": 1,
                "num_services": len(services),
                "seed": 1,
                "workload_profile": "standard",
                "arrival_pattern": "deterministic",
                "mobility_enabled": False,
                "dynamic_user_activity_enabled": False,
                "episode_time_ms": 80,
            },
        )(),
        edge_nodes=(
            EdgeNodeDefinition(node_id=0, coordinate=Coordinate(x=0, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
            EdgeNodeDefinition(node_id=1, coordinate=Coordinate(x=10, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
        ),
        users=(
            UserDefinition(
                user_id=0,
                coordinate=Coordinate(x=0, y=0),
                start_ms=1,
                interval_ms=1000,
                closest_node_id=0,
                job_type_id=job_type.job_type_id,
            ),
        ),
        services=services,
        job_types=(job_type,),
        topology=NetworkTopology(adjacency=adjacency),
        cloud=CloudNodeDefinition(),
    )
