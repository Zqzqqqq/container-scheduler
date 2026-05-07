from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from ch4.algorithms import (
    Chapter4RuntimeController,
    Chapter4RuntimeState,
    NoScalingPolicy,
    RoundRobinPlacementHook,
    ThresholdScalingPolicy,
    build_runtime_state,
)
from ch4.configs import Chapter4EvaluationConfig, Chapter4ScenarioConfig, Chapter4TrainingConfig
from foundation.contracts.runtime import (
    InstanceObservation,
    NodeObservation,
    ReconfigurationAction,
    ReconfigurationActionType,
    ReconfigurationExecutionFeedback,
    RuntimeObservationSnapshot,
    ServiceObservation,
)
from foundation.entities import CloudNodeDefinition, Coordinate, EdgeNodeDefinition, ImageLayer, JobTaskDefinition, JobTypeDefinition, RuntimeEdgeNode, ServiceDefinition
from foundation.network import NetworkTopology
from foundation.scenes import BuiltScene
from foundation.simulator.runner import SimulationRunner


def test_ch4_scenario_config_uses_coupled_defaults():
    config = Chapter4ScenarioConfig(dataset_root=Path("data"))
    spec = config.to_scene_spec()

    assert config.scenario_profile == "coupled"
    assert config.initial_placement == "round_robin"
    assert config.runtime_control_interval_ms == 1000
    assert config.container_decision_interval_ms == 3000
    assert config.central_decision_interval_ms == 6000
    assert spec.arrival_pattern == "mixed"
    assert spec.mobility_enabled is True
    assert spec.dynamic_user_activity_enabled is True


def test_ch4_evaluation_config_defaults_to_phase1_algorithms():
    config = Chapter4EvaluationConfig(dataset_root=Path("data"))

    assert config.algorithms == ("no_scaling", "threshold_scaling")
    assert config.output_formats == ("json", "csv")


def test_round_robin_placement_hook_places_each_service_once():
    scene = BuiltScene(
        spec=SimpleNamespace(
            dataset_root=Path("."),
            num_edge_servers=2,
            num_users=1,
            num_services=3,
            seed=1,
            workload_profile="standard",
            arrival_pattern="deterministic",
            mobility_enabled=False,
            dynamic_user_activity_enabled=False,
            episode_time_ms=50,
        ),
        edge_nodes=(
            EdgeNodeDefinition(node_id=0, coordinate=Coordinate(x=0, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
            EdgeNodeDefinition(node_id=1, coordinate=Coordinate(x=10, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
        ),
        users=tuple(),
        services=(
            ServiceDefinition(service_id="svc-a", original_id="svc-a", total_calls=1, image_layers=tuple()),
            ServiceDefinition(service_id="svc-b", original_id="svc-b", total_calls=1, image_layers=tuple()),
            ServiceDefinition(service_id="svc-c", original_id="svc-c", total_calls=1, image_layers=tuple()),
        ),
        job_types=tuple(),
        topology=NetworkTopology(adjacency={0: (1,), 1: (0,)}),
        cloud=CloudNodeDefinition(),
    )

    plan = RoundRobinPlacementHook().plan(scene)
    assert plan.placements == {"svc-a": (0,), "svc-b": (1,), "svc-c": (0,)}


def test_no_scaling_policy_returns_no_actions():
    state = Chapter4RuntimeState(
        snapshot=_snapshot(),
        temporal_pressure=0.0,
        spatial_imbalance=0.0,
        deployment_quality=1.0,
        scene_phase="burst_off_hotspot_0",
    )

    assert NoScalingPolicy().decide(state, context=None) == ()


def test_threshold_scaling_policy_scales_up_and_never_emits_move():
    policy = ThresholdScalingPolicy()
    scene = BuiltScene(
        spec=SimpleNamespace(),
        edge_nodes=tuple(),
        users=tuple(),
        services=(
            ServiceDefinition(
                service_id="svc-a",
                original_id="svc-a",
                total_calls=1,
                image_layers=(ImageLayer(layer_id="L1", size_bytes=1024),),
            ),
        ),
        job_types=tuple(),
        topology=NetworkTopology(adjacency={0: (1,), 1: (0,)}),
        cloud=CloudNodeDefinition(),
    )
    context = SimpleNamespace(
        runtime=SimpleNamespace(
            scene=scene,
            edge_nodes=[
                RuntimeEdgeNode(
                    definition=EdgeNodeDefinition(node_id=0, coordinate=Coordinate(x=0, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
                    cache_capacity_bytes=4096,
                ),
                RuntimeEdgeNode(
                    definition=EdgeNodeDefinition(node_id=1, coordinate=Coordinate(x=10, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
                    cache_capacity_bytes=4096,
                ),
            ],
        )
    )
    context.runtime.edge_nodes[1].cache_layer(ImageLayer(layer_id="L1", size_bytes=1024))

    state = Chapter4RuntimeState(
        snapshot=_snapshot(
            services={
                "svc-a": ServiceObservation(
                    service_id="svc-a",
                    instance_ids=(1,),
                    instance_count=1,
                    active_requests=1,
                    queue_length=20,
                    processed_requests=0,
                    recent_requests=10,
                    recent_timeouts=0,
                    recent_timeout_rate=0.0,
                ),
            },
            nodes={
                0: NodeObservation(
                    node_id=0,
                    instance_ids=(1,),
                    instance_count=1,
                    active_requests=1,
                    queue_length=20,
                    user_count=0,
                    cached_layer_count=0,
                    headroom=0.2,
                    local_user_density=0.0,
                ),
                1: NodeObservation(
                    node_id=1,
                    instance_ids=tuple(),
                    instance_count=0,
                    active_requests=0,
                    queue_length=0,
                    user_count=5,
                    cached_layer_count=1,
                    headroom=1.0,
                    local_user_density=1.0,
                ),
            },
        ),
        temporal_pressure=1.0,
        spatial_imbalance=0.5,
        deployment_quality=0.2,
        scene_phase="burst_on_hotspot_0",
    )

    actions = policy.decide(state, context)
    assert len(actions) == 1
    assert actions[0].action_type.value == "scale_up"
    assert actions[0].target_node_id == 1


def test_threshold_scaling_policy_scales_down_low_pressure_instance():
    policy = ThresholdScalingPolicy()
    state = Chapter4RuntimeState(
        snapshot=_snapshot(
            services={
                "svc-a": ServiceObservation(
                    service_id="svc-a",
                    instance_ids=(1, 2),
                    instance_count=2,
                    active_requests=0,
                    queue_length=2,
                    processed_requests=10,
                    recent_requests=4,
                    recent_timeouts=0,
                    recent_timeout_rate=0.0,
                ),
            },
            instances={
                1: InstanceObservation(
                    instance_id=1,
                    service_id="svc-a",
                    node_id=0,
                    active_requests=0,
                    queue_length=0,
                    processed_requests=5,
                ),
                2: InstanceObservation(
                    instance_id=2,
                    service_id="svc-a",
                    node_id=1,
                    active_requests=0,
                    queue_length=2,
                    processed_requests=5,
                ),
            },
        ),
        temporal_pressure=0.0,
        spatial_imbalance=0.2,
        deployment_quality=0.5,
        scene_phase="burst_off_hotspot_1",
    )

    actions = policy.decide(state, context=SimpleNamespace(runtime=SimpleNamespace(scene=SimpleNamespace(services=tuple()), edge_nodes=[])))
    assert len(actions) == 1
    assert actions[0].action_type.value == "scale_down"
    assert actions[0].instance_id == 1


def test_runtime_controller_applies_hotspot_pull_and_updates_diagnostics():
    scene = _build_controller_scene()
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("DeploymentPlan", (), {"placements": {"svc-a": (0,)}})()
    runner._materialize_placement(context)

    config = Chapter4ScenarioConfig(
        dataset_root=Path("data"),
        hotspot_rotation_period_ms=1,
        hotspot_pull_strength=1.0,
        hotspot_group_count=1,
        mobility_enabled=True,
        dynamic_user_activity_enabled=True,
    )
    controller = Chapter4RuntimeController(config=config, policy=NoScalingPolicy())

    before = (context.runtime.users[0].coordinate.x, context.runtime.users[0].coordinate.y)
    controller.apply_scene_dynamics(context, now_ms=10.0)
    after = (context.runtime.users[0].coordinate.x, context.runtime.users[0].coordinate.y)
    assert after != before

    controller.on_tick(context)
    assert "scene_phase" in context.runtime_diagnostics
    assert "temporal_pressure" in context.runtime_diagnostics
    assert "spatial_imbalance" in context.runtime_diagnostics
    assert "deployment_quality" in context.runtime_diagnostics


def test_build_runtime_state_derives_marl_features_from_snapshot_and_context():
    scene = _build_controller_scene()
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("DeploymentPlan", (), {"placements": {"svc-a": (0,)}})()
    runner._materialize_placement(context)
    context.deployment_accounting.resource_time_cost = 12.5
    context.deployment_accounting.image_pull_cost = 4.0
    context.deployment_accounting.migration_cost_total = 3.0

    snapshot = _snapshot(
        services={
            "svc-a": ServiceObservation(
                service_id="svc-a",
                instance_ids=(1,),
                instance_count=1,
                active_requests=1,
                queue_length=3,
                processed_requests=4,
                recent_requests=4,
                recent_timeouts=1,
                recent_timeout_rate=0.25,
            ),
        },
        instances={
            1: InstanceObservation(
                instance_id=1,
                service_id="svc-a",
                node_id=0,
                active_requests=1,
                queue_length=3,
                processed_requests=4,
            ),
        },
        nodes={
            0: NodeObservation(
                node_id=0,
                instance_ids=(1,),
                instance_count=1,
                active_requests=1,
                queue_length=3,
                user_count=1,
                cached_layer_count=0,
                headroom=0.75,
                local_user_density=1.0,
            ),
            1: NodeObservation(
                node_id=1,
                instance_ids=tuple(),
                instance_count=0,
                active_requests=0,
                queue_length=0,
                user_count=0,
                cached_layer_count=0,
                headroom=1.0,
                local_user_density=0.0,
            ),
        },
        recent_cross_node_ratio=0.5,
        recent_request_count=4,
        recent_avg_response_time_ms=12.0,
        backlog_pressure=0.75,
    )

    state = build_runtime_state(
        snapshot=snapshot,
        context=context,
        config=Chapter4ScenarioConfig(dataset_root=Path("data")),
        qos_virtual_queue=0.3,
        resource_time_cost_delta=1.25,
        pull_cost_delta=0.5,
        migration_cost_delta=0.25,
    )

    assert state.service_instances["svc-a"] == 1
    assert state.service_loads["svc-a"] == 3.0
    assert state.service_qos_violations["svc-a"] == 0.25
    assert state.node_container_counts[0] == 1
    assert state.node_resources[0]["max_containers"] == 4.0
    assert state.total_cost == 1.0
    assert state.global_qos_satisfaction == 0.75
    assert state.effective_response_time_ms == 12.0
    assert state.pending_rate == 0.75
    assert state.cross_node_call_ratio == 0.5
    assert state.qos_virtual_queue == 0.3
    assert round(state.qos_excess, 2) == 0.17
    assert state.resource_time_cost_delta == 1.25
    assert state.pull_cost_delta == 0.5
    assert state.migration_cost_delta == 0.25
    assert state.total_operating_cost == 19.5
    assert state.cloud_actor_obs
    assert state.migration_actor_obs_batch
    assert len(state.global_critic_state) > len(next(iter(state.migration_actor_obs_batch.values())))
    assert len(state.global_critic_state) > len(state.cloud_actor_obs)


def test_runtime_controller_delays_reward_until_reward_window_steps():
    scene = _build_controller_scene()
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("DeploymentPlan", (), {"placements": {"svc-a": (0,)}})()
    runner._materialize_placement(context)

    class _TrainingPolicy:
        def __init__(self):
            self.decide_calls = 0
            self.update_calls = []

        def decide(self, state, context):
            self.decide_calls += 1
            if self.decide_calls == 1:
                return (
                    ReconfigurationAction(
                        action_type=ReconfigurationActionType.SCALE_UP,
                        service_id="svc-a",
                        target_node_id=1,
                        num_instances=1,
                    ),
                )
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            self.update_calls.append(
                {
                    "actions": actions,
                    "reward": reward,
                    "done": done,
                    "feedback": getattr(context, "last_reconfiguration_feedback", None),
                    "next_state": next_state,
                }
            )

    policy = _TrainingPolicy()
    controller = Chapter4RuntimeController(
        config=Chapter4TrainingConfig(
            dataset_root=Path("data"),
            rollout_horizon_steps=4,
            reward_window_steps=3,
        ),
        policy=policy,
    )

    controller.on_tick(context)
    context.simpy_env.run(until=1)
    controller.on_tick(context)
    context.simpy_env.run(until=2)
    controller.on_tick(context)

    assert len(policy.update_calls) == 0

    context.simpy_env.run(until=3)
    controller.on_tick(context)

    assert len(policy.update_calls) == 1
    assert policy.update_calls[0]["done"] is False
    assert len(policy.update_calls[0]["actions"]) == 1
    assert policy.update_calls[0]["feedback"] is not None
    assert len(policy.update_calls[0]["feedback"].successful_actions) == 1


def test_runtime_controller_tracks_lyapunov_queue_and_diagnostics():
    scene = _build_controller_scene()
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("DeploymentPlan", (), {"placements": {"svc-a": (0,)}})()
    runner._materialize_placement(context)

    snapshots = [
        _snapshot(
            services={
                "svc-a": ServiceObservation(
                    service_id="svc-a",
                    instance_ids=(1,),
                    instance_count=1,
                    active_requests=1,
                    queue_length=6,
                    processed_requests=1,
                    recent_requests=10,
                    recent_timeouts=2,
                    recent_timeout_rate=0.2,
                ),
            },
            nodes={
                0: NodeObservation(
                    node_id=0,
                    instance_ids=(1,),
                    instance_count=1,
                    active_requests=1,
                    queue_length=6,
                    user_count=1,
                    cached_layer_count=0,
                    headroom=0.5,
                    local_user_density=1.0,
                ),
                1: NodeObservation(
                    node_id=1,
                    instance_ids=tuple(),
                    instance_count=0,
                    active_requests=0,
                    queue_length=0,
                    user_count=0,
                    cached_layer_count=0,
                    headroom=1.0,
                    local_user_density=0.0,
                ),
            },
            recent_timeout_rate=0.2,
            recent_request_count=10,
            recent_avg_response_time_ms=50.0,
            backlog_pressure=0.6,
        ),
        _snapshot(
            services={
                "svc-a": ServiceObservation(
                    service_id="svc-a",
                    instance_ids=(1,),
                    instance_count=1,
                    active_requests=0,
                    queue_length=1,
                    processed_requests=4,
                    recent_requests=10,
                    recent_timeouts=0,
                    recent_timeout_rate=0.01,
                ),
            },
            nodes={
                0: NodeObservation(
                    node_id=0,
                    instance_ids=(1,),
                    instance_count=1,
                    active_requests=0,
                    queue_length=1,
                    user_count=1,
                    cached_layer_count=0,
                    headroom=0.5,
                    local_user_density=1.0,
                ),
                1: NodeObservation(
                    node_id=1,
                    instance_ids=tuple(),
                    instance_count=0,
                    active_requests=0,
                    queue_length=0,
                    user_count=0,
                    cached_layer_count=0,
                    headroom=1.0,
                    local_user_density=0.0,
                ),
            },
            recent_timeout_rate=0.01,
            recent_request_count=10,
            recent_avg_response_time_ms=12.0,
            backlog_pressure=0.1,
        ),
    ]

    captured_states = []

    class _CapturePolicy:
        def decide(self, state, context):
            _ = context
            captured_states.append(state)
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

    context.telemetry = SimpleNamespace(build_snapshot=lambda _context: snapshots.pop(0))
    context.reconfiguration = SimpleNamespace(execute_batch=lambda actions: ReconfigurationExecutionFeedback(proposed_actions=tuple(actions)))

    controller = Chapter4RuntimeController(
        config=Chapter4ScenarioConfig(dataset_root=Path("data"), scenario_profile="static"),
        policy=_CapturePolicy(),
    )

    controller.on_tick(context)
    context.simpy_env.run(until=1)
    controller.on_tick(context)

    assert round(captured_states[0].qos_virtual_queue, 2) == 0.12
    assert round(captured_states[1].qos_virtual_queue, 2) == 0.05
    assert round(context.runtime_diagnostics["lyapunov_queue_mean"], 3) == 0.085
    assert round(context.runtime_diagnostics["lyapunov_queue_max"], 2) == 0.12


def test_qos_feasible_depends_only_on_timeout_rate_not_response_time():
    scene = _build_controller_scene()
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = type("DeploymentPlan", (), {"placements": {"svc-a": (0,)}})()
    runner._materialize_placement(context)

    snapshot = _snapshot(
        services={
            "svc-a": ServiceObservation(
                service_id="svc-a",
                instance_ids=(1,),
                instance_count=1,
                active_requests=0,
                queue_length=0,
                processed_requests=10,
                recent_requests=10,
                recent_timeouts=0,
                recent_timeout_rate=0.01,
            ),
        },
        instances={
            1: InstanceObservation(
                instance_id=1,
                service_id="svc-a",
                node_id=0,
                active_requests=0,
                queue_length=0,
                processed_requests=10,
            )
        },
        nodes={
            0: NodeObservation(
                node_id=0,
                instance_ids=(1,),
                instance_count=1,
                active_requests=0,
                queue_length=0,
                user_count=1,
                cached_layer_count=0,
                headroom=0.75,
                local_user_density=1.0,
            ),
            1: NodeObservation(
                node_id=1,
                instance_ids=tuple(),
                instance_count=0,
                active_requests=0,
                queue_length=0,
                user_count=0,
                cached_layer_count=0,
                headroom=1.0,
                local_user_density=0.0,
            ),
        },
        recent_timeout_rate=0.01,
        recent_request_count=10,
        recent_avg_response_time_ms=800.0,
        backlog_pressure=0.0,
    )
    context.telemetry = SimpleNamespace(build_snapshot=lambda _context: snapshot)
    context.reconfiguration = SimpleNamespace(execute_batch=lambda actions: ReconfigurationExecutionFeedback(proposed_actions=tuple(actions)))

    controller = Chapter4RuntimeController(
        config=Chapter4ScenarioConfig(dataset_root=Path("data"), scenario_profile="static"),
        policy=NoScalingPolicy(),
    )

    controller.on_tick(context)

    assert context.runtime_diagnostics["qos_feasible"] == 1.0


def test_runtime_controller_does_not_apply_external_lyapunov_action_filter():
    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter4TrainingConfig(
        dataset_root=repo_root / "data",
        num_edge_servers=50,
        num_users=300,
        num_services=12,
        episode_time_ms=60_000,
        episodes=1,
        train_seeds=(42,),
        eval_seeds=(142,),
    )
    from foundation.scenes import SceneBuilder
    from ch4.algorithms import CloudContainerMARLPolicy

    scene = SceneBuilder(config.dataset_root).build(config.to_scene_spec(seed=42))
    runner = SimulationRunner()
    context = runner._build_context(scene)
    context.placement_plan = RoundRobinPlacementHook().plan(scene)
    runner._materialize_placement(context)
    runner._register_nodes(context)
    runner._register_users(context)
    context.simpy_env.run(until=5000)

    controller = Chapter4RuntimeController(
        config=config,
        policy=CloudContainerMARLPolicy(config=config),
    )
    context.deployment_accounting.sync_resource_time(float(context.simpy_env.now))
    snapshot = context.telemetry.build_snapshot(context)
    state = build_runtime_state(
        snapshot,
        context,
        config=config,
        scene_phase=controller._scene_phase(float(context.simpy_env.now)),
    )
    actions = tuple(controller.policy.central_agent.decide(state, context))
    actions += tuple(controller.policy.container_agent_bank.decide(state, context, cloud_guidance={}))

    controller.on_tick(context)
    assert tuple(context.last_reconfiguration_feedback.proposed_actions)


def _snapshot(
    *,
    services=None,
    nodes=None,
    instances=None,
    recent_cross_node_ratio=0.0,
    recent_timeout_rate=0.0,
    recent_request_count=0,
    recent_avg_response_time_ms=0.0,
    backlog_pressure=0.0,
):
    return RuntimeObservationSnapshot(
        timestamp_ms=0.0,
        services=services or {},
        nodes=nodes or {},
        instances=instances or {},
        recent_cross_node_ratio=recent_cross_node_ratio,
        recent_timeout_rate=recent_timeout_rate,
        total_active_requests=0,
        total_queue_length=0,
        recent_request_count=recent_request_count,
        recent_avg_response_time_ms=recent_avg_response_time_ms,
        backlog_pressure=backlog_pressure,
    )


def _build_controller_scene():
    job_type = JobTypeDefinition(
        job_type_id="Job1",
        tasks=(JobTaskDefinition(task_id="task_0", service_id="svc-a"),),
        stage_task_ids=(("task_0",),),
        timeout_ms=500.0,
        frequency=1,
        avg_response_time_ms=0.0,
    )
    return BuiltScene(
        spec=SimpleNamespace(
            dataset_root=Path("."),
            num_edge_servers=2,
            num_users=1,
            num_services=1,
            seed=1,
            workload_profile="standard",
            arrival_pattern="deterministic",
            mobility_enabled=True,
            dynamic_user_activity_enabled=True,
            episode_time_ms=50,
        ),
        edge_nodes=(
            EdgeNodeDefinition(node_id=0, coordinate=Coordinate(x=0, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
            EdgeNodeDefinition(node_id=1, coordinate=Coordinate(x=1000, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
        ),
        users=(
            SimpleNamespace(
                user_id=0,
                coordinate=Coordinate(x=0, y=0),
                start_ms=1,
                interval_ms=1000,
                closest_node_id=0,
                job_type_id="Job1",
                arrival_pattern="deterministic",
                activity_threshold=0.0,
                speed_mps=0.0,
                direction_rad=0.0,
                movement_interval_ms=100,
                runtime_seed=1,
            ),
        ),
        services=(ServiceDefinition(service_id="svc-a", original_id="svc-a", total_calls=1, image_layers=tuple()),),
        job_types=(job_type,),
        topology=NetworkTopology(adjacency={0: (1,), 1: (0,)}),
        cloud=CloudNodeDefinition(),
    )
