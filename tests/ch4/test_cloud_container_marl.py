from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ch4.algorithms.runtime import Chapter4RuntimeState
from foundation.contracts.runtime import (
    InstanceObservation,
    NodeObservation,
    ReconfigurationAction,
    ReconfigurationActionType,
    RuntimeObservationSnapshot,
    ServiceObservation,
)
from foundation.entities import (
    CloudNodeDefinition,
    Coordinate,
    EdgeNodeDefinition,
    JobTaskDefinition,
    JobTypeDefinition,
    RuntimeEdgeNode,
    ServiceDefinition,
)
from foundation.network import NetworkTopology
from foundation.scenes import BuiltScene


def test_central_capacity_agent_rule_fallback_scales_up_hot_service():
    from ch4.algorithms.central_agent import CentralCapacityAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    context = _build_context()
    state = _state()
    agent = CentralCapacityAgent(config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=True))

    actions = agent.decide(state, context)

    assert len(actions) == 1
    assert actions[0].action_type == ReconfigurationActionType.SCALE_UP
    assert actions[0].service_id == "svc-a"
    assert actions[0].target_node_id == 1


def test_central_capacity_agent_learned_mode_records_pending_rollout():
    from ch4.algorithms.central_agent import CentralCapacityAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    context = _build_context()
    state = _state()
    agent = CentralCapacityAgent(config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=False, epsilon_start=1.0))

    actions = agent.decide(state, context)

    assert agent._pending_per_service
    assert all(action.action_type in (ReconfigurationActionType.SCALE_UP, ReconfigurationActionType.SCALE_DOWN) for action in actions)


def test_container_migration_agent_rule_fallback_moves_to_lower_pressure_node():
    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    context = _build_context()
    state = _state()
    agent = ContainerMigrationAgent(config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=True))

    actions = agent.decide(state, context, service_id="svc-a")

    assert len(actions) == 1
    assert actions[0].action_type == ReconfigurationActionType.MOVE
    assert actions[0].instance_id == 1
    assert actions[0].target_node_id == 1


def test_container_migration_agent_learned_mode_records_pending_decision():
    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    context = _build_context()
    state = _state()
    agent = ContainerMigrationAgent(config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=False, epsilon_start=1.0))

    actions = agent.decide(state, context, service_id="svc-a")

    assert 1 in agent._pending_rollouts
    assert all(action.action_type == ReconfigurationActionType.MOVE for action in actions)


def test_container_migration_agent_does_not_defer_move_for_cloud_guidance():
    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    context = _build_context()
    state = _state()
    agent = ContainerMigrationAgent(config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=True))

    actions = agent.decide(state, context, service_id="svc-a", cloud_guidance={"svc-a": 1.0})

    assert len(actions) == 1
    assert actions[0].action_type == ReconfigurationActionType.MOVE


def test_cloud_container_marl_policy_limits_duplicate_actions():
    from ch4.algorithms.cloud_container_marl import CloudContainerMARLPolicy
    from ch4.configs import Chapter4MARLPolicyConfig

    class _CentralStub:
        def decide(self, state, context):
            return (
                ReconfigurationAction(
                    action_type=ReconfigurationActionType.SCALE_UP,
                    service_id="svc-a",
                    target_node_id=1,
                ),
            )

        def update(self, *args, **kwargs):
            return None

        def reset(self):
            return None

    class _ContainerStub:
        def decide(self, state, context, service_id=None, cloud_guidance=None):
            _ = state
            _ = context
            _ = service_id
            _ = cloud_guidance
            return (
                ReconfigurationAction(
                    action_type=ReconfigurationActionType.MOVE,
                    service_id="svc-a",
                    instance_id=1,
                    source_node_id=0,
                    target_node_id=1,
                ),
                ReconfigurationAction(
                    action_type=ReconfigurationActionType.MOVE,
                    service_id="svc-a",
                    instance_id=1,
                    source_node_id=0,
                    target_node_id=1,
                ),
            )

        def update(self, *args, **kwargs):
            return None

        def record_executed_migration(self, action, current_time):
            _ = action
            _ = current_time

        def reset(self):
            return None

    policy = CloudContainerMARLPolicy(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            max_scale_up_per_tick=1,
            max_scale_down_per_tick=1,
            max_migrations_per_tick=1,
        ),
        central_agent=_CentralStub(),
        container_agent_bank=_ContainerStub(),
    )

    actions = policy.decide(_state(), _build_context())

    assert len(actions) == 2
    assert sum(1 for action in actions if action.action_type == ReconfigurationActionType.SCALE_UP) == 1
    assert sum(1 for action in actions if action.action_type == ReconfigurationActionType.MOVE) == 1


def test_cloud_container_marl_policy_limits_actions_by_agent_priority():
    from ch4.algorithms.cloud_container_marl import CloudContainerMARLPolicy
    from ch4.configs import Chapter4MARLPolicyConfig

    class _CentralStub:
        def decide(self, state, context):
            _ = state
            _ = context
            return (
                ReconfigurationAction(
                    action_type=ReconfigurationActionType.SCALE_UP,
                    service_id="svc-a",
                    target_node_id=0,
                ),
                ReconfigurationAction(
                    action_type=ReconfigurationActionType.SCALE_UP,
                    service_id="svc-b",
                    target_node_id=1,
                ),
            )

        def action_priority(self, action):
            return 0.1 if action.service_id == "svc-a" else 0.9

        def update(self, *args, **kwargs):
            return None

        def reset(self):
            return None

    class _ContainerStub:
        def decide(self, state, context, cloud_guidance=None):
            _ = state
            _ = context
            _ = cloud_guidance
            return ()

        def action_priority(self, action):
            _ = action
            return 0.0

        def update(self, *args, **kwargs):
            return None

        def record_executed_migration(self, action, current_time):
            _ = action
            _ = current_time

        def reset(self):
            return None

    state = replace(
        _state(),
        service_instances={"svc-a": 1, "svc-b": 1},
        service_loads={"svc-a": 12.0, "svc-b": 16.0},
        service_qos_violations={"svc-a": 0.2, "svc-b": 0.2},
        snapshot=replace(
            _state().snapshot,
            services={
                "svc-a": _state().snapshot.services["svc-a"],
                "svc-b": replace(_state().snapshot.services["svc-a"], service_id="svc-b"),
            },
        ),
    )

    policy = CloudContainerMARLPolicy(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            max_scale_up_per_tick=1,
            max_scale_down_per_tick=1,
            max_migrations_per_tick=1,
        ),
        central_agent=_CentralStub(),
        container_agent_bank=_ContainerStub(),
    )

    actions = policy.decide(state, _build_context())

    assert len(actions) == 1
    assert actions[0].service_id == "svc-b"


def test_cloud_container_marl_policy_uses_multi_timescale_decision_gates():
    from ch4.algorithms.cloud_container_marl import CloudContainerMARLPolicy
    from ch4.configs import Chapter4MARLPolicyConfig

    calls = {"central": 0, "container": 0}

    class _CentralStub:
        def decide(self, state, context):
            calls["central"] += 1
            _ = state
            _ = context
            return ()

        def update(self, *args, **kwargs):
            return None

        def reset(self):
            return None

    class _ContainerStub:
        def decide(self, state, context, cloud_guidance=None):
            calls["container"] += 1
            _ = state
            _ = context
            _ = cloud_guidance
            return ()

        def update(self, *args, **kwargs):
            return None

        def record_executed_migration(self, action, current_time):
            _ = action
            _ = current_time

        def reset(self):
            return None

    policy = CloudContainerMARLPolicy(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            container_decision_interval_ms=3000,
            central_decision_interval_ms=6000,
        ),
        central_agent=_CentralStub(),
        container_agent_bank=_ContainerStub(),
    )
    state = _state()
    context = _build_context()

    policy.decide(state, context)
    assert calls == {"central": 1, "container": 1}

    state_1s = replace(state, snapshot=replace(state.snapshot, timestamp_ms=1000.0))
    policy.decide(state_1s, context)
    assert calls == {"central": 1, "container": 1}

    state_3s = replace(state, snapshot=replace(state.snapshot, timestamp_ms=3000.0))
    policy.decide(state_3s, context)
    assert calls == {"central": 1, "container": 2}

    state_6s = replace(state, snapshot=replace(state.snapshot, timestamp_ms=6000.0))
    policy.decide(state_6s, context)
    assert calls == {"central": 2, "container": 3}


def test_cloud_container_marl_policy_splits_team_reward_with_role_specific_shaping():
    from ch4.algorithms.cloud_container_marl import CloudContainerMARLPolicy
    from ch4.configs import Chapter4MARLPolicyConfig

    captured = {}

    class _CentralStub:
        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            captured["central"] = reward

        def reset(self):
            return None

    class _ContainerStub:
        def decide(self, state, context, cloud_guidance=None):
            _ = state
            _ = context
            _ = cloud_guidance
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            captured["container"] = reward

        def record_executed_migration(self, action, current_time):
            _ = action
            _ = current_time

        def reset(self):
            return None

    policy = CloudContainerMARLPolicy(
        config=Chapter4MARLPolicyConfig(dataset_root=Path("data")),
        central_agent=_CentralStub(),
        container_agent_bank=_ContainerStub(),
    )

    actions = (
        ReconfigurationAction(
            action_type=ReconfigurationActionType.SCALE_UP,
            service_id="svc-a",
            target_node_id=1,
            num_instances=1,
        ),
        ReconfigurationAction(
            action_type=ReconfigurationActionType.MOVE,
            service_id="svc-a",
            instance_id=1,
            source_node_id=0,
            target_node_id=1,
        ),
    )
    next_state = replace(
        _state(),
        resource_time_cost_delta=2.0,
        pull_cost_delta=1.0,
        migration_cost_delta=0.5,
        dependency_locality_score=0.4,
    )

    policy.update(_state(), actions, reward=-1.0, next_state=next_state, done=False, context=_build_context())

    assert "central" in captured
    assert "container" in captured
    assert captured["central"] != captured["container"]


def test_cloud_container_marl_policy_split_rewards_respect_configurable_coefficients():
    from ch4.algorithms.cloud_container_marl import CloudContainerMARLPolicy
    from ch4.configs import Chapter4MARLPolicyConfig

    config = Chapter4MARLPolicyConfig(
        dataset_root=Path("data"),
        cloud_resource_penalty_weight=1.0,
        cloud_pull_penalty_weight=0.5,
        cloud_action_penalty_weight=0.25,
        container_locality_gain_weight=2.0,
        container_migration_penalty_weight=1.5,
        container_action_penalty_weight=0.1,
    )
    policy = CloudContainerMARLPolicy(config=config)
    team_reward = -1.0
    state = _state()
    next_state = replace(
        state,
        resource_time_cost_delta=2.0,
        pull_cost_delta=1.0,
        migration_cost_delta=0.5,
        dependency_locality_score=0.5,
    )
    scale_actions = (
        ReconfigurationAction(
            action_type=ReconfigurationActionType.SCALE_UP,
            service_id="svc-a",
            target_node_id=1,
            num_instances=1,
        ),
    )
    move_actions = (
        ReconfigurationAction(
            action_type=ReconfigurationActionType.MOVE,
            service_id="svc-a",
            instance_id=1,
            source_node_id=0,
            target_node_id=1,
        ),
    )

    cloud_reward, container_reward = policy._split_rewards(
        state=state,
        next_state=next_state,
        team_reward=team_reward,
        scale_actions=scale_actions,
        move_actions=move_actions,
    )

    assert cloud_reward == -1.5
    assert container_reward == -0.575


def test_cloud_container_marl_policy_exposes_training_diagnostics():
    from ch4.algorithms.cloud_container_marl import CloudContainerMARLPolicy
    from ch4.configs import Chapter4MARLPolicyConfig

    class _CentralStub:
        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def reset(self):
            return None

        def training_diagnostics(self, reset=False):
            _ = reset
            return {
                "update_count": 1,
                "actor_loss_last": 0.5,
                "critic_loss_last": 0.25,
            }

    class _ContainerStub:
        def decide(self, state, context, cloud_guidance=None):
            _ = state
            _ = context
            _ = cloud_guidance
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def record_executed_migration(self, action, current_time):
            _ = action
            _ = current_time

        def reset(self):
            return None

        def training_diagnostics(self, reset=False):
            _ = reset
            return {
                "update_count": 2,
                "actor_loss_last": 0.75,
                "critic_loss_last": 0.33,
            }

    policy = CloudContainerMARLPolicy(
        config=Chapter4MARLPolicyConfig(dataset_root=Path("data")),
        central_agent=_CentralStub(),
        container_agent_bank=_ContainerStub(),
    )

    actions = (
        ReconfigurationAction(
            action_type=ReconfigurationActionType.SCALE_UP,
            service_id="svc-a",
            target_node_id=1,
            num_instances=1,
        ),
        ReconfigurationAction(
            action_type=ReconfigurationActionType.MOVE,
            service_id="svc-a",
            instance_id=1,
            source_node_id=0,
            target_node_id=1,
        ),
    )
    next_state = replace(
        _state(),
        resource_time_cost_delta=2.0,
        pull_cost_delta=1.0,
        migration_cost_delta=0.5,
        dependency_locality_score=0.4,
    )

    policy.update(_state(), actions, reward=-1.0, next_state=next_state, done=False, context=_build_context())
    diagnostics = policy.training_diagnostics()

    assert diagnostics["central_actor_loss_last"] == 0.5
    assert diagnostics["container_actor_loss_last"] == 0.75
    assert diagnostics["team_reward_count"] == 1
    assert diagnostics["cloud_reward_last"] != diagnostics["container_reward_last"]


def test_runtime_controller_exposes_episode_reward_diagnostics():
    from ch4.algorithms.runtime import Chapter4RuntimeController
    from ch4.configs import Chapter4MARLPolicyConfig

    class _PolicyStub:
        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def reset(self):
            return None

    controller = Chapter4RuntimeController(
        config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), reward_window_steps=1),
        policy=_PolicyStub(),
    )
    state = _state()
    next_state = replace(
        state,
        timeout_excess=0.2,
        response_time_excess=0.1,
        resource_time_cost_delta=2.0,
        pull_cost_delta=1.0,
        migration_cost_delta=0.5,
    )
    controller._pending_steps.append(
        {
            "state": state,
            "actions": (),
            "feedback": None,
            "window_states": [],
        }
    )

    controller._advance_pending_steps(_build_context(), current_state=next_state, done=True)
    diagnostics = controller.training_diagnostics()

    assert diagnostics["team_reward_count"] == 1
    assert diagnostics["timeout_excess_mean"] == 0.2
    assert diagnostics["response_excess_mean"] == 0.1
    assert diagnostics["resource_delta_sum"] == 2.0
    assert diagnostics["pull_delta_sum"] == 1.0
    assert diagnostics["migration_delta_sum"] == 0.5


def test_runtime_controller_team_reward_uses_cost_virtual_queue():
    from ch4.algorithms.runtime import Chapter4RuntimeController
    from ch4.configs import Chapter4MARLPolicyConfig

    controller = Chapter4RuntimeController(
        config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), reward_window_steps=1),
        policy=SimpleNamespace(),
    )
    state = replace(_state(), cost_virtual_queue=1.5)
    next_state = replace(
        state,
        resource_time_cost_delta=2.0,
        pull_cost_delta=1.0,
        migration_cost_delta=0.5,
    )

    reward_components = controller._transition_reward_components(
        state=state,
        next_state=next_state,
        window_states=[next_state],
    )

    assert reward_components["cost_queue_term"] > 0.0
    assert reward_components["team_reward"] < -(reward_components["cost_term"] + reward_components["timeout_term"] + reward_components["response_term"])


def test_runtime_controller_response_queue_decays_after_recovery():
    from ch4.algorithms.runtime import Chapter4RuntimeController
    from ch4.configs import Chapter4MARLPolicyConfig

    class _Telemetry:
        def __init__(self, snapshot):
            self._snapshot = snapshot

        def build_snapshot(self, context):
            _ = context
            return self._snapshot

    class _Accounting:
        image_pull_cost = 0.0
        migration_cost_total = 0.0
        resource_time_cost = 0.0

        def sync_resource_time(self, now_ms):
            _ = now_ms

    class _Reconfig:
        def execute_batch(self, actions):
            _ = actions
            return SimpleNamespace(successful_actions=())

    class _Policy:
        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, *args, **kwargs):
            _ = args
            _ = kwargs

    snapshot = replace(_state().snapshot, recent_avg_response_time_ms=100.0, recent_timeout_rate=0.0)
    context = SimpleNamespace(
        simpy_env=SimpleNamespace(now=0.0),
        telemetry=_Telemetry(snapshot),
        deployment_accounting=_Accounting(),
        reconfiguration=_Reconfig(),
        runtime=SimpleNamespace(scene=SimpleNamespace(services=(SimpleNamespace(service_id="svc-a"),)), users=(), edge_nodes=()),
        runtime_diagnostics={},
        last_reconfiguration_feedback=None,
    )
    controller = Chapter4RuntimeController(
        config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), response_time_target_ms=250.0),
        policy=_Policy(),
    )
    controller._response_time_virtual_queue = 2.0

    controller.on_tick(context)

    assert controller._response_time_virtual_queue < 2.0


def test_cloud_container_marl_policy_can_freeze_role_updates():
    from ch4.algorithms.cloud_container_marl import CloudContainerMARLPolicy
    from ch4.configs import Chapter4MARLPolicyConfig

    calls = {"central": 0, "container": 0}

    class _CentralStub:
        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, *args, **kwargs):
            _ = args
            _ = kwargs
            calls["central"] += 1

        def reset(self):
            return None

    class _ContainerStub:
        def decide(self, state, context, cloud_guidance=None):
            _ = state
            _ = context
            _ = cloud_guidance
            return ()

        def update(self, *args, **kwargs):
            _ = args
            _ = kwargs
            calls["container"] += 1

        def record_executed_migration(self, action, current_time):
            _ = action
            _ = current_time

        def reset(self):
            return None

    policy = CloudContainerMARLPolicy(
        config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), train_central_agent=False, train_container_agent=True),
        central_agent=_CentralStub(),
        container_agent_bank=_ContainerStub(),
    )

    policy.update(_state(), (), reward=-1.0, next_state=_state(), done=False, context=_build_context())

    assert calls["central"] == 0
    assert calls["container"] == 1


def test_central_capacity_agent_exposes_update_diagnostics():
    from ch4.algorithms.central_agent import CentralCapacityAgent
    from ch4.algorithms.actor_critic import TORCH_AVAILABLE
    from ch4.configs import Chapter4MARLPolicyConfig

    if not TORCH_AVAILABLE:
        pytest.skip("torch not available")

    agent = CentralCapacityAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            rollout_horizon_steps=1,
            update_epochs=1,
            num_minibatches=1,
        )
    )
    state = _state()
    context = _build_context()
    agent.decide(state, context)
    agent.update(state, (), reward=1.0, next_state=state, done=True, context=context)

    diagnostics = agent.training_diagnostics()

    assert diagnostics["update_count"] == 1
    assert diagnostics["actor_loss_last"] is not None
    assert diagnostics["critic_loss_last"] is not None
    assert diagnostics["samples_used_last"] >= 1


def test_central_capacity_agent_finalize_episode_flushes_partial_rollout():
    from ch4.algorithms.central_agent import CentralCapacityAgent
    from ch4.algorithms.actor_critic import TORCH_AVAILABLE
    from ch4.configs import Chapter4MARLPolicyConfig

    if not TORCH_AVAILABLE:
        pytest.skip("torch not available")

    agent = CentralCapacityAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            rollout_horizon_steps=32,
            update_epochs=1,
            num_minibatches=1,
        )
    )
    state = _state()
    context = _build_context()
    agent.decide(state, context)
    agent.update(state, (), reward=1.0, next_state=state, done=False, context=context)

    assert agent.training_diagnostics()["update_count"] == 0

    agent.finalize_episode(state, context=context)

    assert agent.training_diagnostics()["update_count"] == 1


def test_container_migration_agent_exposes_update_diagnostics():
    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.algorithms.actor_critic import TORCH_AVAILABLE
    from ch4.configs import Chapter4MARLPolicyConfig

    if not TORCH_AVAILABLE:
        pytest.skip("torch not available")

    agent = ContainerMigrationAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            rollout_horizon_steps=1,
            update_epochs=1,
            num_minibatches=1,
        )
    )
    state = _state()
    context = _build_context()
    agent.decide(state, context, service_id="svc-a")
    agent.update(state, (), reward=1.0, next_state=state, done=True, context=context)

    diagnostics = agent.training_diagnostics()

    assert diagnostics["update_count"] == 1
    assert diagnostics["actor_loss_last"] is not None
    assert diagnostics["critic_loss_last"] is not None
    assert diagnostics["samples_used_last"] >= 1


def test_container_migration_agent_finalize_episode_flushes_partial_rollout():
    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.algorithms.actor_critic import TORCH_AVAILABLE
    from ch4.configs import Chapter4MARLPolicyConfig

    if not TORCH_AVAILABLE:
        pytest.skip("torch not available")

    agent = ContainerMigrationAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            rollout_horizon_steps=32,
            update_epochs=1,
            num_minibatches=1,
        )
    )
    state = _state()
    context = _build_context()
    agent.decide(state, context, service_id="svc-a")
    agent.update(state, (), reward=1.0, next_state=state, done=False, context=context)

    assert agent.training_diagnostics()["update_count"] == 0

    agent.finalize_episode(state, context=context)

    assert agent.training_diagnostics()["update_count"] == 1


def test_runtime_controller_skips_policy_updates_when_training_disabled():
    from ch4.algorithms.runtime import Chapter4RuntimeController
    from ch4.configs import Chapter4MARLPolicyConfig

    calls = {"update": 0}

    class _PolicyStub:
        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context
            calls["update"] += 1

        def reset(self):
            return None

    controller = Chapter4RuntimeController(
        config=Chapter4MARLPolicyConfig(dataset_root=Path("data"), reward_window_steps=1),
        policy=_PolicyStub(),
        training_enabled=False,
    )
    state = _state()
    controller._pending_steps.append(
        {
            "state": state,
            "actions": (),
            "feedback": None,
            "window_states": [],
        }
    )

    controller._advance_pending_steps(_build_context(), current_state=state, done=True)

    assert calls["update"] == 0
    assert controller.training_diagnostics() == {}


def test_build_policy_gma_returns_policy_and_decide_returns_tuple():
    from ch4.algorithms.policies import build_policy
    from ch4.configs import Chapter4MARLPolicyConfig

    config = Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=True)
    policy = build_policy("gma", config=config)
    assert policy.name == "gma"
    context = _build_context()
    state = _state()
    actions = policy.decide(state, context)
    assert isinstance(actions, tuple)
    assert all(
        a.action_type in (ReconfigurationActionType.SCALE_UP, ReconfigurationActionType.SCALE_DOWN)
        for a in actions
    )


def test_build_policy_supports_rl_ablations():
    from ch4.algorithms.policies import build_policy
    from ch4.configs import Chapter4MARLPolicyConfig

    config = Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=True)

    scaling_only = build_policy("cloud_scaling_rl", config=config)
    migration_only = build_policy("container_migration_rl", config=config)

    assert scaling_only.name == "cloud_scaling_rl"
    assert migration_only.name == "container_migration_rl"


def test_evaluator_uses_learned_policy_when_checkpoint_is_provided(tmp_path):
    from ch4.configs import Chapter4EvaluationConfig
    from ch4.eval.evaluator import Chapter4Evaluator

    evaluator = Chapter4Evaluator(
        config=Chapter4EvaluationConfig(
            dataset_root=Path("data"),
            episodes=1,
            algorithms=("cloud_container_marl_scaling",),
            checkpoint_path=tmp_path / "checkpoint.pt",
        )
    )

    policy = evaluator._build_policies()["cloud_container_marl_scaling"]

    assert policy.config.force_rule_based is False


def test_evaluator_switches_learned_policy_to_eval_mode_when_checkpoint_is_provided(monkeypatch, tmp_path):
    from ch4.configs import Chapter4EvaluationConfig
    from ch4.eval.evaluator import Chapter4Evaluator

    created = {}

    class _StubPolicy:
        def __init__(self, *, config):
            self.config = config
            self.loaded = []
            self.eval_flags = []
            created["policy"] = self

        def load_model(self, manifest_path):
            self.loaded.append(manifest_path)

        def set_eval_mode(self, enabled=True):
            self.eval_flags.append(enabled)

    monkeypatch.setattr("ch4.algorithms.policies.CloudContainerMARLPolicy", _StubPolicy)

    evaluator = Chapter4Evaluator(
        config=Chapter4EvaluationConfig(
            dataset_root=Path("data"),
            episodes=1,
            algorithms=("cloud_container_marl_scaling",),
            checkpoint_path=tmp_path / "checkpoint.pt",
        )
    )

    evaluator._build_policies()

    assert created["policy"].loaded == [tmp_path / "checkpoint.pt"]
    assert created["policy"].eval_flags == [True]


def test_central_capacity_agent_records_executed_action_vector(monkeypatch):
    from ch4.algorithms.central_agent import CentralCapacityAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    state = _state()
    agent = CentralCapacityAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            rollout_horizon_steps=8,
        )
    )
    context = _build_context()
    agent.decide(state, context)

    agent.update(state, [], reward=1.0, next_state=state, done=False, context=context)

    assert agent.rollout_buffer.transitions[-1].action.tolist() == [agent.ACTION_NOOP]


def test_container_migration_agent_records_noop_when_move_was_not_executed():
    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    state = _state()
    agent = ContainerMigrationAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            rollout_horizon_steps=8,
        )
    )
    context = _build_context()
    agent.decide(state, context, service_id="svc-a")

    agent.update(
        state,
        (),
        reward=0.0,
        next_state=state,
        done=False,
        context=context,
    )

    assert agent.rollout_buffer.transitions[-1].action.tolist() == [agent.no_op_index]


def test_container_migration_agent_reset_clears_migration_cooldown_state():
    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    agent = ContainerMigrationAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
        )
    )
    agent.last_migration_time[1] = 1234.0

    agent.reset()

    assert agent.last_migration_time == {}


def _state():
    return Chapter4RuntimeState(
        snapshot=RuntimeObservationSnapshot(
            timestamp_ms=0.0,
            instances={
                1: InstanceObservation(
                    instance_id=1,
                    service_id="svc-a",
                    node_id=0,
                    active_requests=1,
                    queue_length=12,
                    processed_requests=0,
                ),
            },
            services={
                "svc-a": ServiceObservation(
                    service_id="svc-a",
                    instance_ids=(1,),
                    instance_count=1,
                    active_requests=1,
                    queue_length=12,
                    processed_requests=0,
                    recent_requests=5,
                    recent_timeouts=1,
                    recent_timeout_rate=0.2,
                ),
            },
            nodes={
                0: NodeObservation(
                    node_id=0,
                    instance_ids=(1,),
                    instance_count=1,
                    active_requests=1,
                    queue_length=12,
                    user_count=10,
                    cached_layer_count=0,
                    headroom=0.25,
                    local_user_density=0.5,
                ),
                1: NodeObservation(
                    node_id=1,
                    instance_ids=tuple(),
                    instance_count=0,
                    active_requests=0,
                    queue_length=0,
                    user_count=20,
                    cached_layer_count=1,
                    headroom=1.0,
                    local_user_density=1.0,
                ),
            },
            recent_cross_node_ratio=0.4,
            recent_timeout_rate=0.2,
            total_active_requests=1,
            total_queue_length=12,
            recent_request_count=5,
            recent_avg_response_time_ms=25.0,
            backlog_pressure=0.8,
        ),
        temporal_pressure=0.8,
        spatial_imbalance=0.4,
        deployment_quality=0.3,
        scene_phase="burst_on_hotspot_0",
        service_instances={"svc-a": 1},
        service_loads={"svc-a": 12.0},
        service_qos_violations={"svc-a": 0.2},
        node_resources={
            0: {"cpu_util": 0.8, "mem_util": 0.8, "max_containers": 4.0},
            1: {"cpu_util": 0.1, "mem_util": 0.1, "max_containers": 4.0},
        },
        node_container_counts={0: 1, 1: 0},
        total_cost=1.0,
        global_qos_satisfaction=0.8,
        effective_response_time_ms=25.0,
        pending_rate=0.8,
        cross_node_call_ratio=0.4,
        dependency_locality_score=0.2,
        hotspot_displacement_score=0.4,
        avg_missing_layer_mb=2.0,
        avg_pull_time_ms=4.0,
        candidate_pull_time_ms=4.0,
        scaling_candidate_count=1,
        migration_candidate_count=1,
        filtered_migration_candidate_count=1,
        qos_virtual_queue=0.0,
        qos_excess=0.12,
        resource_time_cost_delta=0.0,
        pull_cost_delta=0.0,
        migration_cost_delta=0.0,
        total_operating_cost=0.0,
        timeout_virtual_queue=0.0,
        response_time_virtual_queue=0.0,
        timeout_excess=0.12,
        response_time_excess=0.0,
        total_resource_time_cost=0.0,
        total_pull_cost=0.0,
        total_migration_cost=0.0,
        cloud_actor_obs=(1.0, 0.5, 0.2, 1.0, 1.0, 0.8, 0.2, 0.1, 0.3, 0.0, 0.12, 0.0, 0.4),
        migration_actor_obs_batch={
            1: (
                12.0, 1.0, 0.8, 0.8, 0.0, 0.0, 0.12, 0.0, 0.4,
                0.0, 1.0, 0.25, 0.5, 1.0,
                1.0, 0.0, 1.0, 1.0, 1.0,
            )
        },
        global_critic_state=(1.0, 12.0, 0.2, 1.0, 0.8, 0.8, 0.0, 0.0, 25.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.12, 0.0),
    )


def _build_context():
    scene = BuiltScene(
        spec=SimpleNamespace(
            dataset_root=Path("."),
            num_edge_servers=2,
            num_users=1,
            num_services=1,
            seed=1,
            workload_profile="standard",
            arrival_pattern="deterministic",
            mobility_enabled=False,
            dynamic_user_activity_enabled=False,
            episode_time_ms=50,
        ),
        edge_nodes=(
            EdgeNodeDefinition(node_id=0, coordinate=Coordinate(x=0, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
            EdgeNodeDefinition(node_id=1, coordinate=Coordinate(x=100, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
        ),
        users=tuple(),
        services=(
            ServiceDefinition(
                service_id="svc-a",
                original_id="svc-a",
                total_calls=1,
                image_layers=tuple(),
            ),
        ),
        job_types=(
            JobTypeDefinition(
                job_type_id="Job1",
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
    return SimpleNamespace(
        runtime=SimpleNamespace(
            scene=scene,
            edge_nodes=[
                RuntimeEdgeNode(definition=scene.edge_nodes[0], cache_capacity_bytes=4096),
                RuntimeEdgeNode(definition=scene.edge_nodes[1], cache_capacity_bytes=4096),
            ],
        ),
        deployment_accounting=SimpleNamespace(instance_placements={"svc-a": {0: 1, 1: 0}}),
        simpy_env=SimpleNamespace(now=0.0),
    )
