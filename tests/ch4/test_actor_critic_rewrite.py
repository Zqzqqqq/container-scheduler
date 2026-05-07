from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from foundation.contracts.runtime import (
    InstanceObservation,
    NodeObservation,
    RuntimeObservationSnapshot,
    ServiceObservation,
)


def test_compute_gae_matches_hand_calculation():
    from ch4.algorithms.actor_critic import compute_gae

    rewards = np.asarray([1.0, 2.0], dtype=np.float32)
    values = np.asarray([0.5, 0.25], dtype=np.float32)
    dones = np.asarray([0.0, 1.0], dtype=np.float32)

    returns, advantages = compute_gae(
        rewards=rewards,
        values=values,
        dones=dones,
        last_value=0.0,
        gamma=0.9,
        gae_lambda=0.95,
    )

    np.testing.assert_allclose(advantages, np.asarray([2.22125, 1.75], dtype=np.float32), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(returns, np.asarray([2.72125, 2.0], dtype=np.float32), rtol=1e-5, atol=1e-5)


def test_rollout_buffer_keeps_actor_and_critic_views_separate():
    from ch4.algorithms.actor_critic import RolloutBuffer, RolloutTransition

    buffer = RolloutBuffer()
    buffer.append(
        RolloutTransition(
            actor_obs=np.asarray([1.0, 2.0], dtype=np.float32),
            critic_obs=np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
            action=np.asarray([1], dtype=np.int64),
            log_prob=np.asarray([0.0], dtype=np.float32),
            value=np.asarray([0.5], dtype=np.float32),
            reward=1.0,
            done=False,
            action_mask=np.asarray([1.0, 1.0], dtype=np.float32),
        )
    )

    batch = buffer.as_batch()

    assert batch["actor_obs"].shape == (1, 2)
    assert batch["critic_obs"].shape == (1, 3)
    assert batch["action_mask"].shape == (1, 2)


def test_cloud_actor_mask_blocks_invalid_scale_directions():
    from ch4.algorithms.central_agent import CentralCapacityAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    state = _state()
    agent = CentralCapacityAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            min_instances_per_service=1,
            max_instances_per_service=1,
        )
    )
    agent.service_ids = ["svc-a"]

    mask = agent._build_per_service_mask(state, "svc-a", _build_context())

    assert mask.shape == (3,)
    np.testing.assert_array_equal(mask, np.asarray([0.0, 1.0, 0.0], dtype=np.float32))


def test_container_actor_mask_blocks_current_and_unavailable_nodes():
    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    state = _state()
    agent = ContainerMigrationAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            container_top_k_nodes=2,
        )
    )
    agent.top_k = 2
    agent.no_op_index = 2

    mask = agent._build_topk_action_mask((1,))

    assert mask.shape == (3,)
    np.testing.assert_array_equal(mask, np.asarray([1.0, 0.0, 1.0], dtype=np.float32))


def test_cloud_actor_critic_update_changes_train_step():
    from ch4.algorithms.central_agent import CentralCapacityAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    state = _state()
    agent = CentralCapacityAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            rollout_horizon_steps=1,
            update_epochs=1,
            num_minibatches=1,
        )
    )
    context = _build_context()

    actions = agent.decide(state, context)
    before = agent.update_step
    agent.update(
        state,
        actions=actions,
        reward=1.0,
        next_state=state,
        done=True,
        context=context,
    )

    assert agent.update_step == before + 1


def test_central_capacity_agent_uses_grouped_gae_for_parallel_service_decisions(monkeypatch):
    pytest = __import__("pytest")
    pytest.importorskip("torch")

    import ch4.algorithms.central_agent as central_module
    from ch4.algorithms.central_agent import CentralCapacityAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    captured = {}

    def _fail_plain_gae(**_kwargs):
        raise AssertionError("central agent should not use plain compute_gae for same-tick service decisions")

    def _fake_grouped_gae(**kwargs):
        captured["tick_ids"] = kwargs["tick_ids"].copy()
        rewards = kwargs["rewards"]
        return rewards.astype(np.float32), np.ones_like(rewards, dtype=np.float32)

    monkeypatch.setattr(central_module, "compute_gae", _fail_plain_gae, raising=False)
    monkeypatch.setattr(central_module, "compute_gae_grouped", _fake_grouped_gae, raising=False)

    base_state = _state()
    state = replace(
        base_state,
        service_instances={"svc-a": 1, "svc-b": 1},
        service_loads={"svc-a": 12.0, "svc-b": 16.0},
        service_qos_violations={"svc-a": 0.2, "svc-b": 0.1},
        snapshot=replace(
            base_state.snapshot,
            services={
                "svc-a": base_state.snapshot.services["svc-a"],
                "svc-b": replace(base_state.snapshot.services["svc-a"], service_id="svc-b", recent_timeout_rate=0.1),
            },
        ),
    )
    context = _build_context()
    agent = CentralCapacityAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            central_rollout_horizon_steps=1,
            update_epochs=1,
            num_minibatches=1,
        )
    )

    actions = agent.decide(state, context)
    agent.update(state, actions=actions, reward=1.0, next_state=state, done=True, context=context)

    assert "tick_ids" in captured
    assert captured["tick_ids"].shape[0] == 2
    assert len(set(captured["tick_ids"].tolist())) == 1


def test_running_reward_normalizer_preserves_reward_direction_after_warmup():
    from ch4.algorithms.actor_critic import RunningRewardNormalizer

    normalizer = RunningRewardNormalizer(clip=5.0)
    for _ in range(64):
        normalizer.update(-6.0)

    better = normalizer.normalize(-4.0)
    worse = normalizer.normalize(-8.0)

    assert better > worse
    assert better < 0.0
    assert worse < 0.0


def test_compute_per_instance_reward_prefers_better_locality_with_same_service_qos():
    from ch4.algorithms.runtime import compute_per_instance_reward
    from ch4.configs import Chapter4MARLPolicyConfig

    state = _state()
    next_state = replace(
        state,
        snapshot=replace(
            state.snapshot,
            instances={
                1: replace(state.snapshot.instances[1], node_id=1),
            },
            nodes={
                0: replace(state.snapshot.nodes[0], local_user_density=0.2, headroom=0.2),
                1: replace(state.snapshot.nodes[1], local_user_density=1.0, headroom=1.0),
            },
        ),
        migration_cost_delta=0.0,
    )
    config = Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=False)

    reward = compute_per_instance_reward(
        instance_id=1,
        state=state,
        next_state=next_state,
        config=config,
        action_executed=True,
    )

    assert reward > -5.0


def test_container_update_relabels_unexecuted_move_to_noop_instead_of_dropping():
    pytest = __import__("pytest")
    pytest.importorskip("torch")

    from ch4.algorithms.container_agent import ContainerMigrationAgent
    from ch4.configs import Chapter4MARLPolicyConfig

    state = _state()
    next_state = replace(state, migration_cost_delta=0.0)
    agent = ContainerMigrationAgent(
        config=Chapter4MARLPolicyConfig(
            dataset_root=Path("data"),
            force_rule_based=False,
            rollout_horizon_steps=99,
        )
    )
    agent._ensure_networks(actor_dim=3, critic_dim=3)
    agent._pending_rollouts = {
        1: {
            "actor_obs": np.asarray([0.1, 0.2, 0.3], dtype=np.float32),
            "critic_obs": np.asarray([0.4, 0.5, 0.6], dtype=np.float32),
            "action": np.asarray([0], dtype=np.int64),
            "log_prob": np.asarray([-0.7], dtype=np.float32),
            "value": np.asarray([0.0], dtype=np.float32),
            "action_mask": np.asarray([1.0] * (agent.top_k + 1), dtype=np.float32),
            "candidates": tuple(range(agent.top_k)),
        }
    }

    agent.update(state, actions=(), reward=-1.0, next_state=next_state, done=False, context=_build_context())

    assert len(agent.rollout_buffer.transitions) == 1
    assert int(agent.rollout_buffer.transitions[0].action[0]) == agent.no_op_index


def _state():
    from ch4.algorithms.runtime import Chapter4RuntimeState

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
            0: {"cpu_util": 0.8, "mem_util": 0.8, "max_containers": 1.0},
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
    )


def _build_context():
    from foundation.entities import CloudNodeDefinition, Coordinate, EdgeNodeDefinition, JobTaskDefinition, JobTypeDefinition, RuntimeEdgeNode, ServiceDefinition
    from foundation.network import NetworkTopology
    from foundation.scenes import BuiltScene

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
            EdgeNodeDefinition(node_id=0, coordinate=Coordinate(x=0, y=0), coverage=100, max_containers=1, frequency_hz=1_000_000_000),
            EdgeNodeDefinition(node_id=1, coordinate=Coordinate(x=100, y=0), coverage=100, max_containers=4, frequency_hz=1_000_000_000),
        ),
        users=tuple(),
        services=(ServiceDefinition(service_id="svc-a", original_id="svc-a", total_calls=1, image_layers=tuple()),),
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
        simpy_env=SimpleNamespace(now=0.0),
    )
