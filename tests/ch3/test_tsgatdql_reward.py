from ch3.algorithms.tsgatdql_reward import (
    RewardWeights,
    compute_episode_reward,
    compute_node_affinity_bonus,
    compute_phase1_reward,
    compute_phase2_reward,
)


def test_episode_reward_hard_penalizes_success_rate_below_threshold():
    weights = RewardWeights()

    healthy = compute_episode_reward(
        avg_response_time_ms=80.0,
        success_rate=0.99,
        image_pull_cost=200.0,
        resource_cost=80.0,
        load_std=0.4,
        weights=weights,
        success_threshold=0.98,
    )
    risky = compute_episode_reward(
        avg_response_time_ms=80.0,
        success_rate=0.95,
        image_pull_cost=200.0,
        resource_cost=80.0,
        load_std=0.4,
        weights=weights,
        success_threshold=0.98,
    )

    assert healthy["success_sla_feasible"] == 1.0
    assert risky["success_sla_feasible"] == 0.0
    assert risky["reward"] < healthy["reward"]


def test_episode_reward_treats_high_latency_as_sla_violation_even_when_success_rate_passes():
    weights = RewardWeights()

    result = compute_episode_reward(
        avg_response_time_ms=240.0,
        success_rate=0.99,
        image_pull_cost=200.0,
        resource_cost=80.0,
        load_std=0.4,
        weights=weights,
        success_threshold=0.98,
    )

    assert result["success_sla_feasible"] == 0.0
    assert result["success_gap"] == 0.0
    assert result["latency_gap"] > 0.0
    assert result["qos_penalty"] > 0.0


def test_episode_reward_marks_high_latency_infeasible_against_scene_adaptive_reference():
    weights = RewardWeights()

    result = compute_episode_reward(
        avg_response_time_ms=240.0,
        success_rate=0.99,
        image_pull_cost=200.0,
        resource_cost=80.0,
        load_std=0.4,
        weights=weights,
        success_threshold=0.98,
        response_time_threshold_ms=200.0,
    )

    assert result["success_sla_feasible"] == 0.0
    assert result["latency_gap"] == 40.0
    assert result["latency_violation_rate"] == 0.2
    assert result["qos_penalty"] > 0.0


def test_episode_reward_gets_worse_when_same_latency_exceeds_tighter_reference():
    weights = RewardWeights()

    loose = compute_episode_reward(
        avg_response_time_ms=240.0,
        success_rate=0.99,
        image_pull_cost=200.0,
        resource_cost=80.0,
        load_std=0.4,
        weights=weights,
        success_threshold=0.98,
        response_time_threshold_ms=260.0,
    )
    tight = compute_episode_reward(
        avg_response_time_ms=240.0,
        success_rate=0.99,
        image_pull_cost=200.0,
        resource_cost=80.0,
        load_std=0.4,
        weights=weights,
        success_threshold=0.98,
        response_time_threshold_ms=180.0,
    )

    assert loose["success_sla_feasible"] == 1.0
    assert tight["success_sla_feasible"] == 0.0
    assert tight["reward"] < loose["reward"]


def test_episode_reward_worsens_when_latency_and_costs_increase():
    weights = RewardWeights()

    better = compute_episode_reward(
        avg_response_time_ms=80.0,
        success_rate=1.0,
        image_pull_cost=150.0,
        resource_cost=50.0,
        load_std=0.2,
        weights=weights,
        success_threshold=0.98,
    )
    worse = compute_episode_reward(
        avg_response_time_ms=160.0,
        success_rate=1.0,
        image_pull_cost=600.0,
        resource_cost=140.0,
        load_std=0.8,
        weights=weights,
        success_threshold=0.98,
    )

    assert worse["reward"] < better["reward"]
    assert worse["latency_term"] > better["latency_term"]
    assert worse["image_term"] > better["image_term"]
    assert worse["resource_term"] > better["resource_term"]


def test_episode_reward_uses_secondary_objective_score_for_latency_image_and_resource_tradeoff():
    weights = RewardWeights()

    lower_latency = compute_episode_reward(
        avg_response_time_ms=70.0,
        success_rate=1.0,
        image_pull_cost=200.0,
        resource_cost=60.0,
        load_std=0.2,
        weights=weights,
        success_threshold=0.98,
    )
    higher_latency = compute_episode_reward(
        avg_response_time_ms=170.0,
        success_rate=1.0,
        image_pull_cost=200.0,
        resource_cost=60.0,
        load_std=0.2,
        weights=weights,
        success_threshold=0.98,
    )

    assert higher_latency["secondary_objective_score"] > lower_latency["secondary_objective_score"]
    assert higher_latency["reward"] < lower_latency["reward"]


def test_phase1_reward_prefers_reduce_when_qos_is_feasible_and_extra_instance_only_adds_cost():
    weights = RewardWeights()

    reduce_reward = compute_phase1_reward(
        global_reward=-0.2,
        action=0,
        qos_feasible=True,
        queue_pressure=0.1,
        utilization_before=0.45,
        utilization_after=0.32,
        image_cost_delta=0.7,
        resource_cost_delta=0.5,
        latency_proxy=0.3,
        cache_reuse_ratio=0.0,
        weights=weights,
    )
    add_reward = compute_phase1_reward(
        global_reward=-0.2,
        action=2,
        qos_feasible=True,
        queue_pressure=0.1,
        utilization_before=0.45,
        utilization_after=0.32,
        image_cost_delta=0.7,
        resource_cost_delta=0.5,
        latency_proxy=0.3,
        cache_reuse_ratio=0.0,
        weights=weights,
    )

    assert reduce_reward > add_reward


def test_phase1_reward_prefers_add_when_qos_pressure_is_high_and_extra_instance_reduces_risk():
    weights = RewardWeights()

    add_reward = compute_phase1_reward(
        global_reward=-4.0,
        action=2,
        qos_feasible=False,
        queue_pressure=0.95,
        utilization_before=1.45,
        utilization_after=0.72,
        image_cost_delta=0.15,
        resource_cost_delta=0.12,
        latency_proxy=0.2,
        cache_reuse_ratio=0.8,
        weights=weights,
    )
    reduce_reward = compute_phase1_reward(
        global_reward=-4.0,
        action=0,
        qos_feasible=False,
        queue_pressure=0.95,
        utilization_before=1.45,
        utilization_after=0.72,
        image_cost_delta=0.15,
        resource_cost_delta=0.12,
        latency_proxy=0.2,
        cache_reuse_ratio=0.8,
        weights=weights,
    )

    assert add_reward > reduce_reward


def test_phase2_reward_still_prefers_better_placement_context():
    weights = RewardWeights()

    preferred = compute_phase2_reward(
        global_reward=-0.8,
        normalized_hops=0.1,
        projected_load_ratio=0.2,
        cache_hit_ratio=1.0,
        weights=weights,
    )
    worse = compute_phase2_reward(
        global_reward=-0.8,
        normalized_hops=0.8,
        projected_load_ratio=0.9,
        cache_hit_ratio=0.0,
        weights=weights,
    )

    assert preferred > worse


def test_node_affinity_bonus_prefers_closer_less_loaded_and_cache_ready_nodes():
    preferred = compute_node_affinity_bonus(normalized_hops=0.1, projected_load_ratio=0.2, cache_hit_ratio=1.0)
    worse = compute_node_affinity_bonus(normalized_hops=0.8, projected_load_ratio=0.9, cache_hit_ratio=0.0)

    assert preferred > worse
