from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RewardWeights:
    latency_cost_weight: float = 0.5
    image_cost_weight: float = 0.3
    resource_cost_weight: float = 0.2
    balance_weight: float = 0.08
    qos_violation_weight: float = 2.0
    latency_violation_weight: float = 1.0
    phase1_global_weight: float = 0.35
    phase1_local_weight: float = 0.65
    phase2_global_weight: float = 0.70
    phase2_local_weight: float = 0.30
    reward_clip_min: float = -5.0
    reward_clip_max: float = 0.5
    phase1_clip_min: float = -8.0
    phase1_clip_max: float = 2.0
    phase2_clip_min: float = -8.0
    phase2_clip_max: float = 0.5


def compute_episode_reward(
    *,
    avg_response_time_ms: float,
    success_rate: float,
    image_pull_cost: float,
    resource_cost: float,
    load_std: float,
    weights: RewardWeights,
    success_threshold: float,
    response_time_threshold_ms: float = 100.0,
) -> dict[str, float]:
    latency_reference_ms = max(float(response_time_threshold_ms), 1e-8)
    latency_term = max(float(avg_response_time_ms), 0.0) / latency_reference_ms
    image_term = max(image_pull_cost, 0.0) / 1000.0
    resource_term = max(resource_cost, 0.0) / 500.0
    balance_term = max(load_std, 0.0) / 2.0
    success_gap = max(0.0, float(success_threshold) - float(success_rate))
    latency_gap = max(0.0, float(avg_response_time_ms) - latency_reference_ms)
    latency_violation_rate = latency_gap / latency_reference_ms
    success_sla_feasible = 1.0 if success_gap == 0.0 and latency_gap == 0.0 else 0.0
    qos_penalty = 0.0
    if success_gap > 0.0:
        qos_penalty += weights.qos_violation_weight * success_gap / max(1.0 - success_threshold, 1e-8)
    if latency_gap > 0.0:
        qos_penalty += weights.latency_violation_weight * latency_violation_rate

    secondary_objective_score = (
        weights.latency_cost_weight * latency_term
        + weights.image_cost_weight * image_term
        + weights.resource_cost_weight * resource_term
    )
    raw_reward = -(secondary_objective_score + weights.balance_weight * balance_term + qos_penalty)
    reward = max(weights.reward_clip_min, min(weights.reward_clip_max, raw_reward))
    return {
        "latency_term": latency_term,
        "image_term": image_term,
        "resource_term": resource_term,
        "balance_term": balance_term,
        "success_gap": success_gap,
        "latency_gap": latency_gap,
        "latency_violation_rate": latency_violation_rate,
        "latency_reference_ms": latency_reference_ms,
        "latency_ratio": latency_term,
        "success_sla_feasible": success_sla_feasible,
        "qos_penalty": qos_penalty,
        "secondary_objective_score": secondary_objective_score,
        "raw_reward": raw_reward,
        "reward": reward,
    }


def compute_node_affinity_bonus(*, normalized_hops: float, projected_load_ratio: float, cache_hit_ratio: float) -> float:
    return -(0.35 * normalized_hops + 0.25 * projected_load_ratio - 0.40 * cache_hit_ratio)


def compute_phase1_reward(
    *,
    global_reward: float,
    action: int,
    qos_feasible: bool,
    queue_pressure: float,
    utilization_before: float,
    utilization_after: float,
    image_cost_delta: float,
    resource_cost_delta: float,
    latency_proxy: float,
    cache_reuse_ratio: float,
    weights: RewardWeights,
) -> float:
    cost_saving = (
        weights.image_cost_weight * max(image_cost_delta, 0.0)
        + weights.resource_cost_weight * max(resource_cost_delta, 0.0)
    )
    qos_pressure = max(utilization_before - 0.85, 0.0) + 0.5 * queue_pressure + 0.1 * latency_proxy
    qos_gain = max(utilization_before - utilization_after, 0.0) + 0.3 * queue_pressure + 0.35 * cache_reuse_ratio - 0.1 * latency_proxy

    a = int(action)
    if a == 0:
        local_reward = cost_saving - qos_pressure
        if not qos_feasible:
            local_reward -= 2.0 * qos_pressure
    elif a == 2:
        local_reward = qos_gain - cost_saving
        if qos_feasible:
            local_reward -= cost_saving
    else:
        local_reward = 0.0
        if not qos_feasible:
            local_reward -= 0.5 * qos_pressure

    mixed = weights.phase1_global_weight * float(global_reward) + weights.phase1_local_weight * local_reward
    return max(weights.phase1_clip_min, min(weights.phase1_clip_max, mixed))


def compute_phase2_reward(
    *,
    global_reward: float,
    normalized_hops: float,
    projected_load_ratio: float,
    cache_hit_ratio: float,
    weights: RewardWeights,
) -> float:
    local_reward = compute_node_affinity_bonus(
        normalized_hops=normalized_hops,
        projected_load_ratio=projected_load_ratio,
        cache_hit_ratio=cache_hit_ratio,
    )
    mixed = weights.phase2_global_weight * float(global_reward) + weights.phase2_local_weight * local_reward
    return max(weights.phase2_clip_min, min(weights.phase2_clip_max, mixed))
