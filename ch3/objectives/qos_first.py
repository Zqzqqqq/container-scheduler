from __future__ import annotations

from math import log1p


def compute_qos_first_score(
    *,
    avg_response_time_ms: float,
    success_rate: float,
    image_pull_cost: float,
    resource_cost: float,
    success_threshold: float = 0.98,
    response_time_threshold_ms: float = 100.0,
) -> dict[str, float]:
    success_violation = max(0.0, success_threshold - success_rate) / max(1.0 - success_threshold, 1e-8)
    response_violation = max(0.0, avg_response_time_ms - response_time_threshold_ms) / max(response_time_threshold_ms, 1e-8)
    qos_feasible = 1.0 if success_violation == 0.0 and response_violation == 0.0 else 0.0

    normalized_response_pref = min(avg_response_time_ms / response_time_threshold_ms, 3.0)
    normalized_success_pref = min(max(0.0, (1.0 - success_rate) / max(1.0 - success_threshold, 1e-8)), 3.0)
    normalized_image_cost = min(log1p(max(image_pull_cost, 0.0)) / log1p(100000.0), 3.0)
    normalized_resource_cost = min(max(resource_cost, 0.0) / 250.0, 3.0)

    qos_primary_penalty = 1000.0 * success_violation + 500.0 * response_violation
    qos_secondary_score = 5.0 * normalized_success_pref + 5.0 * normalized_response_pref
    cost_secondary_score = 0.8 * normalized_image_cost + 0.2 * normalized_resource_cost
    qos_first_score = qos_primary_penalty + qos_secondary_score + cost_secondary_score

    return {
        "qos_feasible": qos_feasible,
        "qos_primary_penalty": qos_primary_penalty,
        "qos_secondary_score": qos_secondary_score,
        "cost_secondary_score": cost_secondary_score,
        "qos_first_score": qos_first_score,
    }
