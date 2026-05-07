from __future__ import annotations

from collections import defaultdict
from math import log1p
import math

import numpy as np

from ch3.objectives.qos_first import compute_qos_first_score
from foundation.contracts.algorithm import DeploymentPlan

COMMUNICATION_WEIGHT = 1.0
USER_DISTANCE_WEIGHT = 1.0
QUEUEING_WEIGHT = 1.0
OVERLOAD_PENALTY_WEIGHT = 20.0
DEPLOYMENT_WEIGHT = 1.0
RUNTIME_RESPONSE_WEIGHT = 1.0
RUNTIME_TIMEOUT_PENALTY_WEIGHT = 100.0
LATENCY_REFERENCE_MS = 100.0
IMAGE_COST_REFERENCE = 100000.0
RESOURCE_COST_REFERENCE = 500.0
SECONDARY_LATENCY_WEIGHT = 0.5
SECONDARY_IMAGE_WEIGHT = 0.3
SECONDARY_RESOURCE_WEIGHT = 0.2


def compute_success_sla_score(
    *,
    avg_response_time_ms: float,
    success_rate: float,
    image_pull_cost: float,
    resource_cost: float,
    success_threshold: float = 0.98,
    response_time_threshold_ms: float = LATENCY_REFERENCE_MS,
) -> dict[str, float]:
    success_gap = max(0.0, float(success_threshold) - float(success_rate))
    latency_gap = max(0.0, float(avg_response_time_ms) - float(response_time_threshold_ms))
    latency_violation_rate = latency_gap / max(float(response_time_threshold_ms), 1e-8)
    success_sla_feasible = 1.0 if success_gap == 0.0 else 0.0

    normalized_latency = min(max(float(avg_response_time_ms), 0.0) / max(float(response_time_threshold_ms), 1e-8), 3.0)
    normalized_image_cost = min(log1p(max(image_pull_cost, 0.0)) / log1p(IMAGE_COST_REFERENCE), 3.0)
    normalized_resource_cost = min(max(resource_cost, 0.0) / RESOURCE_COST_REFERENCE, 3.0)
    secondary_objective_score = (
        SECONDARY_LATENCY_WEIGHT * normalized_latency
        + SECONDARY_IMAGE_WEIGHT * normalized_image_cost
        + SECONDARY_RESOURCE_WEIGHT * normalized_resource_cost
    )
    success_sla_penalty = success_gap / max(1.0 - float(success_threshold), 1e-8)
    return {
        "success_sla_feasible": success_sla_feasible,
        "success_gap": success_gap,
        "latency_gap": latency_gap,
        "latency_violation_rate": latency_violation_rate,
        "normalized_latency": normalized_latency,
        "normalized_image_cost": normalized_image_cost,
        "normalized_resource_cost": normalized_resource_cost,
        "secondary_objective_score": secondary_objective_score,
        "success_sla_penalty": success_sla_penalty,
        # Compatibility field for existing comparison code paths.
        "constrained_cost_score": secondary_objective_score,
    }


def compute_constrained_cost_score(
    *,
    avg_response_time_ms: float,
    success_rate: float,
    image_pull_cost: float,
    resource_cost: float,
    success_threshold: float = 0.98,
    response_time_threshold_ms: float = LATENCY_REFERENCE_MS,
) -> dict[str, float]:
    return compute_success_sla_score(
        avg_response_time_ms=avg_response_time_ms,
        success_rate=success_rate,
        image_pull_cost=image_pull_cost,
        resource_cost=resource_cost,
        success_threshold=success_threshold,
        response_time_threshold_ms=response_time_threshold_ms,
    )


def build_success_sla_ranking_key(row: dict[str, float | int | str]) -> tuple[float, float, float]:
    success_sla_feasible = float(row.get("success_sla_feasible", 0.0) or 0.0)
    secondary_objective_score = float(row.get("secondary_objective_score", math.inf) or math.inf)
    avg_response_time_ms = float(row.get("avg_response_time_ms", math.inf) or math.inf)
    return (0.0 if success_sla_feasible >= 1.0 else 1.0, secondary_objective_score, avg_response_time_ms)


def build_constrained_ranking_key(row: dict[str, float | int | str]) -> tuple[float, float, float]:
    return build_success_sla_ranking_key(row)


def summary_is_better(candidate: dict[str, float | int | str], incumbent: dict[str, float | int | str] | None) -> bool:
    if incumbent is None:
        return True
    return build_success_sla_ranking_key(candidate) < build_success_sla_ranking_key(incumbent)


def build_interaction_matrix(scene) -> tuple[np.ndarray, tuple[str, ...]]:
    service_ids = tuple(service.service_id for service in scene.services)
    service_index = {service_id: idx for idx, service_id in enumerate(service_ids)}
    matrix = np.zeros((len(service_ids), len(service_ids)))
    for job_type in scene.job_types:
        for task in job_type.tasks:
            dst_idx = service_index.get(task.service_id)
            for predecessor_id in task.predecessors:
                src_service_id = job_type.task_by_id(predecessor_id).service_id
                src_idx = service_index.get(src_service_id)
                if src_idx is None or dst_idx is None or src_idx == dst_idx:
                    continue
                matrix[src_idx, dst_idx] += max(job_type.frequency, 1)
    max_value = matrix.max()
    if max_value > 0:
        matrix = matrix / max_value
    return matrix, service_ids


def calculate_static_breakdown(*, scene, deployment_plan: DeploymentPlan, deployment_accounting=None) -> dict[str, float]:
    interaction_matrix, service_ids = build_interaction_matrix(scene)
    service_task_alphas = _service_task_alphas(scene)
    service_arrival_rates = _service_arrival_rates(scene)

    static_comm_cost = _communication_cost(scene, deployment_plan, interaction_matrix, service_ids)
    static_user_dist_cost = _user_distance_cost(scene, deployment_plan)
    static_queueing_cost, static_overload_cost = _queueing_cost(
        scene,
        deployment_plan,
        service_arrival_rates=service_arrival_rates,
        service_task_alphas=service_task_alphas,
    )
    deployment_cost, image_pull_cost, resource_cost = _resolve_deployment_costs(scene, deployment_plan, deployment_accounting)

    static_latency_cost = (
        COMMUNICATION_WEIGHT * static_comm_cost
        + USER_DISTANCE_WEIGHT * static_user_dist_cost
        + QUEUEING_WEIGHT * static_queueing_cost
        + OVERLOAD_PENALTY_WEIGHT * static_overload_cost
    )
    static_objective = static_latency_cost + DEPLOYMENT_WEIGHT * deployment_cost
    return {
        "static_objective": static_objective,
        "static_latency_cost": static_latency_cost,
        "static_comm_cost": static_comm_cost,
        "static_user_dist_cost": static_user_dist_cost,
        "static_queueing_cost": static_queueing_cost,
        "static_overload_cost": static_overload_cost,
        "deployment_cost": deployment_cost,
        "image_pull_cost": image_pull_cost,
        "resource_cost": resource_cost,
    }


def calculate_static_proxy_breakdown(*, scene, deployment_plan: DeploymentPlan, deployment_accounting=None) -> dict[str, float]:
    static = calculate_static_breakdown(
        scene=scene,
        deployment_plan=deployment_plan,
        deployment_accounting=deployment_accounting,
    )
    success_proxy = compute_success_sla_score(
        avg_response_time_ms=static["static_latency_cost"],
        success_rate=1.0 if static["static_overload_cost"] <= 0.0 else max(0.0, 1.0 - static["static_overload_cost"] / 10.0),
        image_pull_cost=static["image_pull_cost"],
        resource_cost=static["resource_cost"],
    )
    return {
        **success_proxy,
        "static_proxy_latency_ms": static["static_latency_cost"],
    }


def calculate_runtime_breakdown(*, scene, deployment_plan: DeploymentPlan, runtime_metrics, deployment_accounting=None) -> dict[str, float]:
    static = calculate_static_breakdown(
        scene=scene,
        deployment_plan=deployment_plan,
        deployment_accounting=deployment_accounting,
    )
    runtime_latency_cost = (
        RUNTIME_RESPONSE_WEIGHT * runtime_metrics.avg_response_time_ms
        + RUNTIME_TIMEOUT_PENALTY_WEIGHT * runtime_metrics.timeout_rate * 100.0
    )
    qos = compute_qos_first_score(
        avg_response_time_ms=runtime_metrics.avg_response_time_ms,
        success_rate=runtime_metrics.success_rate,
        image_pull_cost=static["image_pull_cost"],
        resource_cost=static["resource_cost"],
    )
    success_sla = compute_success_sla_score(
        avg_response_time_ms=runtime_metrics.avg_response_time_ms,
        success_rate=runtime_metrics.success_rate,
        image_pull_cost=static["image_pull_cost"],
        resource_cost=static["resource_cost"],
    )
    return {
        "runtime_objective": runtime_latency_cost + DEPLOYMENT_WEIGHT * static["deployment_cost"],
        "runtime_latency_cost": runtime_latency_cost,
        "deployment_cost": static["deployment_cost"],
        "image_pull_cost": static["image_pull_cost"],
        "resource_cost": static["resource_cost"],
        "qos_primary_penalty": qos["qos_primary_penalty"],
        "qos_secondary_score": qos["qos_secondary_score"],
        "cost_secondary_score": qos["cost_secondary_score"],
        "qos_first_score": qos["qos_first_score"],
        **success_sla,
    }


def collect_episode_metrics(*, scene, deployment_plan: DeploymentPlan, runtime_metrics, episode: int, deployment_accounting=None) -> dict[str, float | int | str]:
    static = calculate_static_breakdown(
        scene=scene,
        deployment_plan=deployment_plan,
        deployment_accounting=deployment_accounting,
    )
    runtime = calculate_runtime_breakdown(
        scene=scene,
        deployment_plan=deployment_plan,
        runtime_metrics=runtime_metrics,
        deployment_accounting=deployment_accounting,
    )
    return {
        "episode": episode,
        "total_requests": runtime_metrics.total_requests,
        "total_success": runtime_metrics.total_success,
        "total_timeout": runtime_metrics.total_timeout,
        "num_instances": runtime_metrics.num_instances,
        "success_rate": runtime_metrics.success_rate,
        "timeout_rate": runtime_metrics.timeout_rate,
        "avg_response_time_ms": runtime_metrics.avg_response_time_ms,
        "avg_wired_delay_ms": runtime_metrics.avg_wired_delay_ms,
        "avg_wireless_delay_ms": runtime_metrics.avg_wireless_delay_ms,
        "avg_queueing_delay_ms": runtime_metrics.avg_queueing_delay_ms,
        "avg_processing_delay_ms": runtime_metrics.avg_processing_delay_ms,
        "load_std": _node_load_std(deployment_plan),
        **static,
        **runtime,
    }


def aggregate_episode_metrics(rows: list[dict[str, float | int | str]], *, algorithm: str) -> dict[str, float | int | str]:
    if not rows:
        return {"algorithm": algorithm, "episodes": 0}
    numeric_keys = [key for key in rows[0] if key != "episode"]
    summary: dict[str, float | int | str] = {"algorithm": algorithm, "episodes": len(rows)}
    for key in numeric_keys:
        values = [row[key] for row in rows]
        if isinstance(values[0], (int, float)):
            summary[key] = float(np.mean(values))
            summary[f"{key}_std"] = float(np.std(values))
    return summary


def _service_task_alphas(scene) -> dict[str, list[float]]:
    alphas: dict[str, list[float]] = defaultdict(list)
    for job_type in scene.job_types:
        for task in job_type.tasks:
            alphas[task.service_id].append(task.alpha)
    return alphas


def _service_arrival_rates(scene) -> dict[str, float]:
    job_types = {job.job_type_id: job for job in scene.job_types}
    rates: dict[str, float] = defaultdict(float)
    for user in scene.users:
        user_rate = 1.0 / max(user.interval_ms, 1)
        job_type = job_types[user.job_type_id]
        for task in job_type.tasks:
            rates[task.service_id] += user_rate
    return rates


def _communication_cost(scene, deployment_plan: DeploymentPlan, matrix: np.ndarray, service_ids: tuple[str, ...]) -> float:
    total = 0.0
    for src_idx, src_service_id in enumerate(service_ids):
        if src_service_id not in deployment_plan.placements:
            continue
        for dst_idx, dst_service_id in enumerate(service_ids):
            if src_idx == dst_idx or matrix[src_idx, dst_idx] <= 0 or dst_service_id not in deployment_plan.placements:
                continue
            delay_ms = _min_delay_between(
                scene,
                deployment_plan.placements[src_service_id],
                deployment_plan.placements[dst_service_id],
            )
            total += matrix[src_idx, dst_idx] * delay_ms
    return total


def _user_distance_cost(scene, deployment_plan: DeploymentPlan) -> float:
    job_types = {job.job_type_id: job for job in scene.job_types}
    total = 0.0
    for service in scene.services:
        if service.service_id not in deployment_plan.placements:
            continue
        users = [user for user in scene.users if any(task.service_id == service.service_id for task in job_types[user.job_type_id].tasks)]
        if not users:
            continue
        cost = 0.0
        placements = deployment_plan.placements[service.service_id]
        for user in users:
            cost += min(scene.topology.shortest_path_delay_ms(user.closest_node_id, node_id) for node_id in placements)
        total += cost / len(users)
    return total


def _queueing_cost(scene, deployment_plan: DeploymentPlan, *, service_arrival_rates: dict[str, float], service_task_alphas: dict[str, list[float]]) -> tuple[float, float]:
    total_queueing = 0.0
    total_overload = 0.0
    for service in scene.services:
        if service.service_id not in deployment_plan.placements:
            continue
        arrival_rate = service_arrival_rates.get(service.service_id, 0.0)
        instances = max(len(deployment_plan.placements[service.service_id]), 1)
        alpha_samples = service_task_alphas.get(service.service_id, [1.0])
        avg_processing_ms = sum(8.0 + service.cpu_units * 4.0 * alpha for alpha in alpha_samples) / len(alpha_samples)
        service_rate = 1.0 / max(avg_processing_ms, 1.0)
        total_service_rate = service_rate * instances
        utilization = arrival_rate / max(total_service_rate, 1e-9)
        if utilization >= 1.0:
            total_overload += (utilization - 1.0) * 10.0
            total_queueing += min(avg_processing_ms * 10.0, 200.0)
            continue
        if utilization > 0.85:
            total_queueing += min((utilization / max(1.0 - utilization, 1e-9)) * avg_processing_ms, 200.0)
        else:
            total_queueing += utilization * avg_processing_ms
    return total_queueing, total_overload


def _resolve_deployment_costs(scene, deployment_plan: DeploymentPlan, deployment_accounting) -> tuple[float, float, float]:
    if deployment_accounting is not None:
        image_pull_cost = float(deployment_accounting.image_pull_cost)
        resource_cost = float(deployment_accounting.resource_cost)
        return image_pull_cost * 0.2 + resource_cost * 0.5, image_pull_cost, resource_cost

    image_pull_cost = 0.0
    resource_cost = 0.0
    cached_layers_by_node: dict[int, set[str]] = {node.node_id: set() for node in scene.edge_nodes}
    services_by_id = {service.service_id: service for service in scene.services}
    layer_catalog = {
        layer.layer_id: layer
        for service in scene.services
        for layer in service.image_layers
    }
    for node_id, layer_ids in deployment_plan.prewarm_layers.items():
        for layer_id in layer_ids:
            layer = layer_catalog.get(layer_id)
            if layer is None or layer_id in cached_layers_by_node[int(node_id)]:
                continue
            provider_delay_ms = _best_provider_delay_ms(scene, cached_layers_by_node, int(node_id), layer.layer_id)
            if provider_delay_ms is None:
                image_pull_cost += 25.0 + (layer.size_bytes / 50_000_000.0)
            else:
                image_pull_cost += 5.0 + max(provider_delay_ms, 1.0) * (layer.size_bytes / 50_000_000.0)
            cached_layers_by_node[int(node_id)].add(layer.layer_id)
    for service_id, node_ids in deployment_plan.placements.items():
        service = services_by_id[service_id]
        resource_cost += len(node_ids) * (
            float(service.cpu_units) + float(service.memory_mb) / 1000.0 + float(service.storage_mb) / 1000.0
        )
        for node_id in node_ids:
            for layer in service.image_layers:
                if layer.layer_id in cached_layers_by_node[node_id]:
                    continue
                provider_delay_ms = _best_provider_delay_ms(scene, cached_layers_by_node, node_id, layer.layer_id)
                if provider_delay_ms is None:
                    image_pull_cost += 25.0 + (layer.size_bytes / 50_000_000.0)
                else:
                    image_pull_cost += 5.0 + max(provider_delay_ms, 1.0) * (layer.size_bytes / 50_000_000.0)
                cached_layers_by_node[node_id].add(layer.layer_id)
    return image_pull_cost * 0.2 + resource_cost * 0.5, image_pull_cost, resource_cost


def _best_provider_delay_ms(scene, cached_layers_by_node: dict[int, set[str]], target_node_id: int, layer_id: str) -> float | None:
    best = None
    for node_id, cached_layers in cached_layers_by_node.items():
        if node_id == target_node_id or layer_id not in cached_layers:
            continue
        path_delay_ms = scene.topology.shortest_path_delay_ms(node_id, target_node_id)
        if best is None or path_delay_ms < best:
            best = path_delay_ms
    return best


def _min_delay_between(scene, left_nodes: tuple[int, ...], right_nodes: tuple[int, ...]) -> float:
    return min(scene.topology.shortest_path_delay_ms(left, right) for left in left_nodes for right in right_nodes)


def _node_load_std(deployment_plan: DeploymentPlan) -> float:
    counts: dict[int, int] = defaultdict(int)
    for node_ids in deployment_plan.placements.values():
        for node_id in node_ids:
            counts[node_id] += 1
    return float(np.std(list(counts.values()) or [0.0]))
