"""Compute fitness for a migration plan: α·locality_gain + β·load_balance + γ·cost."""
from __future__ import annotations

import math
from typing import Any

from ch4.algorithms.runtime import _compute_cached_layer_ratio, _estimate_pull_time_ms


def compute_fitness(
    state: Any,
    context: Any,
    migration_plan: dict[int, int | None],
    *,
    alpha: float = 1.0,
    beta: float = 4.0,
    gamma: float = 1.0,
) -> float:
    """Fitness = -alpha*locality_gain + beta*load_imbalance + gamma*migration_cost.

    Lower is better. Locality gain is *negative* cost: migrating closer to
    users / predecessors *reduces* fitness, encouraging migration.
    """
    snapshot = getattr(state, "snapshot", None)
    if not snapshot:
        return 1e9

    node_resources = getattr(state, "node_resources", {}) or {}
    node_container_counts = getattr(state, "node_container_counts", {}) or {}
    services_by_id = {service.service_id: service for service in context.runtime.scene.services}
    nodes_by_id = {n.node_id: n for n in context.runtime.edge_nodes}
    node_obs_by_id = {nid: snapshot.nodes[nid] for nid in snapshot.nodes} if snapshot.nodes else {}

    future_container_counts: dict[int, int] = dict(node_container_counts)
    migrated_instances: set[int] = set()
    for instance_id, target_node_id in migration_plan.items():
        if target_node_id is None:
            continue
        instance_obs = snapshot.instances.get(instance_id)
        if instance_obs is None:
            continue
        source_node_id = int(instance_obs.node_id)
        target_node_id_int = int(target_node_id)
        if source_node_id == target_node_id_int:
            continue
        if source_node_id in future_container_counts:
            future_container_counts[source_node_id] = max(0, future_container_counts[source_node_id] - 1)
        future_container_counts[target_node_id_int] = future_container_counts.get(target_node_id_int, 0) + 1
        migrated_instances.add(instance_id)

    # --- Load balance (paper eq. 25) ---
    omega1, omega2 = 0.4, 0.6
    future_node_loads: dict[int, float] = {}
    for node in context.runtime.edge_nodes:
        nid = node.node_id
        nr = node_resources.get(nid, {})
        cpu_util = float(nr.get("cpu_util", 0.0) or 0.0)
        mem_util = float(nr.get("mem_util", 0.0) or 0.0)
        max_c = max(float(nr.get("max_containers", 1.0) or 1.0), 1.0)
        c_norm = float(future_container_counts.get(nid, 0)) / max_c
        future_node_loads[nid] = omega1 * cpu_util + omega2 * mem_util + 0.2 * c_norm

    if future_node_loads:
        loads = list(future_node_loads.values())
        mean_l = sum(loads) / float(len(loads))
        load_balance = math.sqrt(sum((l - mean_l) ** 2 for l in loads) / float(len(loads)))
    else:
        load_balance = 0.0

    # --- Locality gain: reward for migrating toward higher user density / cached layers ---
    locality_gain = 0.0
    for instance_id, target_node_id in migration_plan.items():
        if target_node_id is None or instance_id not in migrated_instances:
            continue
        inst = snapshot.instances.get(instance_id)
        if inst is None:
            continue
        service = services_by_id.get(inst.service_id)
        src_nid = int(inst.node_id)
        tgt_nid = int(target_node_id)
        src_obs = node_obs_by_id.get(src_nid)
        tgt_obs = node_obs_by_id.get(tgt_nid)
        src_density = float(src_obs.local_user_density) if src_obs else 0.0
        tgt_density = float(tgt_obs.local_user_density) if tgt_obs else 0.0
        density_improvement = tgt_density - src_density

        tgt_node = nodes_by_id.get(tgt_nid)
        src_node = nodes_by_id.get(src_nid)
        tgt_cache = float(_compute_cached_layer_ratio(service, tgt_node)) if service and tgt_node else 0.0
        src_cache = float(_compute_cached_layer_ratio(service, src_node)) if service and src_node else 0.0
        cache_improvement = tgt_cache - src_cache

        locality_gain += 10.0 * max(density_improvement, 0.0) + 5.0 * max(cache_improvement, 0.0)

    # --- Migration cost (normalized pull time) ---
    migration_cost = 0.0
    for instance_id, target_node_id in migration_plan.items():
        if target_node_id is None or instance_id not in migrated_instances:
            continue
        inst = snapshot.instances.get(instance_id)
        if inst is None:
            continue
        service = services_by_id.get(inst.service_id)
        tgt_node = nodes_by_id.get(int(target_node_id))
        if service and tgt_node:
            _missing_mb, pull_time_ms = _estimate_pull_time_ms(service, tgt_node, context)
            migration_cost += pull_time_ms / 1000.0

    # --- Capacity violation penalty ---
    capacity_penalty = 0.0
    for node in context.runtime.edge_nodes:
        nid = node.node_id
        fc = future_container_counts.get(nid, 0)
        max_c = max(float(node_resources.get(nid, {}).get("max_containers", 1.0) or 1.0), 1.0)
        if fc > max_c:
            capacity_penalty += (fc - max_c) * 10000.0

    # --- High-load penalty ---
    high_load_penalty = 0.0
    for nid, load in future_node_loads.items():
        if load > 0.85:
            high_load_penalty += (load - 0.85) * 50.0

    fitness = (
        -alpha * locality_gain
        + beta * load_balance
        + gamma * migration_cost
        + high_load_penalty
        + capacity_penalty
    )
    return float(fitness)
