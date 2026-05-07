"""Build node feature matrix x (N x F) from Ch4 runtime state for GMA."""
from __future__ import annotations

from typing import Any

import numpy as np

from ch4.algorithms.gma.graph_utils import get_node_order


def build_node_feature_matrix(
    state: Any,
    context: Any,
    *,
    config: Any = None,
    num_services: int = 0,
) -> np.ndarray:
    """
    Build feature matrix x of shape (N, F) where N = num nodes, F = feature dim.
    Row order matches get_node_order(context).
    """
    node_ids = get_node_order(context)
    N = len(node_ids)
    if N == 0:
        return np.zeros((0, 1), dtype=np.float32)

    node_resources = getattr(state, "node_resources", {}) or {}
    node_container_counts = getattr(state, "node_container_counts", {}) or {}
    snapshot = getattr(state, "snapshot", None)
    nodes_snapshot = getattr(snapshot, "nodes", {}) if snapshot else {}
    service_instances = getattr(state, "service_instances", {}) or {}
    services = getattr(context.runtime.scene, "services", None) or ()
    num_svc = num_services or max(len(service_instances), len(services), 1)
    service_ids = sorted(service_instances.keys())[:num_svc] if service_instances else [getattr(s, "service_id", "") for s in services][:num_svc]

    # Per-node: instance count per service (for this node)
    placements = getattr(context.deployment_accounting, "instance_placements", {}) or {}
    max_instances = max(int(getattr(config, "max_instances_per_service", 8)) if config else 8, 1)
    # Global cost/scale signals (so policy can learn to avoid over-provisioning)
    total_instances = 0
    if snapshot and hasattr(snapshot, "services"):
        total_instances = sum(int(getattr(s, "instance_count", 0)) for s in snapshot.services.values())
    total_instances_norm = float(total_instances) / float(max(num_svc * max_instances, 1))
    rtc = float(getattr(context.deployment_accounting, "resource_time_cost", 0.0) or 0.0)
    rtc_norm = min(2.0, rtc / 5000.0)  # scale so ~0--2 for typical RTC
    max_containers_global = 1.0
    for nid in node_ids:
        cnt = node_container_counts.get(nid, 0)
        res = node_resources.get(nid, {})
        mc = float(res.get("max_containers", 0) or 0)
        if mc > 0:
            max_containers_global = max(max_containers_global, mc)

    features_list = []
    for node_id in node_ids:
        res = node_resources.get(node_id, {})
        cnt = node_container_counts.get(node_id, 0)
        node_obs = nodes_snapshot.get(node_id)

        # Scalars
        cpu_util = float(res.get("cpu_util", 0.0) or 0.0)
        mem_util = float(res.get("mem_util", 0.0) or 0.0)
        cpu_avail = float(res.get("cpu_avail", 0.0) or 0.0)
        mem_avail = float(res.get("mem_avail", 0.0) or 0.0)
        max_containers = max(float(res.get("max_containers", 0) or 0), 1.0)
        container_norm = float(cnt) / max_containers

        headroom = 0.0
        local_user_density = 0.0
        if node_obs is not None:
            headroom = float(getattr(node_obs, "headroom", 0.0) or 0.0)
            local_user_density = float(getattr(node_obs, "local_user_density", 0.0) or 0.0)

        row = [cpu_util, mem_util, cpu_avail, mem_avail, container_norm, headroom, local_user_density]

        # Per-service instance count on this node (normalized)
        for sid in service_ids:
            place = placements.get(sid, {})
            c = int(place.get(node_id, 0))
            row.append(float(c) / float(max_instances))
        # If fewer services than num_services, pad with zeros
        for _ in range(num_svc - len(service_ids)):
            row.append(0.0)

        # Global stats (same for all nodes, helps context)
        backlog = float(getattr(state, "pending_rate", 0.0) or 0.0)
        tr = float(getattr(snapshot, "recent_timeout_rate", 0.0) or 0.0) if snapshot else 0.0
        row.append(backlog)
        row.append(min(1.0, tr))
        row.append(total_instances_norm)
        row.append(rtc_norm)

        features_list.append(row)

    x = np.asarray(features_list, dtype=np.float32)
    return x
