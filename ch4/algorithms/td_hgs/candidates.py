"""Extract migration candidates from state and context."""
from __future__ import annotations

from typing import Any


def get_migration_candidates(
    state: Any,
    context: Any,
    *,
    max_candidates: int = 20,
    migration_cooldown_ms: float = 10000.0,
    now_ms: float | None = None,
) -> list[tuple[int, int, tuple[int, ...]]]:
    """
    Extract migration candidates from state.

    Returns list of (instance_id, source_node_id, target_node_ids) tuples.
    Each target_node_ids is a tuple of valid target node IDs (top-K from migration_candidate_map).

    Args:
        state: Chapter4RuntimeState
        context: Runtime context
        max_candidates: Maximum number of candidates to return
        migration_cooldown_ms: Cooldown period (not used here, but kept for interface)
        now_ms: Current time in ms (not used here, but kept for interface)

    Returns:
        List of (instance_id, source_node_id, target_node_ids) tuples
    """
    migration_actor_obs_batch = getattr(state, "migration_actor_obs_batch", {}) or {}
    migration_candidate_map = getattr(state, "migration_candidate_map", {}) or {}
    snapshot = getattr(state, "snapshot", None)

    if not snapshot:
        return []

    candidates: list[tuple[int, int, tuple[int, ...]]] = []

    for instance_id, obs in migration_actor_obs_batch.items():
        instance_id_int = int(instance_id)
        instance_obs = snapshot.instances.get(instance_id_int)
        if instance_obs is None:
            continue

        source_node_id = int(instance_obs.node_id)
        target_node_ids = migration_candidate_map.get(instance_id_int, ())
        if not target_node_ids:
            continue

        # Filter out invalid targets (-1 means no target)
        valid_targets = tuple(nid for nid in target_node_ids if nid >= 0)
        if not valid_targets:
            continue

        candidates.append((instance_id_int, source_node_id, valid_targets))

    # Limit candidates to control HGS complexity
    if len(candidates) > max_candidates:
        # Sort by priority: prefer instances with more target options and higher queue
        def priority_key(x):
            instance_id, _, target_node_ids = x
            queue_len = 0.0
            if snapshot and snapshot.instances:
                inst_obs = snapshot.instances.get(instance_id)
                if inst_obs:
                    queue_len = float(getattr(inst_obs, "queue_length", 0) or 0)
            return (len(target_node_ids), queue_len)

        candidates.sort(key=priority_key, reverse=True)
        candidates = candidates[:max_candidates]

    return candidates
