from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from ch4.diagnostics import record_metric, summarize_metrics
from foundation.contracts.runtime import ReconfigurationActionType


def _current_node_resource_usage(context, node_id: int) -> dict[str, float]:
    services_by_id = {service.service_id: service for service in context.runtime.scene.services}
    usage = {"cpu": 0.0, "memory": 0.0, "storage": 0.0}
    for service_id, placements in context.deployment_accounting.instance_placements.items():
        count = int(placements.get(node_id, 0))
        if count <= 0:
            continue
        service = services_by_id.get(service_id)
        if service is None:
            continue
        usage["cpu"] += count * float(service.cpu_units)
        usage["memory"] += count * float(service.memory_mb)
        usage["storage"] += count * float(service.storage_mb)
    return usage


def _estimate_pull_time_ms(service, node, context) -> tuple[float, float]:
    missing_bytes = 0
    pull_time_ms = 0.0
    for layer in getattr(service, "image_layers", ()) or ():
        if node.has_cached_layer(layer.layer_id):
            continue
        missing_bytes += int(layer.size_bytes)
        provider_delay = None
        for candidate in context.runtime.edge_nodes:
            if candidate.node_id == node.node_id or not candidate.has_cached_layer(layer.layer_id):
                continue
            delay = context.runtime.shortest_path_delay_ms(candidate.node_id, node.node_id)
            if provider_delay is None or delay < provider_delay:
                provider_delay = delay
        if provider_delay is None:
            pull_time_ms += 25.0 + (float(layer.size_bytes) / 50_000_000.0)
        else:
            pull_time_ms += 5.0 + max(1.0, float(provider_delay)) * (float(layer.size_bytes) / 50_000_000.0)
    return missing_bytes / (1024.0 * 1024.0), pull_time_ms


def _compute_cached_layer_ratio(service, node) -> float:
    layers = tuple(getattr(service, "image_layers", ()) or ())
    if not layers:
        return 1.0
    cached_layers = sum(1 for layer in layers if node.has_cached_layer(layer.layer_id))
    return float(cached_layers) / float(len(layers))


def _build_cloud_actor_obs(
    *,
    snapshot,
    context,
    config,
    service_instances,
    service_loads,
    service_qos_violations,
    total_operating_cost: float,
    timeout_virtual_queue: float,
    response_time_virtual_queue: float,
    timeout_excess: float,
    response_time_excess: float,
) -> tuple[float, ...]:
    features: list[float] = []
    max_instances = max(int(getattr(config, "max_instances_per_service", 1) or 1), 1)
    for service in sorted(context.runtime.scene.services, key=lambda item: item.service_id):
        service_id = service.service_id
        hosting_nodes = [node for node in context.runtime.edge_nodes if any(inst.service_id == service_id for inst in node.instances)]
        avg_cache_ratio = (
            sum(_compute_cached_layer_ratio(service, node) for node in hosting_nodes) / float(len(hosting_nodes))
            if hosting_nodes
            else 0.0
        )
        avg_local_density = (
            sum(float(snapshot.nodes.get(node.node_id).local_user_density) for node in hosting_nodes if snapshot.nodes.get(node.node_id) is not None)
            / float(len(hosting_nodes))
            if hosting_nodes
            else 0.0
        )
        features.extend(
            [
                float(service_instances.get(service_id, 0)) / float(max_instances),
                float(service_loads.get(service_id, 0.0)) / max(float(getattr(config, "scale_up_queue_threshold", 18.0)), 1.0),
                float(service_qos_violations.get(service_id, 0.0)),
                float(avg_cache_ratio),
                float(avg_local_density),
            ]
        )
    response_target = max(float(getattr(config, "response_time_target_ms", 250.0) or 250.0), 1.0)
    features.extend(
        [
            float(snapshot.backlog_pressure),
            float(snapshot.recent_timeout_rate),
            float(snapshot.recent_avg_response_time_ms) / response_target,
            float(total_operating_cost) / max(float(len(context.runtime.scene.services) or 1), 1.0),
            float(timeout_virtual_queue),
            float(response_time_virtual_queue),
            float(max(timeout_excess, 0.0)),
            float(max(response_time_excess, 0.0)),
            float(snapshot.recent_cross_node_ratio),
        ]
    )
    return tuple(features)


def build_per_service_actor_obs(
    *,
    snapshot,
    context,
    config,
    service_id: str,
    service_instances,
    service_loads,
    service_qos_violations,
    total_operating_cost: float,
    timeout_virtual_queue: float,
    cost_virtual_queue: float,
) -> tuple[float, ...]:
    max_instances = max(int(getattr(config, "max_instances_per_service", 1) or 1), 1)
    service = next((s for s in context.runtime.scene.services if s.service_id == service_id), None)
    hosting_nodes = [node for node in context.runtime.edge_nodes if any(inst.service_id == service_id for inst in node.instances)]
    avg_cache_ratio = (
        sum(_compute_cached_layer_ratio(service, node) for node in hosting_nodes) / float(len(hosting_nodes))
        if hosting_nodes and service
        else 0.0
    )
    avg_local_density = (
        sum(float(snapshot.nodes.get(node.node_id).local_user_density) for node in hosting_nodes if snapshot.nodes.get(node.node_id) is not None)
        / float(len(hosting_nodes))
        if hosting_nodes
        else 0.0
    )
    instances_count = max(int(service_instances.get(service_id, 0)), 1)
    total_load = float(service_loads.get(service_id, 0.0))
    threshold = max(float(getattr(config, "scale_up_queue_threshold", 18.0)), 1.0)
    per_instance_load = (total_load / float(instances_count)) / threshold
    local_features = [
        float(service_instances.get(service_id, 0)) / float(max_instances),
        total_load / threshold,
        float(per_instance_load),
        float(service_qos_violations.get(service_id, 0.0)),
        float(avg_cache_ratio),
        float(avg_local_density),
    ]
    response_target = max(float(getattr(config, "response_time_target_ms", 250.0) or 250.0), 1.0)
    num_services = max(len(context.runtime.scene.services), 1)
    global_features = [
        float(snapshot.backlog_pressure),
        float(snapshot.recent_timeout_rate),
        float(snapshot.recent_avg_response_time_ms) / response_target,
        float(total_operating_cost) / max(float(num_services) * 10.0, 1.0),
        float(timeout_virtual_queue),
        float(cost_virtual_queue),
    ]
    return tuple(local_features + global_features)


def compute_per_service_reward(
    *,
    service_id: str,
    state,
    next_state,
    config,
    **_kwargs,
) -> float:
    """Per-service Lyapunov drift-plus-penalty reward for the central agent.

    Uses the same structure as the team reward: the virtual queues from the
    state weight the constraint violation terms, while V weights the cost term.
    The cost term combines a linear instance penalty (no dead zone) with the
    per-service share of resource_time_cost_delta for direct cost awareness.
    """
    V = float(getattr(config, "lyapunov_v", 2.0))

    target_timeout = max(float(getattr(config, "qos_target_timeout_rate", 0.08)), 0.001)
    new_timeout = float(next_state.service_qos_violations.get(service_id, 0.0))
    timeout_excess = new_timeout - target_timeout

    response_target = max(float(getattr(config, "response_time_target_ms", 250.0)), 1.0)
    response_time_ms = float(getattr(next_state.snapshot, "recent_avg_response_time_ms", 0.0) or 0.0)
    response_excess = (response_time_ms - response_target) / response_target

    current_instances = int(next_state.service_instances.get(service_id, 0))
    max_instances = max(float(getattr(config, "max_instances_per_service", 6)), 1.0)
    min_instances = max(float(getattr(config, "min_instances_per_service", 1)), 1.0)
    instance_cost = max(float(current_instances) - min_instances, 0.0) / max_instances

    num_services = max(len(next_state.service_instances), 1)
    rtc_delta = float(getattr(next_state, "resource_time_cost_delta", 0.0)) / float(num_services)
    resource_cost_scale = max(max_instances * 10.0, 1.0)
    resource_cost = rtc_delta / resource_cost_scale

    total_cost = instance_cost + resource_cost

    Q_timeout = float(getattr(state, "timeout_virtual_queue", 0.0))
    Q_response = float(getattr(state, "response_time_virtual_queue", 0.0))
    Q_cost = float(getattr(state, "cost_virtual_queue", 0.0))
    norm_cost = _normalized_cost_signal(next_state=next_state, config=config)

    qos_penalty = Q_timeout * max(timeout_excess, 0.0) + Q_response * max(response_excess, 0.0)
    qos_bonus = -min(timeout_excess, 0.0) * 1.0 - min(response_excess, 0.0) * 1.0
    reward = -(V * total_cost + qos_penalty + Q_cost * norm_cost) + qos_bonus

    clip = float(getattr(config, "reward_clip", 0.0) or 0.0)
    if clip > 0.0:
        reward = max(-clip, min(clip, reward))
    return float(reward)


def compute_per_instance_reward(
    *,
    instance_id: int,
    state,
    next_state,
    config,
    action_executed: bool = False,
    **_kwargs,
) -> float:
    """Per-instance Lyapunov drift-plus-penalty reward for the container agent.

    The constraint terms use the service-level QoS of the instance's service.
    The cost term is the migration cost incurred (if any).  Virtual queues
    from the state auto-weight the constraint penalties.
    """
    instance_observation = state.snapshot.instances.get(int(instance_id))
    next_instance_observation = next_state.snapshot.instances.get(int(instance_id))
    reference_instance = next_instance_observation or instance_observation
    if reference_instance is None:
        return 0.0

    V = float(getattr(config, "lyapunov_v", 2.0))
    service_id = str(reference_instance.service_id)

    target_timeout = max(float(getattr(config, "qos_target_timeout_rate", 0.08)), 0.001)
    new_timeout = float(next_state.service_qos_violations.get(service_id, 0.0))
    timeout_excess = new_timeout - target_timeout

    response_target = max(float(getattr(config, "response_time_target_ms", 250.0)), 1.0)
    response_time_ms = float(getattr(next_state.snapshot, "recent_avg_response_time_ms", 0.0) or 0.0)
    response_excess = (response_time_ms - response_target) / response_target

    Q_timeout = float(getattr(state, "timeout_virtual_queue", 0.0))
    Q_response = float(getattr(state, "response_time_virtual_queue", 0.0))
    Q_cost = float(getattr(state, "cost_virtual_queue", 0.0))

    migration_cost = 0.0
    if action_executed:
        num_services = max(len(getattr(state, "service_instances", {})), 1)
        cost_scale = max(float(num_services) * 10.0, 1.0)
        migration_cost = float(getattr(next_state, "migration_cost_delta", 0.0)) / cost_scale

    norm_cost = _normalized_cost_signal(next_state=next_state, config=config)
    qos_penalty = Q_timeout * max(timeout_excess, 0.0) + Q_response * max(response_excess, 0.0)
    qos_bonus = -min(timeout_excess, 0.0) * 1.0 - min(response_excess, 0.0) * 1.0
    reward = -(V * migration_cost + qos_penalty + Q_cost * norm_cost) + qos_bonus

    clip = float(getattr(config, "reward_clip", 0.0) or 0.0)
    if clip > 0.0:
        reward = max(-clip, min(clip, reward))
    return float(reward)


def _normalized_cost_signal(*, next_state, config) -> float:
    num_services = max(len(getattr(next_state, "service_instances", {})), 1)
    cost_scale = max(float(num_services) * 10.0, 1.0)
    return (
        float(getattr(config, "resource_time_cost_weight", 1.0)) * float(getattr(next_state, "resource_time_cost_delta", 0.0))
        + float(getattr(config, "pull_cost_weight", 1.0)) * float(getattr(next_state, "pull_cost_delta", 0.0))
        + float(getattr(config, "migration_cost_weight", 1.0)) * float(getattr(next_state, "migration_cost_delta", 0.0))
    ) / cost_scale


def compute_role_rewards(
    *,
    state,
    next_state,
    config,
    team_reward: float,
    scale_actions,
    move_actions,
) -> tuple[float, float]:
    num_services = max(len(getattr(next_state, "service_instances", {})), 1)
    cost_scale = max(float(num_services) * 10.0, 1.0)

    cloud_shaping = 0.0
    if scale_actions:
        cloud_shaping = -(
            float(getattr(config, "cloud_resource_penalty_weight", 1.0)) * float(getattr(next_state, "resource_time_cost_delta", 0.0)) / cost_scale
            + float(getattr(config, "cloud_pull_penalty_weight", 0.8)) * float(getattr(next_state, "pull_cost_delta", 0.0)) / cost_scale
            + float(getattr(config, "cloud_action_penalty_weight", 0.05)) * float(len(scale_actions))
        )
    cloud_reward = float(team_reward) + cloud_shaping

    locality_gain = max(
        0.0,
        float(getattr(next_state, "dependency_locality_score", 0.0)) - float(getattr(state, "dependency_locality_score", 0.0)),
    )
    cache_quality_gain = max(
        0.0,
        float(getattr(next_state, "deployment_quality", 0.0)) - float(getattr(state, "deployment_quality", 0.0)),
    )
    container_shaping = (
        float(getattr(config, "container_locality_gain_weight", 0.5)) * locality_gain
        + float(getattr(config, "container_cache_gain_weight", 0.4)) * cache_quality_gain
        - float(getattr(config, "container_migration_penalty_weight", 0.5)) * float(getattr(next_state, "migration_cost_delta", 0.0)) / cost_scale
        - float(getattr(config, "container_action_penalty_weight", 0.05)) * float(len(move_actions))
    )
    container_reward = float(team_reward) + container_shaping

    return float(cloud_reward), float(container_reward)


def _build_service_dependency_map(context) -> dict[str, tuple[set[str], set[str], bool]]:
    """Build a map of service_id -> (predecessor_service_ids, successor_service_ids, is_entry).

    Predecessors are services from the previous stage in any job type.
    Entry services appear in the first stage of at least one job type.
    """
    predecessors: dict[str, set[str]] = {}
    successors: dict[str, set[str]] = {}
    entry_services: set[str] = set()

    for job_type in getattr(context.runtime.scene, "job_types", ()):
        stages = job_type.stage_service_ids() if hasattr(job_type, "stage_service_ids") else ()
        for stage_index, stage_svc_ids in enumerate(stages):
            for svc_id in stage_svc_ids:
                predecessors.setdefault(svc_id, set())
                successors.setdefault(svc_id, set())
                if stage_index == 0:
                    entry_services.add(svc_id)
                if stage_index > 0:
                    for prev_svc_id in stages[stage_index - 1]:
                        predecessors[svc_id].add(prev_svc_id)
                        successors.setdefault(prev_svc_id, set()).add(svc_id)

    result: dict[str, tuple[set[str], set[str], bool]] = {}
    all_services = set(predecessors) | set(successors) | entry_services
    for svc_id in all_services:
        result[svc_id] = (
            predecessors.get(svc_id, set()),
            successors.get(svc_id, set()),
            svc_id in entry_services,
        )
    return result


def _predecessor_density_on_node(
    service_id: str,
    node_id: int,
    dep_map: dict[str, tuple[set[str], set[str], bool]],
    snapshot,
) -> float:
    entry = dep_map.get(service_id)
    if entry is None:
        return 0.0
    pred_svc_ids = entry[0]
    if not pred_svc_ids:
        return 0.0
    total_pred_instances = 0
    on_node_instances = 0
    for inst_obs in snapshot.instances.values():
        if inst_obs.service_id in pred_svc_ids:
            total_pred_instances += 1
            if inst_obs.node_id == node_id:
                on_node_instances += 1
    return float(on_node_instances) / max(float(total_pred_instances), 1.0)


def _build_migration_actor_obs_batch(
    *,
    snapshot,
    context,
    state_node_resources,
    state_node_container_counts,
    timeout_virtual_queue: float,
    response_time_virtual_queue: float,
    timeout_excess: float,
    response_time_excess: float,
    top_k: int = 8,
) -> tuple[dict[int, tuple[float, ...]], dict[int, tuple[int, ...]]]:
    """Build compact top-K migration observations with dependency awareness.

    Returns (observations, candidate_maps) where candidate_maps[instance_id]
    is a tuple of node_ids corresponding to action indices 0..K-1.
    """
    observations: dict[int, tuple[float, ...]] = {}
    candidate_maps: dict[int, tuple[int, ...]] = {}
    service_by_id = {service.service_id: service for service in context.runtime.scene.services}
    num_nodes = len(context.runtime.edge_nodes)
    dep_map = _build_service_dependency_map(context)

    for instance_id, instance_observation in snapshot.instances.items():
        service = service_by_id.get(instance_observation.service_id)
        source_resources = state_node_resources.get(instance_observation.node_id, {})
        svc_id = str(instance_observation.service_id)
        dep_entry = dep_map.get(svc_id)
        is_entry = dep_entry[2] if dep_entry else True

        scored_candidates: list[tuple[float, int, object, float, float, float, float, float]] = []
        for node in context.runtime.edge_nodes:
            if node.node_id == instance_observation.node_id:
                continue
            node_observation = snapshot.nodes.get(node.node_id)
            headroom = float(node_observation.headroom if node_observation is not None else 0.0)
            if headroom <= 0.0:
                continue
            user_density = float(node_observation.local_user_density if node_observation is not None else 0.0)
            max_containers = max(float(state_node_resources.get(node.node_id, {}).get("max_containers", 1.0)), 1.0)
            container_norm = float(state_node_container_counts.get(node.node_id, 0)) / max_containers
            cached_ratio = float(_compute_cached_layer_ratio(service, node)) if service is not None else 0.0
            pred_density = _predecessor_density_on_node(svc_id, node.node_id, dep_map, snapshot)
            dep_score = user_density if is_entry else pred_density
            score = 0.20 * headroom + 0.30 * dep_score + 0.20 * user_density + 0.15 * cached_ratio - 0.15 * container_norm
            scored_candidates.append((score, node.node_id, node, container_norm, headroom, user_density, cached_ratio, pred_density))

        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        selected = scored_candidates[:top_k]

        src_pred_density = _predecessor_density_on_node(svc_id, instance_observation.node_id, dep_map, snapshot)

        features: list[float] = [
            float(instance_observation.queue_length),
            float(instance_observation.active_requests),
            float(source_resources.get("cpu_util", 0.0)),
            float(source_resources.get("mem_util", 0.0)),
            float(timeout_virtual_queue),
            float(response_time_virtual_queue),
            float(max(timeout_excess, 0.0)),
            float(max(response_time_excess, 0.0)),
            float(snapshot.recent_cross_node_ratio),
            float(is_entry),
            float(src_pred_density),
        ]

        source_node = next((n for n in context.runtime.edge_nodes if n.node_id == instance_observation.node_id), None)
        src_max_containers = max(float(state_node_resources.get(instance_observation.node_id, {}).get("max_containers", 1.0)), 1.0)
        src_container_norm = float(state_node_container_counts.get(instance_observation.node_id, 0)) / src_max_containers
        src_obs = snapshot.nodes.get(instance_observation.node_id)
        src_headroom = float(src_obs.headroom if src_obs is not None else 0.0)
        src_cached = float(_compute_cached_layer_ratio(service, source_node)) if service is not None and source_node is not None else 0.0
        features.extend([src_container_norm, src_headroom, src_cached, 1.0])

        candidate_node_ids: list[int] = []
        for i in range(top_k):
            if i < len(selected):
                _score, node_id, _node, c_norm, hroom, u_dens, c_ratio, p_dens = selected[i]
                features.extend([
                    float(node_id) / max(float(num_nodes), 1.0),
                    c_norm, hroom, u_dens, c_ratio, p_dens,
                ])
                candidate_node_ids.append(int(node_id))
            else:
                features.extend([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                candidate_node_ids.append(-1)

        observations[int(instance_id)] = tuple(features)
        candidate_maps[int(instance_id)] = tuple(candidate_node_ids)

    return observations, candidate_maps


def _build_global_critic_state(
    *,
    snapshot,
    service_instances,
    service_loads,
    service_qos_violations,
    node_resources,
    node_container_counts,
    total_operating_cost: float,
    total_resource_time_cost: float,
    total_pull_cost: float,
    total_migration_cost: float,
    timeout_virtual_queue: float,
    response_time_virtual_queue: float,
    timeout_excess: float,
    response_time_excess: float,
) -> tuple[float, ...]:
    features: list[float] = []
    for service_id in sorted(service_instances):
        features.extend(
            [
                float(service_instances.get(service_id, 0)),
                float(service_loads.get(service_id, 0.0)),
                float(service_qos_violations.get(service_id, 0.0)),
            ]
        )
    for node_id in sorted(node_resources):
        node_resource = node_resources[node_id]
        features.extend(
            [
                float(node_container_counts.get(node_id, 0)),
                float(node_resource.get("cpu_util", 0.0)),
                float(node_resource.get("mem_util", 0.0)),
                float(node_resource.get("storage_util", 0.0)),
            ]
        )
    features.extend(
        [
            float(snapshot.backlog_pressure),
            float(snapshot.recent_timeout_rate),
            float(snapshot.recent_avg_response_time_ms),
            float(snapshot.recent_cross_node_ratio),
            float(total_operating_cost),
            float(total_resource_time_cost),
            float(total_pull_cost),
            float(total_migration_cost),
            float(timeout_virtual_queue),
            float(response_time_virtual_queue),
            float(timeout_excess),
            float(response_time_excess),
        ]
    )
    return tuple(features)


def build_runtime_state(
    snapshot,
    context,
    *,
    config,
    scene_phase: str | None = None,
    qos_virtual_queue: float = 0.0,
    timeout_virtual_queue: float | None = None,
    response_time_virtual_queue: float = 0.0,
    resource_time_cost_delta: float = 0.0,
    pull_cost_delta: float = 0.0,
    migration_cost_delta: float = 0.0,
    cost_virtual_queue: float = 0.0,
):
    temporal_pressure = Chapter4RuntimeController._compute_temporal_pressure(snapshot)
    spatial_imbalance = Chapter4RuntimeController._compute_spatial_imbalance(snapshot)
    dependency_locality = Chapter4RuntimeController._compute_dependency_locality_score(context, snapshot)
    deployment_quality = Chapter4RuntimeController._compute_deployment_quality(context, snapshot)

    service_instances = {
        service_id: int(observation.instance_count) for service_id, observation in snapshot.services.items()
    }
    service_loads = {
        service_id: float(observation.queue_length) for service_id, observation in snapshot.services.items()
    }
    service_qos_violations = {
        service_id: float(observation.recent_timeout_rate) for service_id, observation in snapshot.services.items()
    }

    node_resources = {}
    node_container_counts = {}
    for node in context.runtime.edge_nodes:
        usage = _current_node_resource_usage(context, node.node_id)
        cpu_capacity = max(float(getattr(node.definition, "cpu_capacity_units", 0) or 0), 0.0)
        memory_capacity = max(float(getattr(node.definition, "memory_capacity_mb", 0) or 0), 0.0)
        storage_capacity = max(float(getattr(node.definition, "storage_capacity_mb", 0) or 0), 0.0)
        node_resources[node.node_id] = {
            "cpu_avail": max(0.0, cpu_capacity - usage["cpu"]) if cpu_capacity > 0 else 0.0,
            "cpu_util": (usage["cpu"] / cpu_capacity) if cpu_capacity > 0 else 0.0,
            "mem_avail": max(0.0, memory_capacity - usage["memory"]) if memory_capacity > 0 else 0.0,
            "mem_util": (usage["memory"] / memory_capacity) if memory_capacity > 0 else 0.0,
            "storage_avail": max(0.0, storage_capacity - usage["storage"]) if storage_capacity > 0 else 0.0,
            "storage_util": (usage["storage"] / storage_capacity) if storage_capacity > 0 else 0.0,
            "max_containers": float(getattr(node.definition, "max_containers", 0) or 0.0),
        }
        node_container_counts[node.node_id] = int(snapshot.nodes.get(node.node_id).instance_count if node.node_id in snapshot.nodes else len(node.instances))

    scaling_candidate_count = 0
    scaling_pull_times: list[float] = []
    scaling_missing_mbs: list[float] = []
    migration_candidate_count = 0
    filtered_migration_candidate_count = 0
    for service in context.runtime.scene.services:
        hosting_nodes = {
            observation.node_id
            for observation in snapshot.instances.values()
            if observation.service_id == service.service_id
        }
        for node in context.runtime.edge_nodes:
            if node.node_id in hosting_nodes:
                continue
            node_observation = snapshot.nodes.get(node.node_id)
            if node_observation is None or node_observation.headroom <= 0.0:
                continue
            scaling_candidate_count += 1
            missing_mb, pull_time_ms = _estimate_pull_time_ms(service, node, context)
            scaling_missing_mbs.append(missing_mb)
            scaling_pull_times.append(pull_time_ms)

    for instance_observation in snapshot.instances.values():
        for node in context.runtime.edge_nodes:
            if node.node_id == instance_observation.node_id:
                continue
            migration_candidate_count += 1
            node_observation = snapshot.nodes.get(node.node_id)
            if node_observation is not None and node_observation.headroom > 0.0:
                filtered_migration_candidate_count += 1

    recent_request_count = int(getattr(snapshot, "recent_request_count", 0) or 0)
    total_recent_requests = sum(int(observation.recent_requests) for observation in snapshot.services.values())
    total_recent_timeouts = sum(int(observation.recent_timeouts) for observation in snapshot.services.values())
    aggregate_timeout_rate = (
        float(total_recent_timeouts) / float(total_recent_requests) if total_recent_requests > 0 else 0.0
    )
    snapshot_timeout_rate = float(getattr(snapshot, "recent_timeout_rate", 0.0) or 0.0)
    if snapshot_timeout_rate > 0.0 or total_recent_requests <= 0:
        recent_timeout_rate = snapshot_timeout_rate
    else:
        recent_timeout_rate = aggregate_timeout_rate
    response_target_ms = max(float(getattr(config, "response_time_target_ms", 250.0) or 250.0), 1.0)
    response_time_excess = max(
        0.0,
        (float(snapshot.recent_avg_response_time_ms) - response_target_ms) / response_target_ms,
    )
    timeout_excess = float(recent_timeout_rate - float(getattr(config, "qos_target_timeout_rate", 0.08)))
    resolved_timeout_queue = float(qos_virtual_queue if timeout_virtual_queue is None else timeout_virtual_queue)
    total_resource_time_cost = float(getattr(context.deployment_accounting, "resource_time_cost", 0.0))
    total_pull_cost = float(context.deployment_accounting.image_pull_cost)
    total_migration_cost = float(getattr(context.deployment_accounting, "migration_cost_total", 0.0))
    total_operating_cost = total_resource_time_cost + total_pull_cost + total_migration_cost
    cloud_actor_obs = _build_cloud_actor_obs(
        snapshot=snapshot,
        context=context,
        config=config,
        service_instances=service_instances,
        service_loads=service_loads,
        service_qos_violations=service_qos_violations,
        total_operating_cost=total_operating_cost,
        timeout_virtual_queue=resolved_timeout_queue,
        response_time_virtual_queue=float(response_time_virtual_queue),
        timeout_excess=timeout_excess,
        response_time_excess=response_time_excess,
    )
    container_top_k = int(getattr(config, "container_top_k_nodes", 8))
    migration_actor_obs_batch, migration_candidate_map = _build_migration_actor_obs_batch(
        snapshot=snapshot,
        context=context,
        state_node_resources=node_resources,
        state_node_container_counts=node_container_counts,
        timeout_virtual_queue=resolved_timeout_queue,
        response_time_virtual_queue=float(response_time_virtual_queue),
        timeout_excess=timeout_excess,
        response_time_excess=response_time_excess,
        top_k=container_top_k,
    )
    global_critic_state = _build_global_critic_state(
        snapshot=snapshot,
        service_instances=service_instances,
        service_loads=service_loads,
        service_qos_violations=service_qos_violations,
        node_resources=node_resources,
        node_container_counts=node_container_counts,
        total_operating_cost=total_operating_cost,
        total_resource_time_cost=total_resource_time_cost,
        total_pull_cost=total_pull_cost,
        total_migration_cost=total_migration_cost,
        timeout_virtual_queue=resolved_timeout_queue,
        response_time_virtual_queue=float(response_time_virtual_queue),
        timeout_excess=timeout_excess,
        response_time_excess=response_time_excess,
    )

    return Chapter4RuntimeState(
        snapshot=snapshot,
        temporal_pressure=temporal_pressure,
        spatial_imbalance=spatial_imbalance,
        deployment_quality=deployment_quality,
        scene_phase=scene_phase or "burst_off_hotspot_0",
        service_instances=service_instances,
        service_loads=service_loads,
        service_qos_violations=service_qos_violations,
        node_resources=node_resources,
        node_container_counts=node_container_counts,
        total_cost=float(len(getattr(context.runtime, "containers", ()))),
        global_qos_satisfaction=max(0.0, 1.0 - recent_timeout_rate),
        effective_response_time_ms=float(snapshot.recent_avg_response_time_ms),
        pending_rate=float(snapshot.backlog_pressure),
        cross_node_call_ratio=float(snapshot.recent_cross_node_ratio),
        dependency_locality_score=dependency_locality,
        hotspot_displacement_score=spatial_imbalance,
        avg_missing_layer_mb=(
            sum(scaling_missing_mbs) / float(len(scaling_missing_mbs)) if scaling_missing_mbs else 0.0
        ),
        avg_pull_time_ms=(
            sum(scaling_pull_times) / float(len(scaling_pull_times)) if scaling_pull_times else 0.0
        ),
        candidate_pull_time_ms=max(scaling_pull_times, default=0.0),
        scaling_candidate_count=scaling_candidate_count,
        migration_candidate_count=migration_candidate_count,
        filtered_migration_candidate_count=filtered_migration_candidate_count,
        qos_virtual_queue=resolved_timeout_queue,
        qos_excess=timeout_excess,
        timeout_virtual_queue=resolved_timeout_queue,
        response_time_virtual_queue=float(response_time_virtual_queue),
        timeout_excess=timeout_excess,
        response_time_excess=response_time_excess,
        resource_time_cost_delta=float(resource_time_cost_delta),
        pull_cost_delta=float(pull_cost_delta),
        migration_cost_delta=float(migration_cost_delta),
        total_resource_time_cost=total_resource_time_cost,
        total_pull_cost=total_pull_cost,
        total_migration_cost=total_migration_cost,
        total_operating_cost=total_operating_cost,
        cost_virtual_queue=float(cost_virtual_queue),
        cloud_actor_obs=cloud_actor_obs,
        migration_actor_obs_batch=migration_actor_obs_batch,
        migration_candidate_map=migration_candidate_map,
        global_critic_state=global_critic_state,
    )


@dataclass(frozen=True, slots=True)
class Chapter4RuntimeState:
    snapshot: object
    temporal_pressure: float
    spatial_imbalance: float
    deployment_quality: float
    scene_phase: str
    service_instances: dict[str, int] = field(default_factory=dict)
    service_loads: dict[str, float] = field(default_factory=dict)
    service_qos_violations: dict[str, float] = field(default_factory=dict)
    node_resources: dict[int, dict[str, float]] = field(default_factory=dict)
    node_container_counts: dict[int, int] = field(default_factory=dict)
    total_cost: float = 0.0
    global_qos_satisfaction: float = 1.0
    effective_response_time_ms: float = 0.0
    pending_rate: float = 0.0
    cross_node_call_ratio: float = 0.0
    dependency_locality_score: float = 0.0
    hotspot_displacement_score: float = 0.0
    avg_missing_layer_mb: float = 0.0
    avg_pull_time_ms: float = 0.0
    candidate_pull_time_ms: float = 0.0
    scaling_candidate_count: int = 0
    migration_candidate_count: int = 0
    filtered_migration_candidate_count: int = 0
    qos_virtual_queue: float = 0.0
    qos_excess: float = 0.0
    timeout_virtual_queue: float = 0.0
    response_time_virtual_queue: float = 0.0
    timeout_excess: float = 0.0
    response_time_excess: float = 0.0
    resource_time_cost_delta: float = 0.0
    pull_cost_delta: float = 0.0
    migration_cost_delta: float = 0.0
    total_resource_time_cost: float = 0.0
    total_pull_cost: float = 0.0
    total_migration_cost: float = 0.0
    total_operating_cost: float = 0.0
    cost_virtual_queue: float = 0.0
    cloud_actor_obs: tuple[float, ...] = field(default_factory=tuple)
    migration_actor_obs_batch: dict[int, tuple[float, ...]] = field(default_factory=dict)
    migration_candidate_map: dict[int, tuple[int, ...]] = field(default_factory=dict)
    global_critic_state: tuple[float, ...] = field(default_factory=tuple)


class Chapter4RuntimeController:
    _QUEUE_CARRY_DECAY = 0.5

    def __init__(self, *, config, policy, training_enabled: bool = True):
        self.config = config
        self.policy = policy
        self.training_enabled = bool(training_enabled)
        self.tick_interval_ms = int(config.runtime_control_interval_ms)
        self._tick_count = 0
        self._temporal_pressure_sum = 0.0
        self._spatial_imbalance_sum = 0.0
        self._deployment_quality_sum = 0.0
        carried = getattr(policy, "_carried_virtual_queues", None)
        if carried and training_enabled:
            self._timeout_virtual_queue = float(carried.get("timeout", 0.0))
            self._response_time_virtual_queue = float(carried.get("response", 0.0))
            self._cost_virtual_queue = float(carried.get("cost", 0.0))
        else:
            self._timeout_virtual_queue = 0.0
            self._response_time_virtual_queue = 0.0
            self._cost_virtual_queue = 0.0
        self._qos_virtual_queue_sum = 0.0
        self._qos_virtual_queue_max = 0.0
        self._response_virtual_queue_sum = 0.0
        self._response_virtual_queue_max = 0.0
        self._last_resource_time_cost = 0.0
        self._last_pull_cost = 0.0
        self._last_migration_cost = 0.0
        self._pending_steps: deque[dict[str, object]] = deque()
        self._training_metrics: dict[str, list[float]] = {}

    def on_tick(self, context) -> None:
        now_ms = float(context.simpy_env.now)
        self.apply_scene_dynamics(context, now_ms=now_ms)
        context.deployment_accounting.sync_resource_time(now_ms)
        snapshot = context.telemetry.build_snapshot(context)
        resource_time_cost_delta, pull_cost_delta, migration_cost_delta = self._cost_deltas(context)
        timeout_excess = float(snapshot.recent_timeout_rate) - float(getattr(self.config, "qos_target_timeout_rate", 0.08))
        response_excess = (
            (float(snapshot.recent_avg_response_time_ms) - float(getattr(self.config, "response_time_target_ms", 250.0)))
            / max(float(getattr(self.config, "response_time_target_ms", 250.0)), 1.0)
        )
        timeout_queue_cap = float(getattr(self.config, "timeout_queue_cap", 5.0))
        response_queue_cap = float(getattr(self.config, "response_queue_cap", 3.0))
        self._timeout_virtual_queue = min(timeout_queue_cap, max(0.0, self._timeout_virtual_queue + timeout_excess))
        self._response_time_virtual_queue = min(response_queue_cap, max(0.0, self._response_time_virtual_queue + response_excess))
        num_services = max(len(context.runtime.scene.services), 1)
        cost_scale = max(float(num_services) * 10.0, 1.0)
        norm_total_cost_delta = (resource_time_cost_delta + pull_cost_delta + migration_cost_delta) / cost_scale
        cost_budget_per_tick = float(getattr(self.config, "cost_budget_per_tick", 0.5))
        cost_queue_cap = float(getattr(self.config, "cost_queue_cap", 3.0))
        cost_excess = norm_total_cost_delta - cost_budget_per_tick
        self._cost_virtual_queue = min(cost_queue_cap, max(0.0, self._cost_virtual_queue + cost_excess))
        state = build_runtime_state(
            snapshot,
            context,
            config=self.config,
            scene_phase=self._scene_phase(now_ms),
            qos_virtual_queue=self._timeout_virtual_queue,
            timeout_virtual_queue=self._timeout_virtual_queue,
            response_time_virtual_queue=self._response_time_virtual_queue,
            resource_time_cost_delta=resource_time_cost_delta,
            pull_cost_delta=pull_cost_delta,
            migration_cost_delta=migration_cost_delta,
            cost_virtual_queue=self._cost_virtual_queue,
        )
        self._advance_pending_steps(context, current_state=state, done=False)
        candidate_actions = tuple(self.policy.decide(state, context))
        feedback = context.reconfiguration.execute_batch(candidate_actions)
        context.last_reconfiguration_feedback = feedback
        if self.training_enabled:
            self._pending_steps.append(
                {
                    "state": state,
                    "actions": tuple(feedback.successful_actions),
                    "feedback": feedback,
                    "window_states": [],
                }
            )
        self._record_diagnostics(context, state)

    def on_episode_end(self, context, metrics) -> None:
        _ = metrics
        context.deployment_accounting.sync_resource_time(float(context.simpy_env.now))
        snapshot = context.telemetry.build_snapshot(context)
        resource_time_cost_delta, pull_cost_delta, migration_cost_delta = self._cost_deltas(context)
        timeout_excess = float(snapshot.recent_timeout_rate) - float(getattr(self.config, "qos_target_timeout_rate", 0.08))
        response_excess = (
            (float(snapshot.recent_avg_response_time_ms) - float(getattr(self.config, "response_time_target_ms", 250.0)))
            / max(float(getattr(self.config, "response_time_target_ms", 250.0)), 1.0)
        )
        timeout_queue_cap = float(getattr(self.config, "timeout_queue_cap", 5.0))
        response_queue_cap = float(getattr(self.config, "response_queue_cap", 3.0))
        self._timeout_virtual_queue = min(timeout_queue_cap, max(0.0, self._timeout_virtual_queue + timeout_excess))
        self._response_time_virtual_queue = min(response_queue_cap, max(0.0, self._response_time_virtual_queue + response_excess))
        state = build_runtime_state(
            snapshot,
            context,
            config=self.config,
            scene_phase=self._scene_phase(float(context.simpy_env.now)),
            qos_virtual_queue=self._timeout_virtual_queue,
            timeout_virtual_queue=self._timeout_virtual_queue,
            response_time_virtual_queue=self._response_time_virtual_queue,
            resource_time_cost_delta=resource_time_cost_delta,
            pull_cost_delta=pull_cost_delta,
            migration_cost_delta=migration_cost_delta,
            cost_virtual_queue=self._cost_virtual_queue,
        )
        self._advance_pending_steps(context, current_state=state, done=True)
        if self.training_enabled:
            decay = self._QUEUE_CARRY_DECAY
            self.policy._carried_virtual_queues = {
                "timeout": self._timeout_virtual_queue * decay,
                "response": self._response_time_virtual_queue * decay,
                "cost": self._cost_virtual_queue * decay,
            }
        if hasattr(self.policy, "finalize_episode"):
            self.policy.finalize_episode(state, context=context)
        if hasattr(self.policy, "reset"):
            self.policy.reset()

    def apply_scene_dynamics(self, context, *, now_ms: float) -> None:
        if self.config.scenario_profile not in {"coupled", "space_dominant"}:
            return
        pull_ratio = min(max(float(self.config.hotspot_pull_strength), 0.0), 1.0) * 0.2
        if pull_ratio <= 0.0:
            return
        for runtime_user in getattr(context.runtime, "users", ()):
            anchor_x, anchor_y = self._hotspot_anchor(runtime_user.user_id % max(self.config.hotspot_group_count, 1), now_ms)
            new_x = int(round((1.0 - pull_ratio) * runtime_user.coordinate.x + pull_ratio * anchor_x))
            new_y = int(round((1.0 - pull_ratio) * runtime_user.coordinate.y + pull_ratio * anchor_y))
            runtime_user.coordinate = type(runtime_user.coordinate)(x=new_x, y=new_y)
            closest = min(
                context.runtime.scene.edge_nodes,
                key=lambda node: runtime_user.coordinate.distance_to(node.coordinate),
            )
            runtime_user.current_node_id = closest.node_id

    def _scene_phase(self, now_ms: float) -> str:
        burst_period = max(float(self.config.burst_period_ms), 1.0)
        burst_on = (now_ms % burst_period) < burst_period * float(self.config.burst_duty_cycle)
        hotspot_index = int(now_ms // max(float(self.config.hotspot_rotation_period_ms), 1.0)) % max(
            int(self.config.hotspot_group_count),
            1,
        )
        return f"{'burst_on' if burst_on else 'burst_off'}_hotspot_{hotspot_index}"

    def _hotspot_anchor(self, cohort_id: int, now_ms: float) -> tuple[float, float]:
        centers = (
            (200.0, 250.0),
            (750.0, 250.0),
            (300.0, 750.0),
            (800.0, 700.0),
        )
        phase = int(now_ms // max(float(self.config.hotspot_rotation_period_ms), 1.0))
        return centers[(int(cohort_id) + phase) % len(centers)]

    @staticmethod
    def _compute_temporal_pressure(snapshot) -> float:
        service_instances = sum(observation.instance_count for observation in snapshot.services.values())
        if service_instances <= 0:
            return 0.0
        pressure = (snapshot.total_queue_length + snapshot.total_active_requests) / float(max(service_instances * 10, 1))
        return float(min(max(pressure, 0.0), 1.0))

    @staticmethod
    def _compute_spatial_imbalance(snapshot) -> float:
        total_users = max(sum(observation.user_count for observation in snapshot.nodes.values()), 1)
        total_instances = max(sum(observation.instance_count for observation in snapshot.nodes.values()), 1)
        mismatch = 0.0
        for node_observation in snapshot.nodes.values():
            user_share = float(node_observation.user_count) / float(total_users)
            instance_share = float(node_observation.instance_count) / float(total_instances)
            mismatch += abs(user_share - instance_share)
        return float(min(max(0.25 * mismatch + 0.5 * snapshot.recent_cross_node_ratio, 0.0), 1.0))

    @staticmethod
    def _compute_dependency_locality_score(context, snapshot) -> float:
        service_nodes: dict[str, tuple[int, ...]] = {
            service_id: tuple(
                observation.node_id
                for observation in snapshot.instances.values()
                if observation.service_id == service_id
            )
            for service_id in snapshot.services
        }

        dependency_scores = []
        for job_type in getattr(context.runtime.scene, "job_types", ()):
            if not job_type.stage_task_ids:
                continue
            for stage_index in range(len(job_type.stage_task_ids) - 1):
                source_services = [
                    job_type.task_by_id(task_id).service_id for task_id in job_type.stage_task_ids[stage_index]
                ]
                target_services = [
                    job_type.task_by_id(task_id).service_id for task_id in job_type.stage_task_ids[stage_index + 1]
                ]
                for source_service in source_services:
                    for target_service in target_services:
                        source_nodes = service_nodes.get(source_service, tuple())
                        target_nodes = service_nodes.get(target_service, tuple())
                        if not source_nodes or not target_nodes:
                            continue
                        best_hops = min(
                            context.runtime.shortest_hops(source_node_id, target_node_id)
                            for source_node_id in source_nodes
                            for target_node_id in target_nodes
                        )
                        dependency_scores.append(1.0 / float(1 + best_hops))
        return float(sum(dependency_scores) / len(dependency_scores)) if dependency_scores else 0.0

    @classmethod
    def _compute_deployment_quality(cls, context, snapshot) -> float:
        service_nodes: dict[str, tuple[int, ...]] = {
            service_id: tuple(
                observation.node_id
                for observation in snapshot.instances.values()
                if observation.service_id == service_id
            )
            for service_id in snapshot.services
        }
        entry_services = []
        for job_type in getattr(context.runtime.scene, "job_types", ()):
            if not job_type.stage_task_ids:
                continue
            first_stage = job_type.stage_task_ids[0]
            for task_id in first_stage:
                entry_services.append(job_type.task_by_id(task_id).service_id)
        entry_scores = []
        for service_id in entry_services:
            for node_id in service_nodes.get(service_id, tuple()):
                node_observation = snapshot.nodes.get(node_id)
                if node_observation is not None:
                    entry_scores.append(float(node_observation.local_user_density))

        entry_score = sum(entry_scores) / len(entry_scores) if entry_scores else 0.0
        dependency_score = cls._compute_dependency_locality_score(context, snapshot) or entry_score
        return float(min(max(0.4 * entry_score + 0.6 * dependency_score, 0.0), 1.0))

    def training_diagnostics(self, reset: bool = False) -> dict[str, float | int | None]:
        if not self.training_enabled:
            return {}
        diagnostics = summarize_metrics(self._training_metrics)
        if reset:
            self._training_metrics.clear()
        return diagnostics

    def _transition_reward_components(
        self,
        *,
        state: Chapter4RuntimeState,
        next_state: Chapter4RuntimeState,
        window_states: list[Chapter4RuntimeState],
    ) -> dict[str, float]:
        """Lyapunov drift-plus-penalty reward.

        r(t) = -[ V * cost(t) + Q_timeout(t) * g_timeout(t) + Q_response(t) * g_response(t) ]

        V trades off long-run cost vs constraint tightness.  Virtual queues
        Q_timeout and Q_response are maintained by the controller and grow when
        constraints are violated, automatically increasing the weight on the
        corresponding penalty term.
        """
        if not window_states:
            window_states = [next_state]

        V = float(getattr(self.config, "lyapunov_v", 2.0))

        timeout_excess = sum(float(step.timeout_excess) for step in window_states) / float(len(window_states))
        response_excess = sum(float(step.response_time_excess) for step in window_states) / float(len(window_states))
        resource_delta = sum(float(step.resource_time_cost_delta) for step in window_states)
        pull_delta = sum(float(step.pull_cost_delta) for step in window_states)
        migration_delta = sum(float(step.migration_cost_delta) for step in window_states)

        num_services = max(len(state.service_instances), 1)
        cost_scale = max(float(num_services) * 10.0, 1.0)
        norm_cost = (
            float(getattr(self.config, "resource_time_cost_weight", 1.0)) * resource_delta
            + float(getattr(self.config, "pull_cost_weight", 1.0)) * pull_delta
            + float(getattr(self.config, "migration_cost_weight", 1.0)) * migration_delta
        ) / cost_scale

        Q_timeout = float(state.timeout_virtual_queue)
        Q_response = float(state.response_time_virtual_queue)
        Q_cost = float(getattr(state, "cost_virtual_queue", 0.0))

        cost_term = V * norm_cost
        cost_queue_term = Q_cost * max(norm_cost, 0.0)
        timeout_term = Q_timeout * max(timeout_excess, 0.0)
        response_term = Q_response * max(response_excess, 0.0)
        qos_bonus = -min(timeout_excess, 0.0) * 1.0 - min(response_excess, 0.0) * 1.0

        reward = -(cost_term + cost_queue_term + timeout_term + response_term) + qos_bonus

        clip = float(getattr(self.config, "reward_clip", 0.0) or 0.0)
        if clip > 0.0:
            reward = max(-clip, min(clip, reward))
        return {
            "team_reward": float(reward),
            "lyapunov_V": V,
            "Q_timeout": Q_timeout,
            "Q_response": Q_response,
            "cost_term": float(cost_term),
            "cost_queue_term": float(cost_queue_term),
            "timeout_term": float(timeout_term),
            "response_term": float(response_term),
            "timeout_excess": float(timeout_excess),
            "response_excess": float(response_excess),
            "resource_delta": float(resource_delta),
            "pull_delta": float(pull_delta),
            "migration_delta": float(migration_delta),
        }

    def _advance_pending_steps(self, context, *, current_state: Chapter4RuntimeState, done: bool) -> None:
        if not self.training_enabled:
            if done:
                self._pending_steps.clear()
            return
        if not hasattr(self.policy, "update"):
            return
        completed: list[dict[str, object]] = []
        reward_window = max(1, int(getattr(self.config, "reward_window_steps", 3)))
        for step in self._pending_steps:
            step["window_states"].append(current_state)
        while self._pending_steps and (done or len(self._pending_steps[0]["window_states"]) >= reward_window):
            completed.append(self._pending_steps.popleft())
        for index, step in enumerate(completed):
            next_state = step["window_states"][-1] if step["window_states"] else current_state
            context.last_reconfiguration_feedback = step["feedback"]
            reward_components = self._transition_reward_components(
                state=step["state"],
                next_state=next_state,
                window_states=step["window_states"],
            )
            for metric_name, metric_value in reward_components.items():
                record_metric(self._training_metrics, metric_name, metric_value)
            scale_actions = tuple(
                action for action in step["actions"]
                if getattr(action, "action_type", None) in (ReconfigurationActionType.SCALE_UP, ReconfigurationActionType.SCALE_DOWN)
            )
            move_actions = tuple(
                action for action in step["actions"]
                if getattr(action, "action_type", None) == ReconfigurationActionType.MOVE
            )
            cloud_reward, container_reward = compute_role_rewards(
                state=step["state"],
                next_state=next_state,
                config=self.config,
                team_reward=float(reward_components["team_reward"]),
                scale_actions=scale_actions,
                move_actions=move_actions,
            )
            reward_payload = dict(reward_components)
            reward_payload["cloud_reward"] = float(cloud_reward)
            reward_payload["container_reward"] = float(container_reward)
            reward_payload["per_service_rewards"] = {
                service_id: compute_per_service_reward(
                    service_id=service_id,
                    state=step["state"],
                    next_state=next_state,
                    config=self.config,
                )
                for service_id in getattr(step["state"], "service_instances", {})
            }
            executed_instance_ids = {
                int(action.instance_id)
                for action in move_actions
                if getattr(action, "instance_id", None) is not None
            }
            reward_payload["per_instance_rewards"] = {
                int(instance_id): compute_per_instance_reward(
                    instance_id=int(instance_id),
                    state=step["state"],
                    next_state=next_state,
                    config=self.config,
                    action_executed=int(instance_id) in executed_instance_ids,
                )
                for instance_id in getattr(step["state"].snapshot, "instances", {})
            }
            self.policy.update(
                step["state"],
                step["actions"],
                reward_payload,
                next_state,
                done and index == len(completed) - 1 and not self._pending_steps,
                context=context,
            )

    def _record_diagnostics(self, context, state: Chapter4RuntimeState) -> None:
        self._tick_count += 1
        self._temporal_pressure_sum += float(state.temporal_pressure)
        self._spatial_imbalance_sum += float(state.spatial_imbalance)
        self._deployment_quality_sum += float(state.deployment_quality)
        self._qos_virtual_queue_sum += float(state.timeout_virtual_queue)
        self._qos_virtual_queue_max = max(self._qos_virtual_queue_max, float(state.timeout_virtual_queue))
        self._response_virtual_queue_sum += float(state.response_time_virtual_queue)
        self._response_virtual_queue_max = max(self._response_virtual_queue_max, float(state.response_time_virtual_queue))
        context.runtime_diagnostics.setdefault("scale_up_count", 0)
        context.runtime_diagnostics.setdefault("scale_down_count", 0)
        context.runtime_diagnostics.setdefault("migration_count", 0)
        context.runtime_diagnostics.setdefault("estimated_reconfiguration_cost", 0.0)
        context.runtime_diagnostics["scene_phase"] = state.scene_phase
        context.runtime_diagnostics["temporal_pressure"] = float(state.temporal_pressure)
        context.runtime_diagnostics["spatial_imbalance"] = float(state.spatial_imbalance)
        context.runtime_diagnostics["deployment_quality"] = float(state.deployment_quality)
        context.runtime_diagnostics["effective_response_time_ms"] = float(state.effective_response_time_ms)
        context.runtime_diagnostics["pending_rate"] = float(state.pending_rate)
        context.runtime_diagnostics["cross_node_call_ratio"] = float(state.cross_node_call_ratio)
        context.runtime_diagnostics["temporal_pressure_mean"] = self._temporal_pressure_sum / float(self._tick_count)
        context.runtime_diagnostics["spatial_imbalance_mean"] = self._spatial_imbalance_sum / float(self._tick_count)
        context.runtime_diagnostics["deployment_quality_mean"] = self._deployment_quality_sum / float(self._tick_count)
        context.runtime_diagnostics["qos_feasible"] = float(
            state.snapshot.recent_timeout_rate <= float(getattr(self.config, "qos_target_timeout_rate", 0.08))
        )
        context.runtime_diagnostics["lyapunov_queue_mean"] = self._qos_virtual_queue_sum / float(self._tick_count)
        context.runtime_diagnostics["lyapunov_queue_max"] = float(self._qos_virtual_queue_max)
        context.runtime_diagnostics["response_virtual_queue_mean"] = self._response_virtual_queue_sum / float(self._tick_count)
        context.runtime_diagnostics["response_virtual_queue_max"] = float(self._response_virtual_queue_max)

    def _cost_deltas(self, context) -> tuple[float, float, float]:
        current_resource_time_cost = float(getattr(context.deployment_accounting, "resource_time_cost", 0.0))
        current_pull_cost = float(context.deployment_accounting.image_pull_cost)
        current_migration_cost = float(getattr(context.deployment_accounting, "migration_cost_total", 0.0))
        resource_delta = current_resource_time_cost - self._last_resource_time_cost
        pull_delta = current_pull_cost - self._last_pull_cost
        migration_delta = current_migration_cost - self._last_migration_cost
        self._last_resource_time_cost = current_resource_time_cost
        self._last_pull_cost = current_pull_cost
        self._last_migration_cost = current_migration_cost
        return resource_delta, pull_delta, migration_delta

    def _select_lyapunov_actions(self, state: Chapter4RuntimeState, actions, context):
        _ = state
        _ = context
        return tuple(actions)

    def _lyapunov_score(self, action, state: Chapter4RuntimeState, context) -> float:
        service = next(
            (candidate for candidate in context.runtime.scene.services if candidate.service_id == action.service_id),
            None,
        )
        if service is None:
            return float("inf")
        interval_seconds = max(float(self.tick_interval_ms) / 1000.0, 0.001)
        resource_footprint = float(service.cpu_units) + float(service.memory_mb) / 1000.0 + float(service.storage_mb) / 1000.0
        normalized_response_time = float(state.effective_response_time_ms) / max(
            100.0,
            float(getattr(self.config, "scale_up_queue_threshold", 18.0)) * 10.0,
        )
        queue_pressure = max(float(state.qos_virtual_queue), 0.0) + max(float(state.qos_excess), 0.0) + float(state.pending_rate)
        if action.action_type == ReconfigurationActionType.SCALE_UP:
            target_node = next(
                (candidate for candidate in context.runtime.edge_nodes if candidate.node_id == action.target_node_id),
                None,
            )
            _missing_mb, pull_time_ms = _estimate_pull_time_ms(service, target_node, context) if target_node is not None else (0.0, 0.0)
            penalty = (
                float(getattr(self.config, "resource_time_cost_weight", 1.0)) * resource_footprint * interval_seconds
                + float(getattr(self.config, "pull_cost_weight", 1.0)) * float(pull_time_ms)
                + float(getattr(self.config, "response_time_weight", 0.05)) * normalized_response_time
            )
            benefit = queue_pressure + float(state.service_qos_violations.get(action.service_id, 0.0))
            return float(getattr(self.config, "lyapunov_v", 1.0)) * penalty - (1.0 + float(state.qos_virtual_queue)) * benefit * 4.0
        if action.action_type == ReconfigurationActionType.SCALE_DOWN:
            instances = max(1, int(state.service_instances.get(action.service_id, 1)))
            per_instance_load = float(state.service_loads.get(action.service_id, 0.0)) / float(instances)
            available_slack = max(float(getattr(self.config, "scale_down_queue_threshold", 4.0)) - per_instance_load, 0.0)
            penalty = -float(getattr(self.config, "resource_time_cost_weight", 1.0)) * resource_footprint * interval_seconds
            risk = queue_pressure + float(state.service_qos_violations.get(action.service_id, 0.0))
            return float(getattr(self.config, "lyapunov_v", 1.0)) * penalty + risk * 2.0 - available_slack * (1.0 + float(state.qos_virtual_queue))
        target_node = next(
            (candidate for candidate in context.runtime.edge_nodes if candidate.node_id == action.target_node_id),
            None,
        )
        source_node = state.snapshot.nodes.get(action.source_node_id or -1)
        target_observation = state.snapshot.nodes.get(action.target_node_id or -1)
        _missing_mb, pull_time_ms = _estimate_pull_time_ms(service, target_node, context) if target_node is not None else (0.0, 0.0)
        locality_gain = max(
            0.0,
            float(target_observation.local_user_density if target_observation is not None else 0.0)
            - float(source_node.local_user_density if source_node is not None else 0.0),
        )
        locality_gain += max(
            0.0,
            float(target_observation.headroom if target_observation is not None else 0.0)
            - float(source_node.headroom if source_node is not None else 0.0),
        )
        penalty = (
            float(getattr(self.config, "migration_cost_weight", 1.0)) * (1.5 + float(pull_time_ms))
            + float(getattr(self.config, "pull_cost_weight", 1.0)) * float(pull_time_ms)
            + float(getattr(self.config, "response_time_weight", 0.05)) * normalized_response_time * 0.5
        )
        return float(getattr(self.config, "lyapunov_v", 1.0)) * penalty - (1.0 + float(state.qos_virtual_queue)) * (
            locality_gain + float(state.cross_node_call_ratio)
        )
