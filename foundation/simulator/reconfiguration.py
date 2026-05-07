from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import simpy

from foundation.contracts.runtime import (
    ReconfigurationAction,
    ReconfigurationActionType,
    ReconfigurationExecutionFeedback,
)
from foundation.entities import ContainerInstance


@dataclass(slots=True)
class ContainerHandle:
    instance: ContainerInstance
    resource: simpy.Resource


def _service_by_id(context, service_id: str):
    return next(service for service in context.runtime.scene.services if service.service_id == service_id)


def _node_by_id(context, node_id: int):
    return next(node for node in context.runtime.edge_nodes if node.node_id == node_id)


def _layer_catalog(context) -> dict[str, object]:
    catalog: dict[str, object] = {}
    for service in context.runtime.scene.services:
        for layer in service.image_layers:
            catalog[layer.layer_id] = layer
    return catalog


def _current_node_resource_usage(context, node_id: int) -> dict[str, float]:
    services_by_id = {service.service_id: service for service in context.runtime.scene.services}
    usage = {"cpu": 0.0, "memory": 0.0, "storage": 0.0}
    for service_id, placements in context.deployment_accounting.instance_placements.items():
        count = int(placements.get(node_id, 0))
        if count <= 0:
            continue
        service = services_by_id[service_id]
        usage["cpu"] += count * float(service.cpu_units)
        usage["memory"] += count * float(service.memory_mb)
        usage["storage"] += count * float(service.storage_mb)
    return usage


def _node_has_capacity(context, service, node) -> bool:
    if len(node.instances) >= int(node.definition.max_containers):
        return False
    usage = _current_node_resource_usage(context, node.node_id)
    limits = {
        "cpu": float(getattr(node.definition, "cpu_capacity_units", 0)),
        "memory": float(getattr(node.definition, "memory_capacity_mb", 0)),
        "storage": float(getattr(node.definition, "storage_capacity_mb", 0)),
    }
    requirements = {
        "cpu": float(service.cpu_units),
        "memory": float(service.memory_mb),
        "storage": float(service.storage_mb),
    }
    return all(limits[key] <= 0.0 or usage[key] + requirements[key] <= limits[key] for key in limits)


def _pull_service_image(service, target_node, context) -> float:
    pull_before = float(context.deployment_accounting.image_pull_cost)
    for layer in service.image_layers:
        _pull_layer_to_node(context, service_id=service.service_id, target_node=target_node, layer=layer)
    return float(context.deployment_accounting.image_pull_cost) - pull_before


def _pull_layer_to_node(context, *, service_id: str, target_node, layer) -> bool:
    if target_node.has_cached_layer(layer.layer_id):
        return True

    provider = None
    best_hops = None
    for candidate in context.runtime.edge_nodes:
        if candidate.node_id == target_node.node_id:
            continue
        if not candidate.has_cached_layer(layer.layer_id):
            continue
        path_delay = context.runtime.shortest_path_delay_ms(candidate.node_id, target_node.node_id)
        if best_hops is None or path_delay < best_hops:
            provider = candidate
            best_hops = path_delay

    if provider is None:
        pull_time_ms = 25.0 + (layer.size_bytes / 50_000_000.0)
        source = "cloud"
    else:
        pull_time_ms = 5.0 + max(1.0, float(best_hops or 1.0)) * (layer.size_bytes / 50_000_000.0)
        source = "edge"

    if not target_node.cache_layer(layer):
        return False
    context.deployment_accounting.record_pull(
        service_id=service_id,
        node_id=target_node.node_id,
        layer_id=layer.layer_id,
        source=source,
        pull_time_ms=pull_time_ms,
    )
    return True


def prewarm_node_layers(context, *, node_id: int, layer_ids: tuple[str, ...]) -> tuple[str, ...]:
    if not layer_ids:
        return tuple()
    catalog = _layer_catalog(context)
    node = _node_by_id(context, node_id)
    warmed: list[str] = []
    for layer_id in layer_ids:
        layer = catalog.get(layer_id)
        if layer is None:
            continue
        if _pull_layer_to_node(context, service_id=f"prewarm:{layer_id}", target_node=node, layer=layer):
            warmed.append(layer_id)
    return tuple(warmed)


def create_container_handle(context, *, service_id: str, node_id: int) -> ContainerHandle | None:
    service = _service_by_id(context, service_id)
    node = _node_by_id(context, node_id)
    if not _node_has_capacity(context, service, node):
        return None
    _pull_service_image(service, node, context)
    context.deployment_accounting.record_instances(
        service_id=service.service_id,
        node_id=node.node_id,
        count=1,
        cpu_units=service.cpu_units,
        memory_mb=service.memory_mb,
        storage_mb=service.storage_mb,
    )
    instance = ContainerInstance(
        instance_id=context.next_instance_id(),
        service_id=service.service_id,
        node_id=node.node_id,
    )
    handle = ContainerHandle(instance=instance, resource=simpy.Resource(context.simpy_env, capacity=1))
    node.instances.append(instance)
    context.runtime.containers.append(instance)
    context.placement_resources.setdefault(service.service_id, []).append(handle)
    return handle


def destroy_container_handle(context, *, instance_id: int) -> ContainerHandle | None:
    for service_id, handles in context.placement_resources.items():
        for index, handle in enumerate(handles):
            if handle.instance.instance_id != instance_id:
                continue
            removed = handles.pop(index)
            if not handles:
                context.placement_resources[service_id] = []
            context.runtime.containers = [
                instance for instance in context.runtime.containers if instance.instance_id != instance_id
            ]
            node = _node_by_id(context, removed.instance.node_id)
            node.instances = [instance for instance in node.instances if instance.instance_id != instance_id]
            service = _service_by_id(context, service_id)
            context.deployment_accounting.release_instances(
                service_id=service_id,
                node_id=removed.instance.node_id,
                count=1,
                cpu_units=service.cpu_units,
                memory_mb=service.memory_mb,
                storage_mb=service.storage_mb,
            )
            return removed
    return None


class ReconfigurationExecutor:
    def __init__(self, context):
        self.context = context
        diagnostics = self.context.runtime_diagnostics
        diagnostics.setdefault("scale_up_count", 0)
        diagnostics.setdefault("scale_down_count", 0)
        diagnostics.setdefault("migration_count", 0)
        diagnostics.setdefault("estimated_reconfiguration_cost", 0.0)
        diagnostics.setdefault("action_cost_term_raw", 0.0)
        diagnostics.setdefault("migration_cost_term_raw", 0.0)

    def execute(self, action: ReconfigurationAction) -> bool:
        if action.action_type == ReconfigurationActionType.SCALE_UP:
            return self._scale_up(action, record_scale=True)
        if action.action_type == ReconfigurationActionType.SCALE_DOWN:
            return self._scale_down(action, record_scale=True)
        if action.action_type == ReconfigurationActionType.MOVE:
            return self._move(action)
        return False

    def execute_batch(self, actions: Iterable[ReconfigurationAction]) -> ReconfigurationExecutionFeedback:
        proposed_actions = tuple(actions)
        successful_actions: list[ReconfigurationAction] = []
        failed_actions: list[ReconfigurationAction] = []
        blocked_counts_by_reason = {"execution_failed": 0}
        action_cost_term_raw = 0.0
        migration_cost_term_raw = 0.0

        for action in proposed_actions:
            try:
                before_action_cost = float(self.context.runtime_diagnostics["action_cost_term_raw"])
                before_migration_cost = float(self.context.runtime_diagnostics["migration_cost_term_raw"])
                executed = self.execute(action)
                if executed:
                    successful_actions.append(action)
                    action_cost_term_raw += (
                        float(self.context.runtime_diagnostics["action_cost_term_raw"]) - before_action_cost
                    )
                    migration_cost_term_raw += (
                        float(self.context.runtime_diagnostics["migration_cost_term_raw"]) - before_migration_cost
                    )
                else:
                    failed_actions.append(action)
                    blocked_counts_by_reason["execution_failed"] += 1
            except Exception:
                failed_actions.append(action)
                blocked_counts_by_reason["execution_failed"] += 1

        return ReconfigurationExecutionFeedback(
            proposed_actions=proposed_actions,
            successful_actions=tuple(successful_actions),
            failed_actions=tuple(failed_actions),
            blocked_counts_by_reason=blocked_counts_by_reason,
            action_cost_term_raw=action_cost_term_raw,
            migration_cost_term_raw=migration_cost_term_raw,
        )

    def _scale_up(self, action: ReconfigurationAction, *, record_scale: bool) -> bool:
        if action.service_id is None or action.target_node_id is None:
            return False
        created = []
        self.context.deployment_accounting.sync_resource_time(float(self.context.simpy_env.now))
        cost_before = float(self.context.deployment_accounting.image_pull_cost)
        for _ in range(max(1, int(action.num_instances))):
            handle = create_container_handle(
                self.context,
                service_id=action.service_id,
                node_id=int(action.target_node_id),
            )
            if handle is None:
                return False
            created.append(handle)
        if record_scale:
            self.context.runtime_diagnostics["scale_up_count"] = int(self.context.runtime_diagnostics["scale_up_count"]) + len(created)
        pull_delta = float(self.context.deployment_accounting.image_pull_cost) - cost_before
        raw_cost = pull_delta + float(len(created))
        self.context.runtime_diagnostics["estimated_reconfiguration_cost"] = float(
            self.context.runtime_diagnostics["estimated_reconfiguration_cost"]
        ) + raw_cost
        self.context.runtime_diagnostics["action_cost_term_raw"] = float(
            self.context.runtime_diagnostics["action_cost_term_raw"]
        ) + raw_cost
        return bool(created)

    def _scale_down(self, action: ReconfigurationAction, *, record_scale: bool) -> bool:
        if action.instance_id is None:
            return False
        instance = next(
            (candidate for candidate in self.context.runtime.containers if candidate.instance_id == int(action.instance_id)),
            None,
        )
        if instance is None:
            return False
        self.context.deployment_accounting.sync_resource_time(float(self.context.simpy_env.now))
        service_instances = [
            candidate for candidate in self.context.runtime.containers if candidate.service_id == instance.service_id
        ]
        if len(service_instances) <= 1:
            return False
        removed = destroy_container_handle(self.context, instance_id=int(action.instance_id))
        if removed is None:
            return False
        if record_scale:
            self.context.runtime_diagnostics["scale_down_count"] = int(self.context.runtime_diagnostics["scale_down_count"]) + 1
        raw_cost = 0.5
        self.context.runtime_diagnostics["estimated_reconfiguration_cost"] = float(
            self.context.runtime_diagnostics["estimated_reconfiguration_cost"]
        ) + raw_cost
        self.context.runtime_diagnostics["action_cost_term_raw"] = float(
            self.context.runtime_diagnostics["action_cost_term_raw"]
        ) + raw_cost
        return True

    def _move(self, action: ReconfigurationAction) -> bool:
        if action.instance_id is None or action.target_node_id is None:
            return False
        instance = next(
            (candidate for candidate in self.context.runtime.containers if candidate.instance_id == int(action.instance_id)),
            None,
        )
        if instance is None:
            return False
        self.context.deployment_accounting.sync_resource_time(float(self.context.simpy_env.now))
        cost_before = float(self.context.deployment_accounting.image_pull_cost)
        created = create_container_handle(
            self.context,
            service_id=instance.service_id,
            node_id=int(action.target_node_id),
        )
        if created is None:
            return False
        removed = destroy_container_handle(self.context, instance_id=int(action.instance_id))
        if removed is None:
            return False
        pull_delta = float(self.context.deployment_accounting.image_pull_cost) - cost_before
        raw_cost = pull_delta + 1.5
        self.context.runtime_diagnostics["migration_count"] = int(self.context.runtime_diagnostics["migration_count"]) + 1
        self.context.runtime_diagnostics["estimated_reconfiguration_cost"] = float(
            self.context.runtime_diagnostics["estimated_reconfiguration_cost"]
        ) + raw_cost
        self.context.runtime_diagnostics["migration_cost_term_raw"] = float(
            self.context.runtime_diagnostics["migration_cost_term_raw"]
        ) + raw_cost
        self.context.deployment_accounting.record_migration_cost(raw_cost)
        return True
