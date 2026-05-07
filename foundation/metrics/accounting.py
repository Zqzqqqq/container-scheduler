from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import DefaultDict


@dataclass(frozen=True, slots=True)
class PullEvent:
    service_id: str
    node_id: int
    layer_id: str
    source: str
    pull_time_ms: float


@dataclass(slots=True)
class DeploymentAccounting:
    image_pull_cost: float = 0.0
    resource_cost: float = 0.0
    resource_time_cost: float = 0.0
    migration_cost_total: float = 0.0
    resource_footprint_final: float = 0.0
    pull_events: list[PullEvent] = field(default_factory=list)
    instance_placements: DefaultDict[str, DefaultDict[int, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )
    _last_resource_sync_ms: float = 0.0

    def record_pull(self, service_id: str, node_id: int, layer_id: str, source: str, pull_time_ms: float) -> None:
        self.image_pull_cost += float(pull_time_ms)
        self.pull_events.append(
            PullEvent(
                service_id=service_id,
                node_id=node_id,
                layer_id=layer_id,
                source=source,
                pull_time_ms=float(pull_time_ms),
            )
        )

    def record_instances(self, service_id: str, node_id: int, count: int, cpu_units: int, memory_mb: int, storage_mb: int) -> None:
        if count <= 0:
            return
        self.instance_placements[service_id][node_id] += int(count)
        self.resource_cost += count * (float(cpu_units) + float(memory_mb) / 1000.0 + float(storage_mb) / 1000.0)
        self.resource_footprint_final = float(self.resource_cost)

    def release_instances(self, service_id: str, node_id: int, count: int, cpu_units: int, memory_mb: int, storage_mb: int) -> None:
        if count <= 0:
            return
        current = int(self.instance_placements[service_id].get(node_id, 0))
        released = min(current, int(count))
        if released <= 0:
            return
        remaining = current - released
        if remaining <= 0:
            self.instance_placements[service_id].pop(node_id, None)
        else:
            self.instance_placements[service_id][node_id] = remaining
        self.resource_cost = max(
            0.0,
            self.resource_cost - released * (float(cpu_units) + float(memory_mb) / 1000.0 + float(storage_mb) / 1000.0),
        )
        self.resource_footprint_final = float(self.resource_cost)

    def sync_resource_time(self, now_ms: float) -> None:
        current_time = max(float(now_ms), float(self._last_resource_sync_ms))
        elapsed_ms = max(0.0, current_time - float(self._last_resource_sync_ms))
        if elapsed_ms > 0.0 and self.resource_cost > 0.0:
            self.resource_time_cost += float(self.resource_cost) * (elapsed_ms / 1000.0)
        self._last_resource_sync_ms = current_time
        self.resource_footprint_final = float(self.resource_cost)

    def record_migration_cost(self, raw_cost: float) -> None:
        self.migration_cost_total += max(0.0, float(raw_cost))
