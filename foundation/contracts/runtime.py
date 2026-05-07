from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


@dataclass(frozen=True, slots=True)
class InstanceObservation:
    instance_id: int
    service_id: str
    node_id: int
    active_requests: int
    queue_length: int
    processed_requests: int


@dataclass(frozen=True, slots=True)
class ServiceObservation:
    service_id: str
    instance_ids: tuple[int, ...]
    instance_count: int
    active_requests: int
    queue_length: int
    processed_requests: int
    recent_requests: int
    recent_timeouts: int
    recent_timeout_rate: float


@dataclass(frozen=True, slots=True)
class NodeObservation:
    node_id: int
    instance_ids: tuple[int, ...]
    instance_count: int
    active_requests: int
    queue_length: int
    user_count: int
    cached_layer_count: int
    headroom: float
    local_user_density: float


@dataclass(frozen=True, slots=True)
class RuntimeObservationSnapshot:
    timestamp_ms: float
    instances: Mapping[int, InstanceObservation]
    services: Mapping[str, ServiceObservation]
    nodes: Mapping[int, NodeObservation]
    recent_cross_node_ratio: float
    recent_timeout_rate: float
    total_active_requests: int
    total_queue_length: int
    recent_request_count: int = 0
    recent_avg_response_time_ms: float = 0.0
    backlog_pressure: float = 0.0


class ReconfigurationActionType(str, Enum):
    SCALE_UP = "scale_up"
    SCALE_DOWN = "scale_down"
    MOVE = "move"


@dataclass(frozen=True, slots=True)
class ReconfigurationAction:
    action_type: ReconfigurationActionType
    service_id: str | None = None
    instance_id: int | None = None
    source_node_id: int | None = None
    target_node_id: int | None = None
    num_instances: int = 1
    metadata: Mapping[str, float | int | str | bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ReconfigurationExecutionFeedback:
    proposed_actions: tuple[ReconfigurationAction, ...] = ()
    successful_actions: tuple[ReconfigurationAction, ...] = ()
    failed_actions: tuple[ReconfigurationAction, ...] = ()
    blocked_counts_by_reason: Mapping[str, int] = field(default_factory=dict)
    action_cost_term_raw: float = 0.0
    migration_cost_term_raw: float = 0.0


@dataclass(frozen=True, slots=True)
class RuntimeMetrics:
    avg_response_time_ms: float
    success_rate: float
    timeout_rate: float
    total_requests: int
    total_success: int
    total_timeout: int
    num_instances: int
    image_pull_cost: float
    resource_cost: float
    resource_time_cost: float
    migration_cost_total: float
    total_operating_cost: float
    resource_footprint_final: float
    avg_wired_delay_ms: float
    avg_wireless_delay_ms: float
    avg_queueing_delay_ms: float
    avg_processing_delay_ms: float
    diagnostics: Mapping[str, float | int | str | bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, float | int | str | bool]:
        data = {
            "avg_response_time_ms": self.avg_response_time_ms,
            "success_rate": self.success_rate,
            "timeout_rate": self.timeout_rate,
            "total_requests": self.total_requests,
            "total_success": self.total_success,
            "total_timeout": self.total_timeout,
            "num_instances": self.num_instances,
            "image_pull_cost": self.image_pull_cost,
            "resource_cost": self.resource_cost,
            "resource_time_cost": self.resource_time_cost,
            "migration_cost_total": self.migration_cost_total,
            "total_operating_cost": self.total_operating_cost,
            "resource_footprint_final": self.resource_footprint_final,
            "avg_wired_delay_ms": self.avg_wired_delay_ms,
            "avg_wireless_delay_ms": self.avg_wireless_delay_ms,
            "avg_queueing_delay_ms": self.avg_queueing_delay_ms,
            "avg_processing_delay_ms": self.avg_processing_delay_ms,
        }
        data.update(self.diagnostics)
        return data
