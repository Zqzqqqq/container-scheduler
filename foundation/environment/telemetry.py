from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import DefaultDict

from foundation.contracts.runtime import (
    InstanceObservation,
    NodeObservation,
    RuntimeObservationSnapshot,
    ServiceObservation,
)


@dataclass(slots=True)
class _RequestOutcome:
    request_id: int
    job_id: int | None
    service_id: str
    origin_node_id: int
    target_node_id: int
    completed_at_ms: float
    queue_wait_ms: float
    processing_ms: float
    response_time_ms: float
    timed_out: bool | None = None


class RuntimeTelemetry:
    def __init__(self, *, window_ms: int = 5000):
        self.window_ms = max(1, int(window_ms))
        self._recent_events: deque[_RequestOutcome] = deque()
        self._events_by_job: DefaultDict[int, list[_RequestOutcome]] = defaultdict(list)

    def record_request_completed(
        self,
        *,
        request,
        origin_node_id: int,
        target_node_id: int,
        completed_at_ms: float,
    ) -> None:
        outcome = _RequestOutcome(
            request_id=request.request_id,
            job_id=request.job_id,
            service_id=request.service_id,
            origin_node_id=origin_node_id,
            target_node_id=target_node_id,
            completed_at_ms=float(completed_at_ms),
            queue_wait_ms=float(request.queue_wait_ms),
            processing_ms=float(request.processing_ms),
            response_time_ms=float(
                (request.wired_delay_ms or 0.0)
                + (request.wireless_delay_ms or 0.0)
                + (request.queue_wait_ms or 0.0)
                + (request.processing_ms or 0.0)
            ),
        )
        self._recent_events.append(outcome)
        if outcome.job_id is not None:
            self._events_by_job[int(outcome.job_id)].append(outcome)
        self._prune(float(completed_at_ms))

    def record_job_outcome(self, *, job_id: int, timed_out: bool) -> None:
        for outcome in self._events_by_job.get(int(job_id), []):
            outcome.timed_out = bool(timed_out)

    def build_snapshot(self, context) -> RuntimeObservationSnapshot:
        now_ms = float(context.simpy_env.now)
        self._prune(now_ms)

        instance_observations: dict[int, InstanceObservation] = {}
        for handles in context.placement_resources.values():
            for handle in handles:
                queue_length = len(handle.resource.queue)
                instance = handle.instance
                instance_observations[instance.instance_id] = InstanceObservation(
                    instance_id=instance.instance_id,
                    service_id=instance.service_id,
                    node_id=instance.node_id,
                    active_requests=int(instance.active_requests),
                    queue_length=int(queue_length),
                    processed_requests=int(instance.processed_requests),
                )

        service_recent: DefaultDict[str, list[_RequestOutcome]] = defaultdict(list)
        recent_events = tuple(self._recent_events)
        for outcome in recent_events:
            service_recent[outcome.service_id].append(outcome)

        service_observations: dict[str, ServiceObservation] = {}
        for service in context.runtime.scene.services:
            instance_ids = tuple(
                observation.instance_id
                for observation in instance_observations.values()
                if observation.service_id == service.service_id
            )
            recent = service_recent.get(service.service_id, [])
            recent_timeouts = sum(1 for outcome in recent if outcome.timed_out)
            service_observations[service.service_id] = ServiceObservation(
                service_id=service.service_id,
                instance_ids=instance_ids,
                instance_count=len(instance_ids),
                active_requests=sum(
                    observation.active_requests
                    for observation in instance_observations.values()
                    if observation.service_id == service.service_id
                ),
                queue_length=sum(
                    observation.queue_length
                    for observation in instance_observations.values()
                    if observation.service_id == service.service_id
                ),
                processed_requests=sum(
                    observation.processed_requests
                    for observation in instance_observations.values()
                    if observation.service_id == service.service_id
                ),
                recent_requests=len(recent),
                recent_timeouts=recent_timeouts,
                recent_timeout_rate=(recent_timeouts / len(recent)) if recent else 0.0,
            )

        user_counts = {
            node.node_id: sum(1 for user in context.runtime.users if user.closest_node_id == node.node_id)
            for node in context.runtime.edge_nodes
        }
        max_users = max(user_counts.values(), default=1)
        node_observations: dict[int, NodeObservation] = {}
        for node in context.runtime.edge_nodes:
            instance_ids = tuple(
                observation.instance_id
                for observation in instance_observations.values()
                if observation.node_id == node.node_id
            )
            max_containers = max(int(node.definition.max_containers), 1)
            node_observations[node.node_id] = NodeObservation(
                node_id=node.node_id,
                instance_ids=instance_ids,
                instance_count=len(instance_ids),
                active_requests=sum(
                    observation.active_requests
                    for observation in instance_observations.values()
                    if observation.node_id == node.node_id
                ),
                queue_length=sum(
                    observation.queue_length
                    for observation in instance_observations.values()
                    if observation.node_id == node.node_id
                ),
                user_count=int(user_counts.get(node.node_id, 0)),
                cached_layer_count=len(node.cached_layers),
                headroom=max(0.0, float(max_containers - len(instance_ids)) / float(max_containers)),
                local_user_density=float(user_counts.get(node.node_id, 0)) / float(max(max_users, 1)),
            )

        cross_node_calls = sum(1 for outcome in recent_events if outcome.origin_node_id != outcome.target_node_id)
        recent_timeouts = sum(1 for outcome in recent_events if outcome.timed_out)
        recent_request_count = len(recent_events)
        recent_avg_response_time_ms = (
            sum(outcome.response_time_ms for outcome in recent_events) / float(recent_request_count)
            if recent_events
            else 0.0
        )
        total_active_requests = sum(observation.active_requests for observation in instance_observations.values())
        total_queue_length = sum(observation.queue_length for observation in instance_observations.values())
        backlog_pressure = (
            float(total_active_requests + total_queue_length) / float(max(recent_request_count, 1))
            if recent_request_count > 0
            else 0.0
        )
        return RuntimeObservationSnapshot(
            timestamp_ms=now_ms,
            instances=instance_observations,
            services=service_observations,
            nodes=node_observations,
            recent_cross_node_ratio=(cross_node_calls / len(recent_events)) if recent_events else 0.0,
            recent_timeout_rate=(recent_timeouts / len(recent_events)) if recent_events else 0.0,
            total_active_requests=total_active_requests,
            total_queue_length=total_queue_length,
            recent_request_count=recent_request_count,
            recent_avg_response_time_ms=recent_avg_response_time_ms,
            backlog_pressure=backlog_pressure,
        )

    def _prune(self, now_ms: float) -> None:
        cutoff = now_ms - float(self.window_ms)
        while self._recent_events and self._recent_events[0].completed_at_ms < cutoff:
            outcome = self._recent_events.popleft()
            if outcome.job_id is None:
                continue
            events = self._events_by_job.get(int(outcome.job_id))
            if not events:
                continue
            try:
                events.remove(outcome)
            except ValueError:
                pass
            if not events:
                self._events_by_job.pop(int(outcome.job_id), None)
