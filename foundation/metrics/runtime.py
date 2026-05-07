from __future__ import annotations

from dataclasses import dataclass

from foundation.contracts.runtime import RuntimeMetrics


@dataclass(slots=True)
class RuntimeMetricsCollector:
    total_requests: int = 0
    total_success: int = 0
    total_timeout: int = 0
    total_response_time_ms: float = 0.0
    total_wired_delay_ms: float = 0.0
    total_wireless_delay_ms: float = 0.0
    total_queueing_delay_ms: float = 0.0
    total_processing_delay_ms: float = 0.0

    def record_request(
        self,
        *,
        response_time_ms: float,
        wired_delay_ms: float,
        wireless_delay_ms: float,
        queueing_delay_ms: float,
        processing_delay_ms: float,
        timed_out: bool,
    ) -> None:
        self.total_requests += 1
        if timed_out:
            self.total_timeout += 1
        else:
            self.total_success += 1
        self.total_response_time_ms += response_time_ms
        self.total_wired_delay_ms += wired_delay_ms
        self.total_wireless_delay_ms += wireless_delay_ms
        self.total_queueing_delay_ms += queueing_delay_ms
        self.total_processing_delay_ms += processing_delay_ms

    def finalize(
        self,
        *,
        accounting,
        num_instances: int,
        scene_fingerprint: str,
        runtime_diagnostics=None,
    ) -> RuntimeMetrics:
        total = max(1, self.total_requests)
        success_rate = self.total_success / total
        timeout_rate = self.total_timeout / total
        diagnostics = {
            "cloud_pull_events": sum(1 for event in accounting.pull_events if event.source == "cloud"),
            "edge_pull_events": sum(1 for event in accounting.pull_events if event.source == "edge"),
            "scene_fingerprint": scene_fingerprint,
        }
        if runtime_diagnostics:
            diagnostics.update(runtime_diagnostics)
        return RuntimeMetrics(
            avg_response_time_ms=self.total_response_time_ms / total,
            success_rate=success_rate,
            timeout_rate=timeout_rate,
            total_requests=self.total_requests,
            total_success=self.total_success,
            total_timeout=self.total_timeout,
            num_instances=num_instances,
            image_pull_cost=float(accounting.image_pull_cost),
            resource_cost=float(accounting.resource_cost),
            resource_time_cost=float(getattr(accounting, "resource_time_cost", 0.0)),
            migration_cost_total=float(getattr(accounting, "migration_cost_total", 0.0)),
            total_operating_cost=float(
                getattr(accounting, "resource_time_cost", 0.0)
                + accounting.image_pull_cost
                + getattr(accounting, "migration_cost_total", 0.0)
            ),
            resource_footprint_final=float(getattr(accounting, "resource_footprint_final", accounting.resource_cost)),
            avg_wired_delay_ms=self.total_wired_delay_ms / total,
            avg_wireless_delay_ms=self.total_wireless_delay_ms / total,
            avg_queueing_delay_ms=self.total_queueing_delay_ms / total,
            avg_processing_delay_ms=self.total_processing_delay_ms / total,
            diagnostics=diagnostics,
        )
