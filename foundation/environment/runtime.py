from __future__ import annotations

from dataclasses import dataclass, field

from foundation.entities import (
    ContainerInstance,
    JobRecord,
    RequestEvent,
    RuntimeEdgeNode,
    RuntimeUser,
    TaskRecord,
)


@dataclass(slots=True)
class RuntimeEnvironment:
    scene: object
    edge_nodes: list[RuntimeEdgeNode]
    users: list[RuntimeUser]
    jobs: list[JobRecord] = field(default_factory=list)
    tasks: list[TaskRecord] = field(default_factory=list)
    containers: list[ContainerInstance] = field(default_factory=list)
    requests: list[RequestEvent] = field(default_factory=list)
    path_cache: dict[tuple[int, int], int] = field(default_factory=dict)

    def reset_dynamic_state(self) -> None:
        self.jobs.clear()
        self.tasks.clear()
        self.containers.clear()
        self.requests.clear()
        self.path_cache.clear()
        for node in self.edge_nodes:
            node.reset_dynamic_cache()
            node.instances.clear()

    def shortest_hops(self, start_node_id: int, end_node_id: int) -> int:
        key = (start_node_id, end_node_id)
        if key not in self.path_cache:
            self.path_cache[key] = self.scene.topology.shortest_hops(start_node_id, end_node_id)
        return self.path_cache[key]

    def shortest_path_delay_ms(self, start_node_id: int, end_node_id: int) -> float:
        return self.scene.topology.shortest_path_delay_ms(start_node_id, end_node_id)


@dataclass(slots=True)
class RuntimeSimulationState:
    simpy_env: object
    runtime: RuntimeEnvironment
    metrics: object
    deployment_accounting: object
    telemetry: object | None = None
    reconfiguration: object | None = None
    placement_plan: object | None = None
    placement_resources: dict[str, list[object]] = field(default_factory=dict)
    node_mailboxes: dict[int, object] = field(default_factory=dict)
    runtime_diagnostics: dict[str, float | int | str | bool] = field(default_factory=dict)
    last_reconfiguration_feedback: object | None = None
    stop: bool = False
    request_seq: int = 0
    instance_seq: int = 0
    job_seq: int = 0
    task_seq: int = 0

    def next_request_id(self) -> int:
        self.request_seq += 1
        return self.request_seq

    def next_instance_id(self) -> int:
        self.instance_seq += 1
        return self.instance_seq

    def next_job_id(self) -> int:
        self.job_seq += 1
        return self.job_seq

    def next_task_id(self) -> int:
        self.task_seq += 1
        return self.task_seq
