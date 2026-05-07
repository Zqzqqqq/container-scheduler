from __future__ import annotations

import math
from dataclasses import dataclass, field
from math import hypot

from foundation.config import USER_ACTIVITY_PERIOD_MS, USER_ACTIVITY_RATIO_BOUNDS
from foundation.utils.seeding import build_rng
from foundation.workload import build_arrival_generator


@dataclass(frozen=True, slots=True)
class Coordinate:
    x: int
    y: int

    def distance_to(self, other: "Coordinate") -> float:
        return hypot(self.x - other.x, self.y - other.y)


@dataclass(frozen=True, slots=True)
class ImageLayer:
    layer_id: str
    size_bytes: int


@dataclass(frozen=True, slots=True)
class ServiceDefinition:
    service_id: str
    original_id: str
    total_calls: int
    image_layers: tuple[ImageLayer, ...]
    cpu_units: int = 2
    memory_mb: int = 2000
    storage_mb: int = 2000


@dataclass(frozen=True, slots=True)
class TaskMeta:
    service_id: str
    alpha: float = 1.0


@dataclass(frozen=True, slots=True)
class JobTaskDefinition:
    task_id: str
    service_id: str
    predecessors: tuple[str, ...] = tuple()
    alpha: float = 1.0


@dataclass(frozen=True, slots=True)
class JobTypeDefinition:
    job_type_id: str
    tasks: tuple[JobTaskDefinition, ...]
    stage_task_ids: tuple[tuple[str, ...], ...]
    timeout_ms: float
    frequency: int
    avg_response_time_ms: float

    @property
    def service_sequence(self) -> tuple[str, ...]:
        return tuple(task.service_id for task in self.tasks)

    def task_by_id(self, task_id: str) -> JobTaskDefinition:
        for task in self.tasks:
            if task.task_id == task_id:
                return task
        raise KeyError(task_id)

    def stage_service_ids(self) -> tuple[tuple[str, ...], ...]:
        return tuple(
            tuple(self.task_by_id(task_id).service_id for task_id in stage_task_ids)
            for stage_task_ids in self.stage_task_ids
        )


@dataclass(frozen=True, slots=True)
class EdgeNodeDefinition:
    node_id: int
    coordinate: Coordinate
    coverage: int
    max_containers: int
    frequency_hz: int
    cpu_capacity_units: int = 0
    memory_capacity_mb: int = 0
    storage_capacity_mb: int = 0
    cache_capacity_bytes: int = 0

    def distance_to(self, other: "EdgeNodeDefinition") -> float:
        return self.coordinate.distance_to(other.coordinate)


@dataclass(frozen=True, slots=True)
class UserDefinition:
    user_id: int
    coordinate: Coordinate
    start_ms: int
    interval_ms: int
    closest_node_id: int
    job_type_id: str
    arrival_pattern: str = "deterministic"
    activity_threshold: float = 0.0
    speed_mps: float = 0.0
    direction_rad: float = 0.0
    movement_interval_ms: int = 100
    runtime_seed: int = 0

    def distance_to(self, node: EdgeNodeDefinition) -> float:
        return self.coordinate.distance_to(node.coordinate)


@dataclass(frozen=True, slots=True)
class CloudNodeDefinition:
    node_id: str = "cloud"


@dataclass(slots=True)
class RequestEvent:
    request_id: int
    user_id: int
    job_id: int | None
    job_type_id: str
    task_id: str
    service_id: str
    created_at_ms: float
    arrival_at_node_ms: float = 0.0
    queue_wait_ms: float = 0.0
    processing_ms: float = 0.0
    wired_delay_ms: float = 0.0
    wireless_delay_ms: float = 0.0


@dataclass(slots=True)
class JobRecord:
    job_id: int
    user_id: int
    job_type_id: str
    created_at_ms: float
    completed: bool = False


@dataclass(slots=True)
class TaskRecord:
    task_id: int
    job_id: int
    task_name: str
    service_id: str
    created_at_ms: float
    completed: bool = False


@dataclass(slots=True)
class ContainerInstance:
    instance_id: int
    service_id: str
    node_id: int
    max_concurrency: int = 1
    active_requests: int = 0
    processed_requests: int = 0
    total_processing_ms: float = 0.0


@dataclass(slots=True)
class RuntimeEdgeNode:
    definition: EdgeNodeDefinition
    cache_capacity_bytes: int = 0
    cached_layers: set[str] = field(default_factory=set)
    cached_layer_sizes: dict[str, int] = field(default_factory=dict)
    instances: list[ContainerInstance] = field(default_factory=list)
    cache_used_bytes: int = 0
    _cache_order: list[str] = field(default_factory=list, repr=False)

    @property
    def node_id(self) -> int:
        return self.definition.node_id

    @property
    def coordinate(self) -> Coordinate:
        return self.definition.coordinate

    def has_cached_layer(self, layer_id: str) -> bool:
        return layer_id in self.cached_layers

    @property
    def cached_layer_order(self) -> tuple[str, ...]:
        return tuple(self._cache_order)

    def cache_layer(self, layer: ImageLayer) -> bool:
        if layer.layer_id in self.cached_layers:
            return True
        if self.cache_capacity_bytes > 0:
            while self.cache_used_bytes + layer.size_bytes > self.cache_capacity_bytes and self._cache_order:
                self.evict_oldest_layer()
            if layer.size_bytes > self.cache_capacity_bytes:
                return False
        self.cached_layers.add(layer.layer_id)
        self.cached_layer_sizes[layer.layer_id] = layer.size_bytes
        self.cache_used_bytes += layer.size_bytes
        self._cache_order.append(layer.layer_id)
        return True

    def evict_oldest_layer(self) -> None:
        if not self._cache_order:
            return
        layer_id = self._cache_order.pop(0)
        if layer_id not in self.cached_layers:
            return
        self.cached_layers.remove(layer_id)
        self.cache_used_bytes = max(0, self.cache_used_bytes - self.cached_layer_sizes.pop(layer_id, 0))

    def reset_dynamic_cache(self) -> None:
        self.cached_layers.clear()
        self.cached_layer_sizes.clear()
        self.cache_used_bytes = 0
        self._cache_order.clear()


@dataclass(slots=True)
class RuntimeUser:
    definition: UserDefinition
    generated_requests: int = 0
    coordinate: Coordinate = field(init=False)
    current_node_id: int = field(init=False)
    last_move_time_ms: float = 0.0
    _direction_rad: float = field(init=False, repr=False)
    _arrival_generator: object = field(init=False, repr=False)
    _rng: object = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.coordinate = Coordinate(self.definition.coordinate.x, self.definition.coordinate.y)
        self.current_node_id = self.definition.closest_node_id
        self._direction_rad = self.definition.direction_rad
        seed = self.definition.runtime_seed or (self.definition.user_id + 1)
        self._rng = build_rng(seed)
        self._arrival_generator = build_arrival_generator(
            pattern=self.definition.arrival_pattern,
            start_ms=self.definition.start_ms,
            base_interval_ms=self.definition.interval_ms,
            seed=seed,
        )

    @property
    def user_id(self) -> int:
        return self.definition.user_id

    @property
    def closest_node_id(self) -> int:
        return self.current_node_id

    def next_interval_ms(self) -> int:
        return int(self._arrival_generator.next_interval_ms())

    def is_active(self, now_ms: float, *, dynamic_enabled: bool) -> bool:
        if not dynamic_enabled:
            return True
        min_ratio, max_ratio = USER_ACTIVITY_RATIO_BOUNDS
        phase = (now_ms % USER_ACTIVITY_PERIOD_MS) / USER_ACTIVITY_PERIOD_MS * 2 * math.pi
        current_ratio = min_ratio + (max_ratio - min_ratio) * (math.sin(phase) + 1.0) / 2.0
        return self.definition.activity_threshold <= current_ratio

    def maybe_move(self, scene, now_ms: float, *, mobility_enabled: bool) -> None:
        if not mobility_enabled or self.definition.speed_mps <= 0:
            return
        elapsed_ms = self.definition.movement_interval_ms
        if self.last_move_time_ms:
            elapsed_ms = now_ms - self.last_move_time_ms
            if elapsed_ms < self.definition.movement_interval_ms:
                return
        distance = self.definition.speed_mps * max(elapsed_ms, 0.0) / 1000.0
        self._direction_rad = (self._direction_rad + self._rng.uniform(-math.pi / 6.0, math.pi / 6.0)) % (2 * math.pi)
        new_x = max(0.0, min(1000.0, self.coordinate.x + distance * math.cos(self._direction_rad)))
        new_y = max(0.0, min(1000.0, self.coordinate.y + distance * math.sin(self._direction_rad)))
        self.coordinate = Coordinate(x=int(round(new_x)), y=int(round(new_y)))
        self.last_move_time_ms = now_ms
        closest_node = min(scene.edge_nodes, key=lambda node: self.distance_to(node))
        self.current_node_id = closest_node.node_id

    def distance_to(self, node: EdgeNodeDefinition) -> float:
        return self.coordinate.distance_to(node.coordinate)
