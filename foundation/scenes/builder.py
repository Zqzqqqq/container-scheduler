from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass

from foundation.config import (
    DEFAULT_BASE_BANDWIDTH_MBPS,
    DEFAULT_BASE_WIRED_DELAY_MS,
    DEFAULT_DISTANCE_BANDWIDTH_SCALE,
    DEFAULT_DISTANCE_DELAY_SCALE,
    DEFAULT_IMAGE_CACHE_CAPACITY_RATIO,
    DEFAULT_EDGE_CONNECTION_DENSITY,
    MIXED_ARRIVAL_WEIGHTS,
    USER_MOVEMENT_INTERVAL_MS,
    USER_SPEED_BOUNDS_MPS,
    EDGE_COVERAGE_BOUNDS,
    EDGE_FREQUENCY_GHZ_BOUNDS,
    EDGE_HOST_BOUNDS,
    WORKLOAD_INTERVAL_BOUNDS,
)
from foundation.contracts.scenes import SceneSpec
from foundation.datasets import (
    load_edge_server_records,
    load_job_type_definitions,
    load_service_definitions,
    load_user_records,
    resolve_data_paths,
)
from foundation.entities import (
    CloudNodeDefinition,
    Coordinate,
    EdgeNodeDefinition,
    JobTaskDefinition,
    JobTypeDefinition,
    ServiceDefinition,
    UserDefinition,
)
from foundation.network import NetworkTopology, build_connected_topology
from foundation.utils.seeding import build_rng


@dataclass(frozen=True, slots=True)
class BuiltScene:
    spec: SceneSpec
    edge_nodes: tuple[EdgeNodeDefinition, ...]
    users: tuple[UserDefinition, ...]
    services: tuple[ServiceDefinition, ...]
    job_types: tuple[JobTypeDefinition, ...]
    topology: NetworkTopology
    cloud: CloudNodeDefinition

    def fingerprint(self) -> str:
        payload = {
            "seed": self.spec.seed,
            "workload_profile": self.spec.workload_profile,
            "arrival_pattern": self.spec.arrival_pattern,
            "mobility_enabled": self.spec.mobility_enabled,
            "dynamic_user_activity_enabled": self.spec.dynamic_user_activity_enabled,
            "edge_connection_density": self.spec.edge_connection_density,
            "cache_capacity_ratio": self.spec.cache_capacity_ratio,
            "edge_host_bounds": list(self.spec.edge_host_bounds) if self.spec.edge_host_bounds else None,
            "edge_frequency_bounds_ghz": list(self.spec.edge_frequency_bounds_ghz)
            if self.spec.edge_frequency_bounds_ghz
            else None,
            "edge_nodes": [
                [
                    node.node_id,
                    node.coordinate.x,
                    node.coordinate.y,
                    node.coverage,
                    node.max_containers,
                    node.frequency_hz,
                    node.cpu_capacity_units,
                    node.memory_capacity_mb,
                    node.storage_capacity_mb,
                    node.cache_capacity_bytes,
                ]
                for node in self.edge_nodes
            ],
            "users": [
                [
                    user.user_id,
                    user.coordinate.x,
                    user.coordinate.y,
                    user.start_ms,
                    user.interval_ms,
                    user.closest_node_id,
                    user.job_type_id,
                    user.arrival_pattern,
                    user.activity_threshold,
                    user.speed_mps,
                    user.direction_rad,
                    user.runtime_seed,
                ]
                for user in self.users
            ],
            "services": [
                [service.service_id, service.total_calls, [layer.layer_id for layer in service.image_layers]]
                for service in self.services
            ],
            "job_types": [
                [
                    job.job_type_id,
                    [
                        [task.task_id, task.service_id, list(task.predecessors), task.alpha]
                        for task in job.tasks
                    ],
                    [list(stage) for stage in job.stage_task_ids],
                    job.timeout_ms,
                    job.frequency,
                ]
                for job in self.job_types
            ],
            "topology": {
                "adjacency": {str(node_id): list(neighbors) for node_id, neighbors in self.topology.adjacency.items()},
                "edge_metrics": {
                    f"{left}-{right}": {
                        "wired_delay_ms": metrics["wired_delay_ms"],
                        "bandwidth_mbps": metrics["bandwidth_mbps"],
                    }
                    for (left, right), metrics in sorted(self.topology.edge_metrics.items())
                },
            },
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SceneBuilder:
    def __init__(self, dataset_root):
        self.dataset_root = dataset_root

    def build(self, spec: SceneSpec) -> BuiltScene:
        paths = resolve_data_paths(spec.resolved_dataset_root())
        rng = build_rng(spec.seed)

        edge_rows = load_edge_server_records(paths)
        user_rows = load_user_records(paths)
        services = load_service_definitions(paths, spec.num_services)
        service_ids = {service.service_id for service in services}
        job_types = load_job_type_definitions(paths, service_ids)

        selected_edges = rng.sample(edge_rows, spec.num_edge_servers)
        max_service_cpu = max((service.cpu_units for service in services), default=1)
        max_service_memory = max((service.memory_mb for service in services), default=1)
        max_service_storage = max((service.storage_mb for service in services), default=1)
        edge_host_bounds = spec.edge_host_bounds or EDGE_HOST_BOUNDS
        edge_frequency_bounds = spec.edge_frequency_bounds_ghz or EDGE_FREQUENCY_GHZ_BOUNDS
        cache_capacity_ratio = (
            float(spec.cache_capacity_ratio)
            if spec.cache_capacity_ratio is not None
            else DEFAULT_IMAGE_CACHE_CAPACITY_RATIO
        )
        edge_nodes = []
        for idx, row in enumerate(selected_edges):
            coverage = rng.randrange(*EDGE_COVERAGE_BOUNDS)
            max_containers = rng.randrange(*edge_host_bounds)
            frequency_hz = rng.randint(*edge_frequency_bounds) * 1_000_000_000
            storage_capacity_mb = max_containers * max_service_storage
            edge_nodes.append(
                EdgeNodeDefinition(
                    node_id=idx,
                    coordinate=Coordinate(
                        x=int(float(row["LONGITUDE"]) * 1000) % 1000,
                        y=int(abs(float(row["LATITUDE"])) * 1000) % 1000,
                    ),
                    coverage=coverage,
                    max_containers=max_containers,
                    frequency_hz=frequency_hz,
                    cpu_capacity_units=max_containers * max_service_cpu,
                    memory_capacity_mb=max_containers * max_service_memory,
                    storage_capacity_mb=storage_capacity_mb,
                    cache_capacity_bytes=round(
                        storage_capacity_mb * 1024 * 1024 * cache_capacity_ratio
                    ),
                )
            )

        topology = build_connected_topology(
            edge_nodes,
            rng,
            spec.edge_connection_density or DEFAULT_EDGE_CONNECTION_DENSITY,
            base_wired_delay_ms=spec.base_wired_delay_ms or DEFAULT_BASE_WIRED_DELAY_MS,
            distance_delay_scale=spec.distance_delay_scale or DEFAULT_DISTANCE_DELAY_SCALE,
            base_bandwidth_mbps=spec.base_bandwidth_mbps or DEFAULT_BASE_BANDWIDTH_MBPS,
            distance_bandwidth_scale=spec.distance_bandwidth_scale or DEFAULT_DISTANCE_BANDWIDTH_SCALE,
        )

        interval_left, interval_right = WORKLOAD_INTERVAL_BOUNDS[spec.workload_profile]
        user_rows_sample = rng.sample(user_rows, spec.num_users)
        job_types_cycle = list(job_types) or [
            JobTypeDefinition(
                job_type_id="default",
                tasks=(
                    JobTaskDefinition(
                        task_id="task_0",
                        service_id=services[0].service_id,
                    ),
                ),
                stage_task_ids=(("task_0",),),
                timeout_ms=3000.0,
                frequency=1,
                avg_response_time_ms=0.0,
            )
        ]

        users = []
        for idx, row in enumerate(user_rows_sample):
            x = int(float(row["Longitude"]) * 1000) % 1000
            y = int(abs(float(row["Latitude"])) * 1000) % 1000
            coord = Coordinate(x=x, y=y)
            closest_node = min(edge_nodes, key=lambda node: coord.distance_to(node.coordinate))
            job_type = job_types_cycle[idx % len(job_types_cycle)]
            arrival_pattern = self._resolve_arrival_pattern(spec, rng)
            users.append(
                UserDefinition(
                    user_id=idx,
                    coordinate=coord,
                    start_ms=rng.randint(1, 500),
                    interval_ms=rng.randint(interval_left, interval_right),
                    closest_node_id=closest_node.node_id,
                    job_type_id=job_type.job_type_id,
                    arrival_pattern=arrival_pattern,
                    activity_threshold=rng.random() if spec.dynamic_user_activity_enabled else 0.0,
                    speed_mps=rng.uniform(*USER_SPEED_BOUNDS_MPS) if spec.mobility_enabled else 0.0,
                    direction_rad=rng.uniform(0.0, 2.0 * math.pi) if spec.mobility_enabled else 0.0,
                    movement_interval_ms=USER_MOVEMENT_INTERVAL_MS,
                    runtime_seed=rng.randrange(1, 1_000_000_000),
                )
            )

        return BuiltScene(
            spec=spec,
            edge_nodes=tuple(edge_nodes),
            users=tuple(users),
            services=tuple(services),
            job_types=tuple(job_types_cycle),
            topology=topology,
            cloud=CloudNodeDefinition(),
        )

    def _resolve_arrival_pattern(self, spec: SceneSpec, rng) -> str:
        if spec.arrival_pattern != "mixed":
            return spec.arrival_pattern
        value = rng.random()
        cumulative = 0.0
        for pattern, weight in MIXED_ARRIVAL_WEIGHTS:
            cumulative += weight
            if value <= cumulative:
                return pattern
        return MIXED_ARRIVAL_WEIGHTS[-1][0]
