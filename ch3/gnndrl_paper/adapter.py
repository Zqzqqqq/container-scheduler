from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from ch3.objectives import build_interaction_matrix
from foundation.entities import ServiceDefinition


@dataclass(frozen=True, slots=True)
class PaperEdgeNode:
    node_id: int
    cpu_capacity: int
    storage_capacity: int


@dataclass(frozen=True, slots=True)
class PaperDirectedLink:
    src_node_id: int
    dst_node_id: int
    bandwidth_capacity: int


@dataclass(frozen=True, slots=True)
class PaperMicroservice:
    instance_id: str
    logical_service_id: str
    cpu_demand: int
    storage_demand: int


@dataclass(frozen=True, slots=True)
class PaperInvocation:
    src_instance_id: str
    dst_instance_id: str
    bandwidth_demand: int


@dataclass(frozen=True, slots=True)
class PaperServiceArrival:
    arrival_id: int
    arrival_time: float
    lifetime: float
    microservices: tuple[PaperMicroservice, ...]
    invocations: tuple[PaperInvocation, ...]


@dataclass(frozen=True, slots=True)
class PaperTrainingBenchmark:
    fingerprint: str
    edge_nodes: tuple[PaperEdgeNode, ...]
    directed_links: tuple[PaperDirectedLink, ...]
    arrivals: tuple[PaperServiceArrival, ...]


@dataclass(frozen=True, slots=True)
class PaperEvalProblem:
    fingerprint: str
    edge_nodes: tuple[PaperEdgeNode, ...]
    directed_links: tuple[PaperDirectedLink, ...]
    fixed_instance_counts: dict[str, int]
    instance_microservices: tuple[PaperMicroservice, ...]
    invocations: tuple[PaperInvocation, ...]
    decoder_order: tuple[str, ...]

    @property
    def total_instances(self) -> int:
        return len(self.instance_microservices)


class Chapter3GNNDRLPaperAdapter:
    def __init__(self, *, config):
        self.config = config

    def build_training_benchmark(self, *, scene, benchmark_seed: int) -> PaperTrainingBenchmark:
        rng = np.random.default_rng(int(benchmark_seed))
        edge_nodes = self._paper_edge_nodes(scene, rng)
        directed_links = self._paper_directed_links(scene, rng)
        arrivals = self._paper_arrivals(rng)
        fingerprint = self._fingerprint(
            edge_nodes=edge_nodes,
            directed_links=directed_links,
            arrivals=arrivals,
        )
        return PaperTrainingBenchmark(
            fingerprint=fingerprint,
            edge_nodes=edge_nodes,
            directed_links=directed_links,
            arrivals=arrivals,
        )

    def build_eval_problem(self, scene) -> PaperEvalProblem:
        rng = np.random.default_rng(int(scene.spec.seed))
        edge_nodes = self._paper_edge_nodes(scene, rng)
        directed_links = self._paper_directed_links(scene, rng)
        fixed_counts = self._fixed_instance_counts(scene)
        instance_microservices = self._expand_scene_instances(scene, fixed_counts)
        invocations = self._expand_scene_invocations(scene, fixed_counts, instance_microservices)
        decoder_order = tuple(instance.instance_id for instance in instance_microservices)
        fingerprint = self._fingerprint(
            edge_nodes=edge_nodes,
            directed_links=directed_links,
            arrivals=(),
            fixed_counts=fixed_counts,
            decoder_order=decoder_order,
        )
        return PaperEvalProblem(
            fingerprint=fingerprint,
            edge_nodes=edge_nodes,
            directed_links=directed_links,
            fixed_instance_counts=fixed_counts,
            instance_microservices=instance_microservices,
            invocations=invocations,
            decoder_order=decoder_order,
        )

    def _paper_edge_nodes(self, scene, rng) -> tuple[PaperEdgeNode, ...]:
        return tuple(
            PaperEdgeNode(
                node_id=node.node_id,
                cpu_capacity=int(rng.integers(self.config.node_capacity_min, self.config.node_capacity_max + 1)),
                storage_capacity=int(rng.integers(self.config.node_capacity_min, self.config.node_capacity_max + 1)),
            )
            for node in scene.edge_nodes
        )

    def _paper_directed_links(self, scene, rng) -> tuple[PaperDirectedLink, ...]:
        links = []
        for node in scene.edge_nodes:
            for neighbor_id in scene.topology.neighbors(node.node_id):
                links.append(
                    PaperDirectedLink(
                        src_node_id=node.node_id,
                        dst_node_id=neighbor_id,
                        bandwidth_capacity=int(rng.integers(self.config.link_capacity_min, self.config.link_capacity_max + 1)),
                    )
                )
        return tuple(sorted(links, key=lambda link: (link.src_node_id, link.dst_node_id)))

    def _paper_arrivals(self, rng) -> tuple[PaperServiceArrival, ...]:
        arrivals: list[PaperServiceArrival] = []
        current_time = 0.0
        arrival_id = 0
        while current_time < self.config.episode_horizon:
            inter_arrival = float(rng.exponential(1.0 / max(self.config.arrival_rate_lambda, 1e-6)))
            current_time += inter_arrival
            if current_time > self.config.episode_horizon and arrivals:
                break
            num_microservices = int(
                rng.integers(self.config.min_microservices, self.config.max_microservices + 1)
            )
            lifetime = max(0.01, float(rng.normal(self.config.lifetime_mu, self.config.lifetime_sigma)))
            microservices = tuple(
                PaperMicroservice(
                    instance_id=f"arrival_{arrival_id}_ms_{index}",
                    logical_service_id=f"arrival_{arrival_id}_service_{index}",
                    cpu_demand=int(rng.integers(self.config.microservice_demand_min, self.config.microservice_demand_max + 1)),
                    storage_demand=int(rng.integers(self.config.microservice_demand_min, self.config.microservice_demand_max + 1)),
                )
                for index in range(num_microservices)
            )
            invocations: list[PaperInvocation] = []
            for src_idx in range(num_microservices):
                for dst_idx in range(src_idx + 1, num_microservices):
                    if rng.random() > self.config.invocation_probability:
                        continue
                    invocations.append(
                        PaperInvocation(
                            src_instance_id=microservices[src_idx].instance_id,
                            dst_instance_id=microservices[dst_idx].instance_id,
                            bandwidth_demand=int(
                                rng.integers(self.config.invocation_bandwidth_min, self.config.invocation_bandwidth_max + 1)
                            ),
                        )
                    )
            arrivals.append(
                PaperServiceArrival(
                    arrival_id=arrival_id,
                    arrival_time=current_time,
                    lifetime=lifetime,
                    microservices=microservices,
                    invocations=tuple(invocations),
                )
            )
            arrival_id += 1
            if len(arrivals) >= int(getattr(self.config, "max_training_arrivals", 64)):
                break
        if not arrivals:
            return self._paper_arrivals(np.random.default_rng(int(rng.integers(1, 1_000_000))))
        return tuple(arrivals)

    def _fixed_instance_counts(self, scene) -> dict[str, int]:
        users_by_service = self._users_by_service(scene)
        counts: dict[str, int] = {}
        for service in scene.services:
            counts[service.service_id] = max(
                1,
                min(
                    self.config.heuristic_max_instances,
                    self._heuristic_demand(scene, service, users_by_service.get(service.service_id, [])),
                ),
            )
        return counts

    def _expand_scene_instances(self, scene, fixed_counts: dict[str, int]) -> tuple[PaperMicroservice, ...]:
        cpu_values = [service.cpu_units for service in scene.services] or [1]
        storage_values = [service.storage_mb for service in scene.services] or [1]
        min_cpu, max_cpu = min(cpu_values), max(cpu_values)
        min_storage, max_storage = min(storage_values), max(storage_values)
        expanded = []
        for service in scene.services:
            cpu_demand = self._scale_to_range(
                value=float(service.cpu_units),
                left=float(min_cpu),
                right=float(max_cpu),
                target_left=float(self.config.microservice_demand_min),
                target_right=float(self.config.microservice_demand_max),
            )
            storage_source = max(service.storage_mb, service.memory_mb)
            storage_demand = self._scale_to_range(
                value=float(storage_source),
                left=float(min_storage),
                right=float(max_storage),
                target_left=float(self.config.microservice_demand_min),
                target_right=float(self.config.microservice_demand_max),
            )
            for instance_index in range(fixed_counts[service.service_id]):
                expanded.append(
                    PaperMicroservice(
                        instance_id=f"{service.service_id}#{instance_index}",
                        logical_service_id=service.service_id,
                        cpu_demand=int(round(cpu_demand)),
                        storage_demand=int(round(storage_demand)),
                    )
                )
        return tuple(expanded)

    def _expand_scene_invocations(
        self,
        scene,
        fixed_counts: dict[str, int],
        instances: tuple[PaperMicroservice, ...],
    ) -> tuple[PaperInvocation, ...]:
        interaction_matrix, service_ids = build_interaction_matrix(scene)
        service_index = {service_id: idx for idx, service_id in enumerate(service_ids)}
        instances_by_service: dict[str, list[PaperMicroservice]] = defaultdict(list)
        for instance in instances:
            instances_by_service[instance.logical_service_id].append(instance)
        invocations: list[PaperInvocation] = []
        for src_service_id in service_ids:
            for dst_service_id in service_ids:
                if src_service_id == dst_service_id:
                    continue
                weight = interaction_matrix[service_index[src_service_id], service_index[dst_service_id]]
                if weight <= 0:
                    continue
                bandwidth = self._scale_to_range(
                    value=float(weight),
                    left=0.0,
                    right=1.0,
                    target_left=float(self.config.invocation_bandwidth_min),
                    target_right=float(self.config.invocation_bandwidth_max),
                )
                left_instances = instances_by_service[src_service_id]
                right_instances = instances_by_service[dst_service_id]
                for src_instance in left_instances:
                    for dst_instance in right_instances:
                        invocations.append(
                            PaperInvocation(
                                src_instance_id=src_instance.instance_id,
                                dst_instance_id=dst_instance.instance_id,
                                bandwidth_demand=max(
                                    self.config.invocation_bandwidth_min,
                                    int(round(bandwidth / max(len(left_instances) * len(right_instances), 1))),
                                ),
                            )
                        )
        return tuple(invocations)

    @staticmethod
    def _scale_to_range(*, value: float, left: float, right: float, target_left: float, target_right: float) -> float:
        if abs(right - left) < 1e-9:
            return (target_left + target_right) / 2.0
        ratio = (value - left) / (right - left)
        return target_left + ratio * (target_right - target_left)

    def _users_by_service(self, scene) -> dict[str, list]:
        job_types = {job.job_type_id: job for job in scene.job_types}
        service_users: dict[str, list] = {service.service_id: [] for service in scene.services}
        for user in scene.users:
            seen = set()
            for task in job_types[user.job_type_id].tasks:
                if task.service_id in seen:
                    continue
                seen.add(task.service_id)
                service_users.setdefault(task.service_id, []).append(user)
        return service_users

    def _heuristic_demand(self, scene, service: ServiceDefinition, users: Iterable) -> int:
        users = tuple(users)
        if not users:
            return 1
        avg_interval = sum(user.interval_ms for user in users) / max(len(users), 1)
        avg_alpha = self._service_alpha(scene, service.service_id)
        arrival_rate = len(users) / max(avg_interval, 1.0)
        processing_ms = 8.0 + service.cpu_units * 4.0 * avg_alpha
        service_rate = 1.0 / max(processing_ms, 1.0)
        return int(np.ceil(arrival_rate / max(service_rate * 0.75, 1e-9)))

    @staticmethod
    def _service_alpha(scene, service_id: str) -> float:
        alphas = [task.alpha for job in scene.job_types for task in job.tasks if task.service_id == service_id]
        return float(sum(alphas) / len(alphas)) if alphas else 1.0

    @staticmethod
    def _fingerprint(**payload) -> str:
        def normalize(value):
            if isinstance(value, tuple):
                return [normalize(item) for item in value]
            if isinstance(value, list):
                return [normalize(item) for item in value]
            if isinstance(value, dict):
                return {key: normalize(val) for key, val in value.items()}
            if hasattr(value, "__dict__"):
                return normalize(value.__dict__)
            if hasattr(value, "__dataclass_fields__"):
                return {key: normalize(getattr(value, key)) for key in value.__dataclass_fields__}
            return value

        canonical = json.dumps(normalize(payload), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
