from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ch3.objectives.evaluation import calculate_static_proxy_breakdown
from foundation.contracts.algorithm import DeploymentPlan
from foundation.utils.seeding import build_rng


@dataclass(frozen=True, slots=True)
class _AlgorithmSettings:
    max_instances_per_service: int = 3


class _BasePlacementAlgorithm:
    def __init__(self, *, name: str, seed: int | None = None, max_instances_per_service: int = 3):
        self.name = name
        self.seed = seed
        self.settings = _AlgorithmSettings(max_instances_per_service=max_instances_per_service)

    def _rng(self, scene):
        seed = self.seed if self.seed is not None else scene.spec.seed
        return build_rng(seed)

    def _empty_node_loads(self, scene) -> dict[int, int]:
        return {node.node_id: 0 for node in scene.edge_nodes}

    def _empty_resource_loads(self, scene) -> dict[int, dict[str, float]]:
        return {
            node.node_id: {"cpu": 0.0, "memory": 0.0, "storage": 0.0}
            for node in scene.edge_nodes
        }

    def _feasible_node_ids(self, scene, node_loads: dict[int, int], resource_loads: dict[int, dict[str, float]], service, count: int) -> list[int]:
        return [
            node.node_id
            for node in scene.edge_nodes
            if self._node_can_fit(
                node=node,
                node_load=node_loads[node.node_id],
                resource_load=resource_loads[node.node_id],
                service=service,
                count=count,
            )
        ]

    @staticmethod
    def _node_can_fit(*, node, node_load: int, resource_load: dict[str, float], service, count: int) -> bool:
        if node_load + count > node.max_containers:
            return False
        limits = {
            "cpu": float(getattr(node, "cpu_capacity_units", 0)),
            "memory": float(getattr(node, "memory_capacity_mb", 0)),
            "storage": float(getattr(node, "storage_capacity_mb", 0)),
        }
        requirements = {
            "cpu": float(service.cpu_units) * count,
            "memory": float(service.memory_mb) * count,
            "storage": float(service.storage_mb) * count,
        }
        return all(limits[key] <= 0.0 or resource_load[key] + requirements[key] <= limits[key] for key in limits)

    def _allocate(
        self,
        scene,
        plan: dict[str, tuple[int, ...]],
        service,
        node_ids: tuple[int, ...],
        node_loads: dict[int, int],
        resource_loads: dict[int, dict[str, float]],
    ) -> None:
        plan[service.service_id] = node_ids
        for node_id in node_ids:
            node_loads[node_id] += 1
            resource_loads[node_id]["cpu"] += float(service.cpu_units)
            resource_loads[node_id]["memory"] += float(service.memory_mb)
            resource_loads[node_id]["storage"] += float(service.storage_mb)

    def _service_user_hops(self, scene, service_id: str) -> list[tuple[int, int]]:
        job_types = {job.job_type_id: job for job in scene.job_types}
        relevant_users = []
        for user in scene.users:
            job = job_types[user.job_type_id]
            if any(task.service_id == service_id for task in job.tasks):
                relevant_users.append(user)
        if not relevant_users:
            return [(node.node_id, 0) for node in scene.edge_nodes]
        scored = []
        for node in scene.edge_nodes:
            total_hops = 0
            for user in relevant_users:
                total_hops += scene.topology.shortest_hops(user.closest_node_id, node.node_id)
            scored.append((node.node_id, total_hops))
        scored.sort(key=lambda item: (item[1], item[0]))
        return scored

    def _candidate_node_groups(
        self,
        scene,
        service,
        node_loads: dict[int, int],
        resource_loads: dict[int, dict[str, float]],
        *,
        max_count: int | None = None,
    ) -> list[tuple[int, ...]]:
        ranked_nodes = [node_id for node_id, _ in self._service_user_hops(scene, service.service_id)]
        candidate_pool = ranked_nodes[: min(len(ranked_nodes), 6)]
        max_group = min(max_count or self.settings.max_instances_per_service, len(candidate_pool))
        groups: list[tuple[int, ...]] = []
        for count in range(1, max_group + 1):
            for node_group in combinations(candidate_pool, count):
                if all(
                    self._node_can_fit(
                        node=next(node for node in scene.edge_nodes if node.node_id == node_id),
                        node_load=node_loads[node_id],
                        resource_load=resource_loads[node_id],
                        service=service,
                        count=node_group.count(node_id),
                    )
                    for node_id in node_group
                ):
                    groups.append(tuple(node_group))
        return groups or tuple((node.node_id,) for node in scene.edge_nodes)

    def _users_by_service(self, scene) -> dict[str, list]:
        job_types = {job.job_type_id: job for job in scene.job_types}
        service_users: dict[str, list] = {service.service_id: [] for service in scene.services}
        for user in scene.users:
            job = job_types[user.job_type_id]
            seen: set[str] = set()
            for task in job.tasks:
                if task.service_id in seen:
                    continue
                seen.add(task.service_id)
                service_users.setdefault(task.service_id, []).append(user)
        return service_users

    @staticmethod
    def _service_alpha(scene, service_id: str) -> float:
        alphas = [task.alpha for job in scene.job_types for task in job.tasks if task.service_id == service_id]
        return float(sum(alphas) / len(alphas)) if alphas else 1.0

    def _heuristic_demand(self, scene, service, users) -> int:
        if not users:
            return 1
        avg_interval = sum(user.interval_ms for user in users) / max(len(users), 1)
        avg_alpha = self._service_alpha(scene, service.service_id)
        arrival_rate = len(users) / max(avg_interval, 1.0)
        processing_ms = 8.0 + service.cpu_units * 4.0 * avg_alpha
        service_rate = 1.0 / max(processing_ms, 1.0)
        demand = int(np.ceil(arrival_rate / max(service_rate * 0.75, 1e-9)))
        return max(1, min(self.settings.max_instances_per_service, demand))

    def _score_plan(self, *, scene, plan: dict[str, tuple[int, ...]]) -> float:
        breakdown = calculate_static_proxy_breakdown(
            scene=scene,
            deployment_plan=DeploymentPlan(placements=plan),
        )
        return breakdown["secondary_objective_score"]


class Chapter3RandomPlacementAlgorithm(_BasePlacementAlgorithm):
    def __init__(self, *, seed: int | None = None, max_instances_per_service: int = 3):
        super().__init__(name="chapter3_random", seed=seed, max_instances_per_service=max_instances_per_service)

    def plan(self, scene) -> DeploymentPlan:
        rng = self._rng(scene)
        plan: dict[str, tuple[int, ...]] = {}
        node_loads = self._empty_node_loads(scene)
        resource_loads = self._empty_resource_loads(scene)
        for service in scene.services:
            ranked = [node_id for node_id, _ in self._service_user_hops(scene, service.service_id)]
            rng.shuffle(ranked)
            instance_count = rng.randint(1, min(self.settings.max_instances_per_service, len(scene.edge_nodes)))
            selected: list[int] = []
            for node_id in ranked:
                node = next(node for node in scene.edge_nodes if node.node_id == node_id)
                if not self._node_can_fit(
                    node=node,
                    node_load=node_loads[node_id],
                    resource_load=resource_loads[node_id],
                    service=service,
                    count=1,
                ):
                    continue
                selected.append(node_id)
                node_loads[node_id] += 1
                resource_loads[node_id]["cpu"] += float(service.cpu_units)
                resource_loads[node_id]["memory"] += float(service.memory_mb)
                resource_loads[node_id]["storage"] += float(service.storage_mb)
                if len(selected) == instance_count:
                    break
            if not selected:
                fallback = min(scene.edge_nodes, key=lambda node: (node_loads[node.node_id], node.node_id))
                selected = [fallback.node_id]
                node_loads[fallback.node_id] += 1
                resource_loads[fallback.node_id]["cpu"] += float(service.cpu_units)
                resource_loads[fallback.node_id]["memory"] += float(service.memory_mb)
                resource_loads[fallback.node_id]["storage"] += float(service.storage_mb)
            plan[service.service_id] = tuple(selected)
        return DeploymentPlan(placements=plan, metadata={"strategy": "random"})


class Chapter3GreedyPlacementAlgorithm(_BasePlacementAlgorithm):
    def __init__(self, *, max_instances_per_service: int = 3):
        super().__init__(name="chapter3_greedy", max_instances_per_service=max_instances_per_service)

    def plan(self, scene) -> DeploymentPlan:
        plan: dict[str, tuple[int, ...]] = {}
        node_loads = self._empty_node_loads(scene)
        resource_loads = self._empty_resource_loads(scene)
        users_by_service = self._users_by_service(scene)
        for service in scene.services:
            demand = self._heuristic_demand(scene, service, users_by_service.get(service.service_id, []))
            best_group = None
            best_score = math.inf
            for candidate in self._candidate_node_groups(scene, service, node_loads, resource_loads, max_count=demand):
                if len(candidate) != demand:
                    continue
                trial = dict(plan)
                trial[service.service_id] = candidate
                score = self._score_plan(scene=scene, plan=trial)
                if score < best_score:
                    best_score = score
                    best_group = candidate
            if best_group is None:
                for candidate in self._candidate_node_groups(scene, service, node_loads, resource_loads, max_count=demand):
                    trial = dict(plan)
                    trial[service.service_id] = candidate
                    score = self._score_plan(scene=scene, plan=trial)
                    if score < best_score:
                        best_score = score
                        best_group = candidate
            assert best_group is not None
            self._allocate(scene, plan, service, best_group, node_loads, resource_loads)
        return DeploymentPlan(placements=plan, metadata={"strategy": "greedy"})


class Chapter3GeneticPlacementAlgorithm(_BasePlacementAlgorithm):
    def __init__(self, *, seed: int | None = None, population_size: int = 12, generations: int = 12, max_instances_per_service: int = 3):
        super().__init__(name="chapter3_genetic", seed=seed, max_instances_per_service=max_instances_per_service)
        self.population_size = population_size
        self.generations = generations

    def plan(self, scene) -> DeploymentPlan:
        rng = self._rng(scene)
        population = [self._random_plan(scene, rng) for _ in range(self.population_size)]
        for _ in range(self.generations):
            population = sorted(population, key=lambda plan: self._score_plan(scene=scene, plan=plan))
            elites = population[: max(2, self.population_size // 4)]
            next_population = list(elites)
            while len(next_population) < self.population_size:
                left = rng.choice(elites)
                right = rng.choice(elites)
                child = self._crossover(scene, left, right, rng)
                if rng.random() < 0.3:
                    child = self._mutate(scene, child, rng)
                next_population.append(child)
            population = next_population
        best = min(population, key=lambda plan: self._score_plan(scene=scene, plan=plan))
        return DeploymentPlan(placements=best, metadata={"strategy": "genetic"})

    def _random_plan(self, scene, rng) -> dict[str, tuple[int, ...]]:
        return Chapter3RandomPlacementAlgorithm(
            seed=rng.randrange(1, 1_000_000),
            max_instances_per_service=self.settings.max_instances_per_service,
        ).plan(scene).placements

    def _crossover(self, scene, left: dict[str, tuple[int, ...]], right: dict[str, tuple[int, ...]], rng) -> dict[str, tuple[int, ...]]:
        plan: dict[str, tuple[int, ...]] = {}
        node_loads = self._empty_node_loads(scene)
        resource_loads = self._empty_resource_loads(scene)
        for service in scene.services:
            candidate = left[service.service_id] if rng.random() < 0.5 else right[service.service_id]
            feasible = tuple(
                node_id
                for node_id in candidate
                if self._node_can_fit(
                    node=next(node for node in scene.edge_nodes if node.node_id == node_id),
                    node_load=node_loads[node_id],
                    resource_load=resource_loads[node_id],
                    service=service,
                    count=1,
                )
            )
            if not feasible:
                feasible = (min(scene.edge_nodes, key=lambda node: (node_loads[node.node_id], node.node_id)).node_id,)
            self._allocate(scene, plan, service, feasible, node_loads, resource_loads)
        return plan

    def _mutate(self, scene, plan: dict[str, tuple[int, ...]], rng) -> dict[str, tuple[int, ...]]:
        mutated = dict(plan)
        target = rng.choice(list(mutated.keys()))
        node_loads = self._empty_node_loads(scene)
        resource_loads = self._empty_resource_loads(scene)
        services_by_id = {service.service_id: service for service in scene.services}
        for service_id, node_ids in mutated.items():
            if service_id == target:
                continue
            for node_id in node_ids:
                node_loads[node_id] += 1
                resource_loads[node_id]["cpu"] += float(services_by_id[service_id].cpu_units)
                resource_loads[node_id]["memory"] += float(services_by_id[service_id].memory_mb)
                resource_loads[node_id]["storage"] += float(services_by_id[service_id].storage_mb)
        users_by_service = self._users_by_service(scene)
        demand = self._heuristic_demand(scene, services_by_id[target], users_by_service.get(target, []))
        candidates = self._candidate_node_groups(scene, services_by_id[target], node_loads, resource_loads, max_count=demand)
        mutated[target] = rng.choice(candidates)
        return mutated


class Chapter3SimulatedAnnealingPlacementAlgorithm(_BasePlacementAlgorithm):
    def __init__(self, *, seed: int | None = None, max_iterations: int = 60, max_instances_per_service: int = 3):
        super().__init__(name="chapter3_simulated_annealing", seed=seed, max_instances_per_service=max_instances_per_service)
        self.max_iterations = max_iterations

    def plan(self, scene) -> DeploymentPlan:
        rng = self._rng(scene)
        current = Chapter3GreedyPlacementAlgorithm(
            max_instances_per_service=self.settings.max_instances_per_service
        ).plan(scene).placements
        current_score = self._score_plan(scene=scene, plan=dict(current))
        best = dict(current)
        best_score = current_score
        temperature = 10.0
        for _ in range(self.max_iterations):
            neighbor = self._neighbor(scene, dict(current), rng)
            neighbor_score = self._score_plan(scene=scene, plan=neighbor)
            delta = neighbor_score - current_score
            if delta < 0 or rng.random() < math.exp(-delta / max(temperature, 1e-6)):
                current = neighbor
                current_score = neighbor_score
                if neighbor_score < best_score:
                    best = dict(neighbor)
                    best_score = neighbor_score
            temperature *= 0.95
        return DeploymentPlan(placements=best, metadata={"strategy": "simulated_annealing"})

    def _neighbor(self, scene, current: dict[str, tuple[int, ...]], rng) -> dict[str, tuple[int, ...]]:
        target = rng.choice(list(current.keys()))
        node_loads = self._empty_node_loads(scene)
        resource_loads = self._empty_resource_loads(scene)
        services_by_id = {service.service_id: service for service in scene.services}
        for service_id, node_ids in current.items():
            if service_id == target:
                continue
            for node_id in node_ids:
                node_loads[node_id] += 1
                resource_loads[node_id]["cpu"] += float(services_by_id[service_id].cpu_units)
                resource_loads[node_id]["memory"] += float(services_by_id[service_id].memory_mb)
                resource_loads[node_id]["storage"] += float(services_by_id[service_id].storage_mb)
        users_by_service = self._users_by_service(scene)
        demand = self._heuristic_demand(scene, services_by_id[target], users_by_service.get(target, []))
        candidates = self._candidate_node_groups(scene, services_by_id[target], node_loads, resource_loads, max_count=demand)
        current[target] = rng.choice(candidates)
        return current


def build_algorithm_suite(*, seed: int | None = None) -> dict[str, object]:
    return {
        "random": Chapter3RandomPlacementAlgorithm(seed=seed, max_instances_per_service=5),
        "greedy": Chapter3GreedyPlacementAlgorithm(max_instances_per_service=5),
        "genetic": Chapter3GeneticPlacementAlgorithm(seed=seed, max_instances_per_service=5),
        "simulated_annealing": Chapter3SimulatedAnnealingPlacementAlgorithm(seed=seed, max_instances_per_service=5),
    }
