from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ch5.algorithms.robust_layer_game import (
    AnalyticNode,
    AnalyticRobustnessEvaluator,
    AnalyticService,
    LayerPlan,
    RobustLayerGame,
    RobustLayerProblem,
    _PlannerState,
    _services_recoverable_from_node,
)


@dataclass(frozen=True)
class RobustnessScenario:
    name: str
    failure_scale: float = 1.0
    recovery_budget_scale: float = 1.0
    cloud_cost_scale: float = 1.0
    edge_cost_scale: float = 1.0
    correlation_scale: float = 1.0


@dataclass(frozen=True)
class _RDMOPolicy:
    robust_weight: float
    cost_weight: float
    guard_weight: float
    risk_bias: float
    reuse_bias: float
    edge_bias: float
    local_rounds: int


@dataclass
class _PolicySolution:
    policy: _RDMOPolicy
    plan: LayerPlan
    objectives: Tuple[float, float, float]
    chapter_score: float


@dataclass
class _Genome:
    policy: _RDMOPolicy
    guard_targets: Dict[str, int]
    node_bundle_choices: Dict[int, Tuple[str, ...]]
    node_focus: Dict[int, float]


@dataclass
class _GenomeSolution:
    genome: _Genome
    plan: LayerPlan
    objectives: Tuple[float, float, float]
    chapter_score: float


class RDMOCacheOptimizer(RobustLayerGame):
    def __init__(
        self,
        problem: RobustLayerProblem,
        seed: int = 42,
        population_size: int = 9,
        generations: int = 6,
        neighborhood_size: int = 3,
    ):
        super().__init__(problem=problem, seed=seed, enable_guard=True, enable_risk=True, method_name="rdmo_cache")
        self.population_size = max(5, int(population_size))
        self.generations = max(2, int(generations))
        self.neighborhood_size = max(2, int(neighborhood_size))
        self._active_policy = _RDMOPolicy(
            robust_weight=0.55,
            cost_weight=0.20,
            guard_weight=0.25,
            risk_bias=0.75,
            reuse_bias=0.55,
            edge_bias=0.60,
            local_rounds=5,
        )
        self._scenario_cache = self.build_robustness_scenarios()
        self._initial_state = self._init_state()
        self._critical_services_order = self._critical_services()
        self._guard_catalog = self._build_guard_target_catalog(self._initial_state)
        self._node_bundle_catalog = self._build_node_bundle_catalog()

    def build_robustness_scenarios(self) -> List[RobustnessScenario]:
        return [
            RobustnessScenario(name="nominal"),
            RobustnessScenario(
                name="correlated_failure",
                failure_scale=1.20,
                recovery_budget_scale=0.90,
                cloud_cost_scale=1.10,
                edge_cost_scale=1.05,
                correlation_scale=1.35,
            ),
            RobustnessScenario(
                name="budget_stress",
                failure_scale=1.10,
                recovery_budget_scale=0.75,
                cloud_cost_scale=1.25,
                edge_cost_scale=1.10,
                correlation_scale=1.10,
            ),
            RobustnessScenario(
                name="cache_pollution",
                failure_scale=1.05,
                recovery_budget_scale=0.85,
                cloud_cost_scale=1.15,
                edge_cost_scale=1.08,
                correlation_scale=1.15,
            ),
        ]

    def solve(self) -> LayerPlan:
        weight_vectors = self._build_weight_vectors(self.population_size)
        neighbors = self._build_neighborhoods(weight_vectors)
        population = [self._evaluate_genome(self._initial_genome(index, weights)) for index, weights in enumerate(weight_vectors)]
        ideal = [min(solution.objectives[index] for solution in population) for index in range(3)]
        archive: List[_GenomeSolution] = list(population)

        for _ in range(self.generations):
            for index, weights in enumerate(weight_vectors):
                left = population[random.randrange(len(population))] if len(population) == 1 else population[neighbors[index][0]]
                right = population[random.randrange(len(population))] if len(population) == 1 else population[neighbors[index][-1]]
                child_genome = self._mutate_genome(self._crossover_genomes(left.genome, right.genome, weights), weights)
                child = self._evaluate_genome(child_genome)
                archive.append(child)
                for obj_index, objective in enumerate(child.objectives):
                    ideal[obj_index] = min(ideal[obj_index], objective)

                for neighbor_index in neighbors[index]:
                    current = population[neighbor_index]
                    if self._tchebycheff(child.objectives, ideal, weight_vectors[neighbor_index]) < self._tchebycheff(
                        current.objectives,
                        ideal,
                        weight_vectors[neighbor_index],
                    ):
                        population[neighbor_index] = child

        best = max(archive, key=lambda solution: solution.chapter_score)
        plan = best.plan
        plan.method = "rdmo_cache"
        return plan

    def sample_plan_signatures(self, limit: int = 8) -> Set[Tuple[Tuple[Tuple[int, Tuple[str, ...]], ...], Tuple[Tuple[str, int], ...], Tuple[Tuple[str, int, int], ...], Tuple[Tuple[int, Tuple[str, ...]], ...]]]:
        signatures = set()
        weight_vectors = self._build_weight_vectors(max(limit, 2))
        for index, weights in enumerate(weight_vectors[:limit]):
            genome = self._initial_genome(index, weights)
            plan = self._decode_genome(genome)
            signatures.add(self._plan_signature(plan))
        return signatures

    def _plan_signature(
        self,
        plan: LayerPlan,
    ) -> Tuple[Tuple[Tuple[int, Tuple[str, ...]], ...], Tuple[Tuple[str, int], ...], Tuple[Tuple[str, int, int], ...], Tuple[Tuple[int, Tuple[str, ...]], ...]]:
        return (
            tuple(sorted((node_id, tuple(sorted(layers))) for node_id, layers in plan.accepted_pushes.items())),
            tuple(sorted(plan.guard_assignments.items())),
            tuple(sorted((transfer.layer_id, transfer.source_node_id, transfer.target_node_id) for transfer in plan.edge_transfers)),
            tuple(sorted((node_id, tuple(sorted(layers))) for node_id, layers in plan.evictions.items())),
        )

    def _build_guard_target_catalog(self, state: _PlannerState) -> Dict[str, List[int]]:
        catalog: Dict[str, List[int]] = {}
        for service in self._critical_services_order:
            candidates = self._build_guard_candidates(service, state)
            unique_targets = []
            seen = set()
            for candidate in sorted(candidates, key=lambda item: float(item["score"]), reverse=True):
                target_node_id = int(candidate["target_node_id"])
                if target_node_id in seen:
                    continue
                seen.add(target_node_id)
                unique_targets.append(target_node_id)
            catalog[service.service_id] = unique_targets[:3]
        return catalog

    def _build_node_bundle_catalog(self) -> Dict[int, List[Tuple[str, ...]]]:
        catalog: Dict[int, List[Tuple[str, ...]]] = {}
        for node_id in sorted(self.problem.nodes):
            services = sorted(
                _services_recoverable_from_node(self.problem, node_id),
                key=self._service_priority,
                reverse=True,
            )
            top_services = services[:4]
            subsets: List[Tuple[str, ...]] = [tuple()]
            for size in range(1, min(3, len(top_services)) + 1):
                for combo in combinations(top_services, size):
                    subsets.append(tuple(sorted(service.service_id for service in combo)))
            subsets = sorted(
                set(subsets),
                key=lambda item: (
                    len(item),
                    sum(max(self.problem.services[sid].criticality, self.problem.services[sid].weight) for sid in item),
                    item,
                ),
                reverse=True,
            )
            catalog[node_id] = subsets
        return catalog

    def _initial_genome(self, index: int, weights: Tuple[float, float, float]) -> _Genome:
        policy = self._initial_policy(weights)
        guard_targets: Dict[str, int] = {}
        for service_index, service in enumerate(self._critical_services_order):
            targets = self._guard_catalog.get(service.service_id, [])
            if not targets:
                guard_targets[service.service_id] = -1
                continue
            target_index = min(len(targets) - 1, (index + service_index) % len(targets))
            if index % 5 == 4 and service_index > 0:
                guard_targets[service.service_id] = -1
            else:
                guard_targets[service.service_id] = targets[target_index]

        node_bundle_choices: Dict[int, Tuple[str, ...]] = {}
        node_focus: Dict[int, float] = {}
        for node_offset, node_id in enumerate(sorted(self.problem.nodes)):
            options = self._node_bundle_catalog.get(node_id, [tuple()])
            option_index = min(len(options) - 1, (index + node_offset) % len(options))
            node_bundle_choices[node_id] = options[option_index]
            node_focus[node_id] = min(1.0, max(0.1, 0.25 + 0.15 * ((index + node_offset) % 4) + 0.30 * weights[0]))

        return _Genome(
            policy=policy,
            guard_targets=guard_targets,
            node_bundle_choices=node_bundle_choices,
            node_focus=node_focus,
        )

    def _crossover_genomes(self, left: _Genome, right: _Genome, weights: Tuple[float, float, float]) -> _Genome:
        policy = self._crossover_policies(left.policy, right.policy, weights)
        guard_targets = {
            service_id: (left.guard_targets.get(service_id, -1) if self.rng.random() < 0.5 else right.guard_targets.get(service_id, -1))
            for service_id in self._guard_catalog
        }
        node_bundle_choices = {
            node_id: (left.node_bundle_choices.get(node_id, tuple()) if self.rng.random() < 0.5 else right.node_bundle_choices.get(node_id, tuple()))
            for node_id in self._node_bundle_catalog
        }
        node_focus = {
            node_id: (left.node_focus.get(node_id, 0.5) + right.node_focus.get(node_id, 0.5)) / 2.0
            for node_id in self.problem.nodes
        }
        return _Genome(policy=policy, guard_targets=guard_targets, node_bundle_choices=node_bundle_choices, node_focus=node_focus)

    def _mutate_genome(self, genome: _Genome, weights: Tuple[float, float, float]) -> _Genome:
        policy = self._mutate_policy(genome.policy, weights)
        guard_targets = dict(genome.guard_targets)
        node_bundle_choices = dict(genome.node_bundle_choices)
        node_focus = dict(genome.node_focus)

        for service_id, targets in self._guard_catalog.items():
            if self.rng.random() < 0.35:
                options = [-1] + list(targets)
                guard_targets[service_id] = self.rng.choice(options)

        for node_id, options in self._node_bundle_catalog.items():
            if self.rng.random() < 0.40 and options:
                node_bundle_choices[node_id] = self.rng.choice(options)
            if self.rng.random() < 0.40:
                node_focus[node_id] = min(1.0, max(0.1, node_focus.get(node_id, 0.5) + self.rng.uniform(-0.20, 0.20)))

        return _Genome(policy=policy, guard_targets=guard_targets, node_bundle_choices=node_bundle_choices, node_focus=node_focus)

    def _evaluate_genome(self, genome: _Genome) -> _GenomeSolution:
        plan = self._decode_genome(genome)
        scenario_metrics = [self._evaluate_under_scenario(plan, scenario) for scenario in self._scenario_cache]

        avg_risk_ready = sum(item["risk_weighted_ready_ratio"] for item in scenario_metrics) / len(scenario_metrics)
        avg_critical_ready = sum(item["critical_ready_ratio"] for item in scenario_metrics) / len(scenario_metrics)
        avg_recoverable = sum(item["recoverable_ratio"] for item in scenario_metrics) / len(scenario_metrics)
        avg_guard = sum(item["guard_coverage_ratio"] for item in scenario_metrics) / len(scenario_metrics)
        worst_ready = min(item["risk_weighted_ready_ratio"] for item in scenario_metrics)
        avg_reconfig = sum(item["reconfiguration_cost"] for item in scenario_metrics) / len(scenario_metrics)
        avg_recovery_cost = sum(item["expected_recovery_cost"] for item in scenario_metrics) / len(scenario_metrics)
        avg_storage = sum(item["storage_cost"] for item in scenario_metrics) / len(scenario_metrics)
        max_cost = max(sum(self.problem.layer_sizes.values()) * max(len(self.problem.nodes), 1), 1.0)
        cost_norm = min(2.0, (avg_reconfig + 0.5 * avg_recovery_cost + 0.10 * avg_storage) / max_cost)

        robust_score = min(1.0, 0.50 * avg_risk_ready + 0.20 * avg_critical_ready + 0.15 * avg_recoverable + 0.15 * worst_ready)
        guard_score = min(1.0, 0.70 * avg_guard + 0.30 * avg_critical_ready)
        objectives = (1.0 - robust_score, cost_norm, 1.0 - guard_score)
        chapter_score = 0.55 * robust_score + 0.20 * guard_score - 0.25 * cost_norm
        return _GenomeSolution(genome=genome, plan=plan, objectives=objectives, chapter_score=chapter_score)

    def _decode_genome(self, genome: _Genome) -> LayerPlan:
        previous = self._active_policy
        self._active_policy = genome.policy
        state = self._init_state()
        try:
            self._apply_genome_guard_choices(state, genome)
            self._apply_genome_bundle_choices(state, genome)
            self._apply_genome_layer_expansion(state, genome)
            self._run_guided_local_refinement(state, genome)
            return LayerPlan(
                method="rdmo_cache",
                proposed_pushes={node_id: set(layers) for node_id, layers in state.accepted_layers.items()},
                accepted_pushes={node_id: set(layers) for node_id, layers in state.accepted_layers.items()},
                edge_transfers=list(state.edge_transfers),
                cloud_pushes={node_id: set(layers) for node_id, layers in state.cloud_pushes.items()},
                evictions={node_id: set(layers) for node_id, layers in state.evictions.items()},
                guard_assignments=dict(state.guard_assignments),
                selected_bundles={service_id: dict(bundle) for service_id, bundle in state.selected_bundles.items()},
                leader_budget_used=state.leader_budget_used,
            )
        finally:
            self._active_policy = previous

    def _apply_genome_guard_choices(self, state: _PlannerState, genome: _Genome) -> None:
        for service in self._critical_services_order:
            target_node_id = genome.guard_targets.get(service.service_id, -1)
            if target_node_id < 0:
                continue
            candidate = self._build_targeted_guard_candidate(service, target_node_id, state)
            if candidate is None:
                candidate = self._best_guard_candidate(service, state)
            if candidate is None:
                continue
            target_node_id = int(candidate["target_node_id"])
            if state.guard_usage.get(target_node_id, 0) >= max(self.problem.nodes[target_node_id].guard_slots, 0):
                continue
            self._apply_candidate(state, candidate)
            state.guard_assignments[service.service_id] = target_node_id
            state.selected_bundles[service.service_id] = {
                "target_node_id": target_node_id,
                "layers": sorted(candidate["layers"]),
                "score": float(candidate.get("score", 0.0)),
                "is_guard": True,
            }
            state.guard_usage[target_node_id] = state.guard_usage.get(target_node_id, 0) + 1
            state.leader_budget_used += int(candidate.get("budget_cost", self.problem.layer_bytes(candidate["layers"])))

    def _build_targeted_guard_candidate(
        self,
        service: AnalyticService,
        target_node_id: int,
        state: _PlannerState,
    ) -> Optional[Dict[str, object]]:
        for candidate in self._build_guard_candidates(service, state):
            if int(candidate["target_node_id"]) == target_node_id:
                return candidate
        return None

    def _best_guard_candidate(self, service: AnalyticService, state: _PlannerState) -> Optional[Dict[str, object]]:
        candidates = self._build_guard_candidates(service, state)
        if not candidates:
            return None
        return max(candidates, key=lambda item: float(item.get("score", 0.0)))

    def _apply_genome_bundle_choices(self, state: _PlannerState, genome: _Genome) -> None:
        ordered_nodes = sorted(self.problem.nodes, key=lambda node_id: genome.node_focus.get(node_id, 0.5), reverse=True)
        for node_id in ordered_nodes:
            service_ids = genome.node_bundle_choices.get(node_id, tuple())
            services = [self.problem.services[sid] for sid in service_ids if sid in self.problem.services]
            if not services:
                continue
            candidate = self._build_joint_bundle_candidate(node_id, services, state)
            if candidate is None:
                continue
            score = self._bundle_subset_score(node_id, services, candidate, state)
            if score <= 0.0:
                continue
            candidate["score"] = score
            self._apply_candidate(state, candidate)
            for service_id in service_ids:
                state.selected_bundles.setdefault(
                    service_id,
                    {
                        "target_node_id": int(candidate["target_node_id"]),
                        "layers": sorted(candidate["layers"]),
                        "score": float(candidate["score"]),
                        "is_guard": False,
                    },
                )

    def _apply_genome_layer_expansion(self, state: _PlannerState, genome: _Genome) -> None:
        for node_id in sorted(self.problem.nodes, key=lambda item: genome.node_focus.get(item, 0.5), reverse=True):
            focus = genome.node_focus.get(node_id, 0.5)
            rounds = max(1, int(round(1 + 2 * focus + genome.policy.robust_weight)))
            for _ in range(rounds):
                best_candidate = None
                best_score = 0.0
                for layer_id in sorted(self._candidate_layers_for_node(node_id)):
                    if layer_id in self._available_layers(node_id, state):
                        continue
                    candidate = self._build_candidate(
                        target_node_id=node_id,
                        layers={layer_id},
                        state=state,
                        protected_layers=set(),
                    )
                    if candidate is None:
                        continue
                    score = self._layer_expansion_score(node_id, layer_id, state, focus) - 0.02 * (
                        candidate["edge_transfer_cost"] + candidate["cloud_pull_cost"] + candidate["eviction_cost"]
                    )
                    if score > best_score:
                        best_score = score
                        candidate["score"] = score
                        best_candidate = candidate
                if best_candidate is None or best_score <= 0.0:
                    break
                self._apply_candidate(state, best_candidate)

    def _layer_expansion_score(self, node_id: int, layer_id: str, state: _PlannerState, focus: float) -> float:
        follower = self._follower_score(node_id, layer_id, state)
        structural = 0.40 * self._layer_reuse_norm(layer_id) + 0.35 * self._neighbor_demand_norm(node_id, layer_id) + 0.25 * self._layer_popularity_norm(layer_id)
        return focus * follower + (1.0 - focus) * structural - 0.05 * self._size_penalty(layer_id)

    def _run_guided_local_refinement(self, state: _PlannerState, genome: _Genome) -> None:
        ordered_nodes = sorted(self.problem.nodes, key=lambda node_id: genome.node_focus.get(node_id, 0.5), reverse=True)
        for node_id in ordered_nodes:
            options = self._node_bundle_catalog.get(node_id, [])[:3]
            best_candidate = None
            best_score = 0.0
            for service_ids in options:
                if not service_ids:
                    continue
                services = [self.problem.services[sid] for sid in service_ids if sid in self.problem.services]
                candidate = self._build_joint_bundle_candidate(node_id, services, state)
                if candidate is None:
                    continue
                score = self._bundle_subset_score(node_id, services, candidate, state)
                if score > best_score:
                    best_score = score
                    candidate["score"] = score
                    best_candidate = candidate
            if best_candidate is None or best_score <= 0.0:
                continue
            self._apply_candidate(state, best_candidate)
            for service_id in best_candidate.get("selected_service_ids", []):
                state.selected_bundles.setdefault(
                    service_id,
                    {
                        "target_node_id": int(best_candidate["target_node_id"]),
                        "layers": sorted(best_candidate["layers"]),
                        "score": float(best_candidate["score"]),
                        "is_guard": False,
                    },
                )

    def _build_weight_vectors(self, count: int) -> List[Tuple[float, float, float]]:
        base = [
            (0.70, 0.20, 0.10),
            (0.60, 0.20, 0.20),
            (0.55, 0.15, 0.30),
            (0.45, 0.25, 0.30),
            (0.40, 0.40, 0.20),
            (0.35, 0.45, 0.20),
            (0.30, 0.30, 0.40),
            (0.25, 0.25, 0.50),
            (0.20, 0.55, 0.25),
        ]
        if count <= len(base):
            return base[:count]
        result = list(base)
        while len(result) < count:
            result.append(random.choice(base))
        return result

    def _build_neighborhoods(self, weights: Sequence[Tuple[float, float, float]]) -> List[List[int]]:
        neighborhoods: List[List[int]] = []
        for index, weight in enumerate(weights):
            ranked = sorted(
                range(len(weights)),
                key=lambda other: math.dist(weight, weights[other]),
            )
            neighborhoods.append(ranked[: self.neighborhood_size])
        return neighborhoods

    def _initial_policy(self, weights: Tuple[float, float, float]) -> _RDMOPolicy:
        robust_weight, cost_weight, guard_weight = weights
        return _RDMOPolicy(
            robust_weight=robust_weight,
            cost_weight=cost_weight,
            guard_weight=guard_weight,
            risk_bias=min(1.0, 0.45 + robust_weight),
            reuse_bias=min(1.0, 0.30 + guard_weight + 0.15 * robust_weight),
            edge_bias=min(1.0, 0.35 + cost_weight + 0.20 * guard_weight),
            local_rounds=max(3, min(7, 3 + int(round(4 * robust_weight + 2 * guard_weight)))),
        )

    def _crossover_policies(
        self,
        left: _RDMOPolicy,
        right: _RDMOPolicy,
        weights: Tuple[float, float, float],
    ) -> _RDMOPolicy:
        return _RDMOPolicy(
            robust_weight=(left.robust_weight + right.robust_weight + weights[0]) / 3.0,
            cost_weight=(left.cost_weight + right.cost_weight + weights[1]) / 3.0,
            guard_weight=(left.guard_weight + right.guard_weight + weights[2]) / 3.0,
            risk_bias=(left.risk_bias + right.risk_bias) / 2.0,
            reuse_bias=(left.reuse_bias + right.reuse_bias) / 2.0,
            edge_bias=(left.edge_bias + right.edge_bias) / 2.0,
            local_rounds=max(2, int(round((left.local_rounds + right.local_rounds) / 2.0))),
        )

    def _mutate_policy(self, policy: _RDMOPolicy, weights: Tuple[float, float, float]) -> _RDMOPolicy:
        def clip(value: float) -> float:
            return min(1.0, max(0.05, value))

        return _RDMOPolicy(
            robust_weight=clip(policy.robust_weight + self.rng.uniform(-0.05, 0.05)),
            cost_weight=clip(policy.cost_weight + self.rng.uniform(-0.05, 0.05)),
            guard_weight=clip(policy.guard_weight + self.rng.uniform(-0.05, 0.05)),
            risk_bias=clip(policy.risk_bias + self.rng.uniform(-0.10, 0.10) + 0.05 * weights[0]),
            reuse_bias=clip(policy.reuse_bias + self.rng.uniform(-0.10, 0.10) + 0.03 * weights[2]),
            edge_bias=clip(policy.edge_bias + self.rng.uniform(-0.10, 0.10) + 0.03 * weights[1]),
            local_rounds=max(2, min(8, policy.local_rounds + self.rng.choice([-1, 0, 1]))),
        )

    def _evaluate_policy(self, policy: _RDMOPolicy) -> _PolicySolution:
        plan = self._decode_policy(policy)
        scenario_metrics = [self._evaluate_under_scenario(plan, scenario) for scenario in self._scenario_cache]

        avg_risk_ready = sum(item["risk_weighted_ready_ratio"] for item in scenario_metrics) / len(scenario_metrics)
        avg_critical_ready = sum(item["critical_ready_ratio"] for item in scenario_metrics) / len(scenario_metrics)
        avg_recoverable = sum(item["recoverable_ratio"] for item in scenario_metrics) / len(scenario_metrics)
        avg_guard = sum(item["guard_coverage_ratio"] for item in scenario_metrics) / len(scenario_metrics)
        worst_ready = min(item["risk_weighted_ready_ratio"] for item in scenario_metrics)
        avg_reconfig = sum(item["reconfiguration_cost"] for item in scenario_metrics) / len(scenario_metrics)
        avg_recovery_cost = sum(item["expected_recovery_cost"] for item in scenario_metrics) / len(scenario_metrics)
        avg_storage = sum(item["storage_cost"] for item in scenario_metrics) / len(scenario_metrics)
        max_cost = max(
            sum(self.problem.layer_sizes.values()) * max(len(self.problem.nodes), 1),
            1.0,
        )
        cost_norm = min(2.0, (avg_reconfig + 0.5 * avg_recovery_cost + 0.10 * avg_storage) / max_cost)

        robust_score = min(1.0, 0.50 * avg_risk_ready + 0.20 * avg_critical_ready + 0.15 * avg_recoverable + 0.15 * worst_ready)
        guard_score = min(1.0, 0.70 * avg_guard + 0.30 * avg_critical_ready)
        objectives = (1.0 - robust_score, cost_norm, 1.0 - guard_score)
        chapter_score = 0.55 * robust_score + 0.20 * guard_score - 0.25 * cost_norm
        return _PolicySolution(policy=policy, plan=plan, objectives=objectives, chapter_score=chapter_score)

    def _decode_policy(self, policy: _RDMOPolicy) -> LayerPlan:
        previous = self._active_policy
        self._active_policy = policy
        try:
            plan = super().solve()
            plan.method = "rdmo_cache"
            return plan
        finally:
            self._active_policy = previous

    def _evaluate_under_scenario(self, plan: LayerPlan, scenario: RobustnessScenario) -> Dict[str, float]:
        problem = copy.deepcopy(self.problem)
        problem.cloud_push_cost_weight *= scenario.cloud_cost_scale
        problem.edge_transfer_cost_weight *= scenario.edge_cost_scale
        for node in problem.nodes.values():
            node.failure_prob = min(0.95, node.failure_prob * scenario.failure_scale)
            node.recovery_budget = max(0, int(node.recovery_budget * scenario.recovery_budget_scale))
            if node.correlated_risk_group and node.correlated_risk_group != f"node-{node.node_id}":
                node.failure_prob = min(0.95, node.failure_prob * scenario.correlation_scale)
        metrics = AnalyticRobustnessEvaluator(problem).evaluate_plan(plan)
        return metrics

    def _tchebycheff(
        self,
        objectives: Tuple[float, float, float],
        ideal: Sequence[float],
        weights: Tuple[float, float, float],
    ) -> float:
        return max(weight * abs(objectives[index] - ideal[index]) for index, weight in enumerate(weights))

    def _scenario_risk_multiplier(self, node_id: int) -> float:
        base_risk = self.problem.nodes[node_id].failure_prob
        scenario_risk = sum(min(0.95, base_risk * scenario.failure_scale) for scenario in self._scenario_cache) / len(
            self._scenario_cache
        )
        return min(1.0, 0.5 * base_risk + 0.5 * scenario_risk)

    def _scenario_cost_multipliers(self) -> Tuple[float, float]:
        edge = sum(scenario.edge_cost_scale for scenario in self._scenario_cache) / len(self._scenario_cache)
        cloud = sum(scenario.cloud_cost_scale for scenario in self._scenario_cache) / len(self._scenario_cache)
        return edge, cloud

    def _service_priority(self, service: AnalyticService) -> float:
        policy = self._active_policy
        service_value = max(service.criticality, service.weight)
        popularity = service.popularity if service.popularity > 0 else service.weight
        risk = self._scenario_risk_multiplier(service.primary_node_id)
        return (
            (0.55 + 0.20 * policy.robust_weight) * service_value * risk * policy.risk_bias
            + (0.20 + 0.10 * policy.guard_weight) * service_value
            + (0.10 + 0.10 * policy.reuse_bias) * popularity
        )

    def _build_guard_candidates(
        self,
        service: AnalyticService,
        state: _PlannerState,
    ) -> List[Dict[str, object]]:
        policy = self._active_policy
        primary_node = self.problem.nodes[service.primary_node_id]
        built: List[Dict[str, object]] = []
        for target_node_id in sorted(primary_node.neighbors):
            if target_node_id == service.primary_node_id:
                continue
            target_node = self.problem.nodes.get(target_node_id)
            if target_node is None or not AnalyticRobustnessEvaluator._node_can_host(target_node, service):
                continue
            if state.guard_usage.get(target_node_id, 0) >= max(target_node.guard_slots, 0):
                continue

            available_layers = self._available_layers(target_node_id, state)
            missing_layers = service.required_layers - available_layers
            candidate = self._build_candidate(
                target_node_id=target_node_id,
                layers=missing_layers,
                state=state,
                protected_layers=service.required_layers,
            )
            if candidate is None:
                continue

            cost = (
                candidate["edge_transfer_cost"] + candidate["cloud_pull_cost"] + candidate["eviction_cost"]
            )
            service_bytes = max(self.problem.total_service_image_bytes(service), 1)
            support_ratio = self._bundle_support_ratio(service, target_node_id, state)
            readiness_gain = 1.0 if not missing_layers else 1.0 / max(len(missing_layers), 1)
            reuse_bonus = self._bundle_reuse_norm(missing_layers or service.required_layers)
            normalized_cost = cost / service_bytes
            backup_quality = self._robust_backup_quality(service.primary_node_id, target_node_id)
            score = (
                (0.30 + 0.25 * policy.robust_weight) * readiness_gain
                + (0.15 + 0.20 * policy.guard_weight) * self._service_criticality_norm(service)
                + 0.15 * support_ratio
                + (0.05 + 0.10 * policy.reuse_bias) * reuse_bonus
                + 0.20 * backup_quality
                - (0.10 + 0.20 * policy.cost_weight) * normalized_cost
                - 0.20 * self._robust_correlated_failure_penalty(service, target_node_id)
            )
            if score <= 0.0:
                continue
            candidate["score"] = score
            candidate["budget_cost"] = self.problem.layer_bytes(candidate["layers"])
            built.append(candidate)
        return built

    def _robust_backup_quality(self, primary_node_id: int, target_node_id: int) -> float:
        target = self.problem.nodes[target_node_id]
        values: List[float] = []
        for scenario in self._scenario_cache:
            failure_prob = min(0.95, target.failure_prob * scenario.failure_scale)
            quality = max(0.0, 1.0 - failure_prob)
            if self.problem.nodes[primary_node_id].correlated_risk_group == target.correlated_risk_group:
                quality *= max(0.0, 1.0 - 0.45 * scenario.correlation_scale)
            values.append(quality)
        return sum(values) / len(values)

    def _robust_correlated_failure_penalty(self, service: AnalyticService, target_node_id: int) -> float:
        primary = self.problem.nodes[service.primary_node_id]
        target = self.problem.nodes[target_node_id]
        if primary.correlated_risk_group != target.correlated_risk_group:
            return 0.0
        return sum(0.5 * scenario.correlation_scale for scenario in self._scenario_cache) / len(self._scenario_cache)

    def _run_follower_best_responses(self, state: _PlannerState) -> None:
        for _ in range(self._active_policy.local_rounds):
            changed = False
            for node_id in sorted(self.problem.nodes):
                candidate = self._solve_node_bundle_packing(node_id, state)
                if candidate is None:
                    continue
                before_budget = state.remaining_budget
                before_layers = set(state.current_cached_layers[node_id])
                self._apply_candidate(state, candidate)
                if state.remaining_budget != before_budget or state.current_cached_layers[node_id] != before_layers:
                    changed = True
            before_budget = state.remaining_budget
            self._greedy_fill_shared_layers(state)
            if state.remaining_budget != before_budget:
                changed = True
            if not changed:
                break

    def _bundle_subset_score(
        self,
        node_id: int,
        services: Sequence[AnalyticService],
        candidate: Mapping[str, object],
        state: _PlannerState,
    ) -> float:
        policy = self._active_policy
        new_layers = set(candidate["layers"])
        available_after = self._available_layers(node_id, state) | new_layers
        added_bytes = self.problem.layer_bytes(new_layers)
        cost = candidate["edge_transfer_cost"] + candidate["cloud_pull_cost"] + candidate["eviction_cost"]
        if added_bytes <= 0:
            return 0.0

        reuse_bonus = self._bundle_reuse_norm(new_layers)
        total = 0.0
        for service in services:
            before_missing = service.required_layers - self._available_layers(node_id, state)
            after_missing = service.required_layers - available_after
            if len(after_missing) >= len(before_missing):
                continue
            completion_gain = 1.0 if not after_missing else 0.0
            partial_gain = 1.0 - len(after_missing) / max(len(before_missing), 1)
            critical_support = self._service_criticality_norm(service)
            demand = min(self._service_demand(service) / max(self.max_layer_popularity, 1.0), 1.0)
            robust_risk = self._scenario_risk_multiplier(service.primary_node_id)
            total += (
                robust_risk
                * (
                    (0.30 + 0.20 * policy.robust_weight) * (completion_gain + 0.5 * partial_gain)
                    + (0.10 + 0.20 * policy.guard_weight) * critical_support
                    + 0.15 * demand
                    + (0.05 + 0.15 * policy.reuse_bias) * reuse_bonus
                )
            )

        size_penalty = added_bytes / max(sum(self.problem.extra_cache_capacity(nid) for nid in self.problem.nodes), 1)
        storage_pressure = (
            self.problem.layer_bytes(
                self.problem.initial_cached_layers(node_id) | set(state.current_cached_layers[node_id]) | new_layers
            )
            / max(self.problem.extra_cache_capacity(node_id), 1)
        )
        eviction_penalty = candidate["eviction_cost"] / max(cost, 1.0)
        reconfig_penalty = cost / max(sum(self.problem.layer_sizes.values()), 1)

        return (
            total
            - (0.10 + 0.15 * policy.cost_weight) * size_penalty
            - 0.15 * max(0.0, storage_pressure - 1.0)
            - 0.10 * eviction_penalty
            - (0.05 + 0.15 * policy.cost_weight) * reconfig_penalty
        )

    def _select_supply_action(
        self,
        layer_id: str,
        target_node_id: int,
        state: _PlannerState,
    ) -> Tuple[str, Optional[int]]:
        policy = self._active_policy
        edge_multiplier, cloud_multiplier = self._scenario_cost_multipliers()
        best_edge_source: Optional[int] = None
        best_edge_cost = float("inf")

        for source_node_id in sorted(self.problem.nodes):
            if source_node_id == target_node_id:
                continue
            if layer_id not in self.problem.initial_available_layers(source_node_id):
                continue
            edge_cost = self.problem.edge_transfer_cost(source_node_id, target_node_id, layer_id) * edge_multiplier
            if edge_cost < best_edge_cost:
                best_edge_cost = edge_cost
                best_edge_source = source_node_id

        cloud_cost = self.problem.cloud_push_cost(layer_id) * cloud_multiplier
        effective_edge = best_edge_cost * (1.0 - 0.20 * policy.edge_bias)
        effective_cloud = cloud_cost * (1.0 - 0.10 * policy.cost_weight)
        if best_edge_source is not None and effective_edge <= effective_cloud:
            return "edge", best_edge_source
        return "cloud", None

    def _follower_score(self, node_id: int, layer_id: str, state: _PlannerState) -> float:
        policy = self._active_policy
        score = 0.0
        current_layers = self._available_layers(node_id, state)

        for service in self.problem.services.values():
            if node_id not in self.problem.nodes[service.primary_node_id].neighbors:
                continue
            if layer_id not in service.required_layers:
                continue
            before_missing = service.required_layers - current_layers
            after_missing = before_missing - {layer_id}
            if len(before_missing) == len(after_missing):
                continue

            completion_gain = 3.0 if not after_missing else 0.0
            neighbor_gain = 1.0 / max(len(before_missing), 1)
            risk_multiplier = self._scenario_risk_multiplier(service.primary_node_id)
            service_value = max(service.criticality, service.weight)
            score += service_value * risk_multiplier * (
                (1.0 + 0.20 * policy.robust_weight) * completion_gain
                + neighbor_gain
                + (0.10 + 0.20 * policy.reuse_bias) * self.layer_reuse.get(layer_id, 0)
            )

        return score - 0.03 * self._size_penalty(layer_id)
