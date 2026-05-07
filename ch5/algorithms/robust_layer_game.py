from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple

import math
import random

import numpy as np


def _normalize_layer_mapping(mapping: Optional[Mapping[int, Iterable[str]]]) -> Dict[int, Set[str]]:
    if not mapping:
        return {}
    return {int(node_id): set(layers) for node_id, layers in mapping.items() if layers}


def _normalize_guard_mapping(mapping: Optional[Mapping[str, int]]) -> Dict[str, int]:
    if not mapping:
        return {}
    return {str(service_id): int(node_id) for service_id, node_id in mapping.items()}


@dataclass(frozen=True)
class EdgeTransfer:
    layer_id: str
    source_node_id: int
    target_node_id: int


@dataclass
class AnalyticNode:
    node_id: int
    neighbors: Set[int]
    cache_capacity: int
    failure_prob: float
    recovery_budget: int
    resident_layers: Set[str] = field(default_factory=set)
    initial_cached_layers: Set[str] = field(default_factory=set)
    base_cached_layers: Set[str] = field(default_factory=set)
    free_cpu: float = float("inf")
    free_memory: float = float("inf")
    free_storage: float = float("inf")
    risk_score: float = 0.0
    guard_slots: int = 1
    correlated_risk_group: str = ""
    node_type: str = "standard"
    alpha: float = 0.6

    def __post_init__(self) -> None:
        self.neighbors = set(self.neighbors)
        self.resident_layers = set(self.resident_layers)
        self.initial_cached_layers = set(self.initial_cached_layers)
        self.base_cached_layers = set(self.base_cached_layers)
        self.correlated_risk_group = str(self.correlated_risk_group or f"node-{self.node_id}")
        if self.base_cached_layers and not self.resident_layers and not self.initial_cached_layers:
            self.resident_layers = set(self.base_cached_layers)


@dataclass
class AnalyticService:
    service_id: str
    required_layers: Set[str]
    primary_node_id: int
    weight: float = 1.0
    cpu_required: float = 0.0
    memory_required: float = 0.0
    storage_required: float = 0.0
    popularity: float = 0.0
    criticality: float = 0.0
    fault_exposure: float = 0.0
    is_critical: bool = False
    dependencies: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.required_layers = set(self.required_layers)
        if self.criticality <= 0.0:
            self.criticality = max(self.weight, 0.0)


@dataclass
class LayerPlan:
    method: str
    proposed_pushes: Dict[int, Set[str]] = field(default_factory=dict)
    accepted_pushes: Dict[int, Set[str]] = field(default_factory=dict)
    edge_transfers: List[EdgeTransfer] = field(default_factory=list)
    cloud_pushes: Dict[int, Set[str]] = field(default_factory=dict)
    evictions: Dict[int, Set[str]] = field(default_factory=dict)
    guard_assignments: Dict[str, int] = field(default_factory=dict)
    selected_bundles: Dict[str, Dict[str, object]] = field(default_factory=dict)
    leader_budget_used: int = 0

    def __post_init__(self) -> None:
        self.proposed_pushes = _normalize_layer_mapping(self.proposed_pushes)
        self.accepted_pushes = _normalize_layer_mapping(self.accepted_pushes)
        self.cloud_pushes = _normalize_layer_mapping(self.cloud_pushes)
        self.evictions = _normalize_layer_mapping(self.evictions)
        self.guard_assignments = _normalize_guard_mapping(self.guard_assignments)
        self.selected_bundles = {str(service_id): dict(bundle) for service_id, bundle in self.selected_bundles.items()}
        self.leader_budget_used = int(self.leader_budget_used or 0)
        self.edge_transfers = [
            transfer if isinstance(transfer, EdgeTransfer) else EdgeTransfer(*transfer)
            for transfer in self.edge_transfers
        ]
        if self.accepted_pushes and not self.cloud_pushes and not self.edge_transfers:
            self.cloud_pushes = {node_id: set(layers) for node_id, layers in self.accepted_pushes.items()}
        if not self.accepted_pushes and (self.cloud_pushes or self.edge_transfers):
            merged = {node_id: set(layers) for node_id, layers in self.cloud_pushes.items()}
            for transfer in self.edge_transfers:
                merged.setdefault(transfer.target_node_id, set()).add(transfer.layer_id)
            self.accepted_pushes = merged


@dataclass
class RobustLayerProblem:
    layer_sizes: Dict[str, int]
    nodes: Dict[int, AnalyticNode]
    services: Dict[str, AnalyticService]
    push_budget: Optional[int] = None
    cloud_assist_beta: float = 0.6
    storage_penalty_weight: float = 0.15
    push_penalty_weight: float = 0.15
    recovery_penalty_weight: float = 0.35
    edge_transfer_costs: Dict[Tuple[int, int], float] = field(default_factory=dict)
    cloud_push_cost_weight: float = 1.0
    edge_transfer_cost_weight: float = 0.6
    eviction_cost_weight: float = 0.05
    guard_budget_count: Optional[int] = None
    conflict_layers: Dict[str, Set[str]] = field(default_factory=dict)
    service_dependencies: Dict[str, List[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.layer_sizes = {str(layer): int(size) for layer, size in self.layer_sizes.items()}
        self.nodes = {int(node_id): node for node_id, node in self.nodes.items()}
        self.services = {str(service_id): service for service_id, service in self.services.items()}
        self.edge_transfer_costs = {
            (int(source), int(target)): float(cost)
            for (source, target), cost in self.edge_transfer_costs.items()
        }
        if self.push_budget is None:
            self.push_budget = sum(self.extra_cache_capacity(node_id) for node_id in self.nodes)
        if self.guard_budget_count is None:
            self.guard_budget_count = max(1, (len(self.services) + 4) // 5) if self.services else 0

    def has_conflict(self, node_id: int, layer_id: str, current_layers: Set[str]) -> bool:
        """Check if placing layer_id on node_id conflicts with existing layers."""
        conflicts = self.conflict_layers.get(layer_id, set())
        return bool(conflicts & current_layers)

    def layer_bytes(self, layers: Iterable[str]) -> int:
        return sum(self.layer_sizes.get(layer, 0) for layer in layers)

    def extra_cache_capacity(self, node_id: int) -> int:
        return max(0, int(self.nodes[node_id].cache_capacity))

    def resident_layers(self, node_id: int) -> Set[str]:
        return set(self.nodes[node_id].resident_layers)

    def initial_cached_layers(self, node_id: int) -> Set[str]:
        return set(self.nodes[node_id].initial_cached_layers)

    def initial_available_layers(self, node_id: int) -> Set[str]:
        return self.resident_layers(node_id) | self.initial_cached_layers(node_id)

    def initial_cached_bytes(self, node_id: int) -> int:
        return self.layer_bytes(self.nodes[node_id].initial_cached_layers)

    def total_initial_cached_bytes(self) -> int:
        return sum(self.initial_cached_bytes(node_id) for node_id in self.nodes)

    def total_service_image_bytes(self, service: AnalyticService) -> int:
        return self.layer_bytes(service.required_layers)

    def total_scenario_weight(self) -> float:
        return sum(
            service.weight * self.nodes[service.primary_node_id].failure_prob
            for service in self.services.values()
        )

    def edge_transfer_cost(self, source_node_id: int, target_node_id: int, layer_id: str) -> float:
        base_cost = self.edge_transfer_costs.get((source_node_id, target_node_id))
        if base_cost is None:
            base_cost = self.edge_transfer_costs.get((target_node_id, source_node_id), 1.0)
        return self.layer_sizes.get(layer_id, 0) * self.edge_transfer_cost_weight * max(base_cost, 0.0)

    def cloud_push_cost(self, layer_id: str) -> float:
        return self.layer_sizes.get(layer_id, 0) * self.cloud_push_cost_weight

    def eviction_cost(self, layer_id: str) -> float:
        return self.layer_sizes.get(layer_id, 0) * self.eviction_cost_weight


class AnalyticRobustnessEvaluator:
    def __init__(self, problem: RobustLayerProblem):
        self.problem = problem

    def _backup_quality(self, primary_node_id: int, target_node_id: int) -> float:
        target = self.problem.nodes[target_node_id]
        backup_reliability = max(0.0, 1.0 - target.failure_prob) ** 2
        corr_penalty = 0.65 if self.problem.nodes[primary_node_id].correlated_risk_group == target.correlated_risk_group else 0.0
        return max(0.0, backup_reliability * (1.0 - corr_penalty))

    def _compute_service_recovery(
        self,
        plan: LayerPlan,
    ) -> Tuple[Dict[int, Set[str]], Dict[str, float], Dict[int, Set[str]], Dict[str, Dict[str, float]]]:
        final_cached_layers, flow_stats = self._apply_plan(plan)
        final_layers = {
            node_id: self.problem.resident_layers(node_id) | final_cached_layers[node_id]
            for node_id in self.problem.nodes
        }

        svc_recovery: Dict[str, Dict[str, float]] = {}
        for service in self.problem.services.values():
            svc_recovery[service.service_id] = self._evaluate_service_recovery(
                service, final_layers, plan,
            )

        self._apply_cascading_failures(svc_recovery)
        return final_cached_layers, flow_stats, final_layers, svc_recovery

    def evaluate_plan(self, plan: LayerPlan) -> Dict[str, float]:
        final_cached_layers, flow_stats, _final_layers, svc_recovery = self._compute_service_recovery(plan)

        ready_count = 0
        guard_count = 0
        cloud_count = 0
        recoverable_count = 0
        robustness_benefit = 0.0
        expected_recovery_cost = 0.0
        critical_total = 0
        critical_recoverable = 0.0
        critical_ready = 0.0
        critical_guarded = 0.0
        risk_ready_weight = 0.0
        risk_total_weight = 0.0

        for service in self.problem.services.values():
            recovery = svc_recovery[service.service_id]
            if recovery["mode"] in {"guard", "ready"}:
                ready_count += 1
                recoverable_count += 1
                if recovery["mode"] == "guard":
                    guard_count += 1
            elif recovery["mode"] == "cloud":
                cloud_count += 1
                recoverable_count += 1

            scenario_weight = service.weight * self.problem.nodes[service.primary_node_id].failure_prob
            robustness_benefit += scenario_weight * recovery["benefit"]
            expected_recovery_cost += scenario_weight * recovery["recovery_cost"]

            if self._is_critical_service(service):
                critical_total += 1
                if recovery["mode"] in {"guard", "ready"}:
                    critical_ready += recovery["quality"]
                if recovery["mode"] in {"guard"}:
                    critical_guarded += recovery["quality"]
                if recovery["mode"] in {"guard", "ready", "cloud"}:
                    critical_recoverable += recovery["quality"]

            risk_weight = self._service_risk_weight(service)
            risk_total_weight += risk_weight
            if recovery["mode"] in {"guard", "ready"}:
                risk_ready_weight += risk_weight * recovery["quality"]

        service_count = max(len(self.problem.services), 1)
        storage_cost = float(sum(self.problem.layer_bytes(layers) for layers in final_cached_layers.values()))
        initial_cached_bytes = max(float(self.problem.total_initial_cached_bytes()), 1.0)
        added_bytes = float(flow_stats["edge_transfer_bytes"] + flow_stats["cloud_push_bytes"])

        metrics = {
            "method": plan.method,
            "service_count": float(service_count),
            "recoverable_ratio": recoverable_count / service_count,
            "layer_ready_ratio": ready_count / service_count,
            "neighbor_recovery_ratio": ready_count / recoverable_count if recoverable_count else 0.0,
            "cloud_assisted_recovery_ratio": cloud_count / recoverable_count if recoverable_count else 0.0,
            "guard_coverage_ratio": critical_guarded / critical_total if critical_total else 0.0,
            "critical_ready_ratio": critical_ready / critical_total if critical_total else 0.0,
            "risk_weighted_ready_ratio": risk_ready_weight / risk_total_weight if risk_total_weight else 0.0,
            "critical_service_survivability": (
                critical_recoverable / critical_total if critical_total else 0.0
            ),
            "robustness_benefit": robustness_benefit,
            "expected_recovery_cost": expected_recovery_cost,
            "storage_cost": storage_cost,
            "push_cost": float(flow_stats["cloud_pull_cost"]),
            "cloud_pull_cost": float(flow_stats["cloud_pull_cost"]),
            "edge_transfer_cost": float(flow_stats["edge_transfer_cost"]),
            "eviction_cost": float(flow_stats["eviction_cost"]),
            "reconfiguration_cost": float(
                flow_stats["cloud_pull_cost"] + flow_stats["edge_transfer_cost"] + flow_stats["eviction_cost"]
            ),
            "state_reuse_ratio": float(flow_stats["retained_initial_bytes"]) / initial_cached_bytes,
            "edge_reuse_ratio": float(flow_stats["edge_transfer_bytes"]) / added_bytes if added_bytes else 0.0,
            "cloud_pull_ratio": float(flow_stats["cloud_push_bytes"]) / added_bytes if added_bytes else 0.0,
            "eviction_ratio": float(flow_stats["evicted_bytes"]) / initial_cached_bytes,
            "capacity_violation_bytes": float(flow_stats["capacity_violation_bytes"]),
        }
        metrics["robustness_cost_score"] = self._compute_score(metrics)
        return metrics

    def sample_single_node_failures(
        self,
        plan: LayerPlan,
        trials: int = 2000,
        seed: int = 42,
    ) -> Dict[str, float]:
        """Monte Carlo validation under single-node fault injection.

        Each trial samples one service-hosting primary node according to its nominal
        failure probability and evaluates the recovery modes of services hosted on
        that node. The goal is not to replace the analytic score, but to provide a
        more direct fault-injection style validation of recovery outcomes.
        """
        _final_cached_layers, _flow_stats, _final_layers, svc_recovery = self._compute_service_recovery(plan)

        services_by_node: Dict[int, List[AnalyticService]] = {}
        for service in self.problem.services.values():
            services_by_node.setdefault(service.primary_node_id, []).append(service)

        node_ids = [nid for nid, services in services_by_node.items() if services]
        if not node_ids or trials <= 0:
            return {
                "sampled_success_rate": 0.0,
                "sampled_fast_recovery_rate": 0.0,
                "sampled_guard_recovery_rate": 0.0,
                "sampled_cloud_assist_rate": 0.0,
                "sampled_unrecoverable_rate": 0.0,
                "sampled_critical_success_rate": 0.0,
                "sampled_mean_recovery_cost_bytes": 0.0,
                "sampled_mean_recovery_cost_mb": 0.0,
                "sampled_avg_affected_services": 0.0,
            }

        probs = np.array([max(self.problem.nodes[nid].failure_prob, 1e-12) for nid in node_ids], dtype=float)
        probs = probs / probs.sum()
        rng = np.random.default_rng(seed)

        affected_samples = 0
        critical_samples = 0
        success_count = 0
        fast_count = 0
        guard_count = 0
        cloud_count = 0
        unrecoverable_count = 0
        critical_success_count = 0
        total_recovery_cost = 0.0

        sampled_nodes = rng.choice(node_ids, size=trials, replace=True, p=probs)
        for node_id in sampled_nodes:
            affected_services = services_by_node.get(int(node_id), [])
            affected_samples += len(affected_services)
            for service in affected_services:
                recovery = svc_recovery[service.service_id]
                mode = recovery["mode"]
                if mode != "unrecoverable":
                    success_count += 1
                if mode in {"guard", "ready"}:
                    fast_count += 1
                if mode == "guard":
                    guard_count += 1
                elif mode == "cloud":
                    cloud_count += 1
                elif mode == "unrecoverable":
                    unrecoverable_count += 1

                if self._is_critical_service(service):
                    critical_samples += 1
                    if mode != "unrecoverable":
                        critical_success_count += 1

                total_recovery_cost += float(recovery["recovery_cost"])

        denom = max(affected_samples, 1)
        critical_denom = max(critical_samples, 1)
        mb = 1024.0 * 1024.0
        return {
            "sampled_success_rate": success_count / denom,
            "sampled_fast_recovery_rate": fast_count / denom,
            "sampled_guard_recovery_rate": guard_count / denom,
            "sampled_cloud_assist_rate": cloud_count / denom,
            "sampled_unrecoverable_rate": unrecoverable_count / denom,
            "sampled_critical_success_rate": critical_success_count / critical_denom,
            "sampled_mean_recovery_cost_bytes": total_recovery_cost / denom,
            "sampled_mean_recovery_cost_mb": total_recovery_cost / denom / mb,
            "sampled_avg_affected_services": affected_samples / max(trials, 1),
        }

    def _critical_threshold(self) -> float:
        if not self.problem.services:
            return 0.0
        if any(service.criticality > 0.0 for service in self.problem.services.values()):
            weights = sorted(service.criticality for service in self.problem.services.values())
        else:
            weights = sorted(service.weight for service in self.problem.services.values())
        pivot = max(0, len(weights) - max(1, len(weights) // 3))
        return weights[pivot]

    def _is_critical_service(self, service: AnalyticService) -> bool:
        if any(item.is_critical for item in self.problem.services.values()):
            return bool(service.is_critical)
        return service.criticality >= self._critical_threshold()

    def _service_risk_weight(self, service: AnalyticService) -> float:
        primary_risk = self.problem.nodes[service.primary_node_id].failure_prob
        return max(service.criticality, service.weight, 1e-9) * primary_risk

    def _apply_plan(self, plan: LayerPlan) -> Tuple[Dict[int, Set[str]], Dict[str, float]]:
        final_cached_layers = {
            node_id: self.problem.initial_cached_layers(node_id)
            for node_id in self.problem.nodes
        }
        flow_stats = {
            "edge_transfer_bytes": 0.0,
            "cloud_push_bytes": 0.0,
            "evicted_bytes": 0.0,
            "retained_initial_bytes": 0.0,
            "edge_transfer_cost": 0.0,
            "cloud_pull_cost": 0.0,
            "eviction_cost": 0.0,
            "capacity_violation_bytes": 0.0,
        }

        for node_id, layers in plan.evictions.items():
            cached_layers = final_cached_layers.setdefault(node_id, set())
            removable = cached_layers.intersection(layers)
            for layer_id in removable:
                cached_layers.remove(layer_id)
                layer_size = self.problem.layer_sizes.get(layer_id, 0)
                flow_stats["evicted_bytes"] += layer_size
                flow_stats["eviction_cost"] += self.problem.eviction_cost(layer_id)

        for transfer in plan.edge_transfers:
            target_cached = final_cached_layers.setdefault(transfer.target_node_id, set())
            if transfer.layer_id in target_cached or transfer.layer_id in self.problem.resident_layers(transfer.target_node_id):
                continue
            if transfer.layer_id not in self.problem.initial_available_layers(transfer.source_node_id):
                continue
            target_cached.add(transfer.layer_id)
            layer_size = self.problem.layer_sizes.get(transfer.layer_id, 0)
            flow_stats["edge_transfer_bytes"] += layer_size
            flow_stats["edge_transfer_cost"] += self.problem.edge_transfer_cost(
                transfer.source_node_id, transfer.target_node_id, transfer.layer_id
            )

        effective_cloud_pushes = {node_id: set(layers) for node_id, layers in plan.cloud_pushes.items()}
        for node_id, layers in plan.accepted_pushes.items():
            effective_cloud_pushes.setdefault(node_id, set()).update(layers)

        for node_id, layers in effective_cloud_pushes.items():
            target_cached = final_cached_layers.setdefault(node_id, set())
            for layer_id in layers:
                if layer_id in target_cached or layer_id in self.problem.resident_layers(node_id):
                    continue
                target_cached.add(layer_id)
                layer_size = self.problem.layer_sizes.get(layer_id, 0)
                flow_stats["cloud_push_bytes"] += layer_size
                flow_stats["cloud_pull_cost"] += self.problem.cloud_push_cost(layer_id)

        for node_id, cached_layers in final_cached_layers.items():
            retained = cached_layers.intersection(self.problem.initial_cached_layers(node_id))
            flow_stats["retained_initial_bytes"] += self.problem.layer_bytes(retained)
            overflow = self.problem.layer_bytes(cached_layers) - self.problem.extra_cache_capacity(node_id)
            if overflow > 0:
                flow_stats["capacity_violation_bytes"] += overflow

        return final_cached_layers, flow_stats

    def _evaluate_service_recovery(
        self,
        service: AnalyticService,
        final_layers: Mapping[int, Set[str]],
        plan: LayerPlan,
    ) -> Dict[str, float]:
        primary_node = self.problem.nodes[service.primary_node_id]
        guard_target = plan.guard_assignments.get(service.service_id)
        best_guard: Optional[Tuple[float, int]] = None
        best_ready: Optional[Tuple[float, int]] = None
        best_cloud: Optional[Tuple[float, int, int]] = None

        for neighbor_id in sorted(primary_node.neighbors):
            node = self.problem.nodes.get(neighbor_id)
            if node is None or not self._node_can_host(node, service):
                continue

            node_layers = final_layers.get(neighbor_id, set())
            missing_layers = service.required_layers - node_layers
            missing_bytes = self.problem.layer_bytes(missing_layers)

            if not missing_layers:
                quality = self._backup_quality(service.primary_node_id, neighbor_id)
                candidate = (quality, neighbor_id)
                if guard_target == neighbor_id:
                    if best_guard is None or candidate > best_guard:
                        best_guard = candidate
                if best_ready is None or candidate > best_ready:
                    best_ready = candidate
                continue

            if missing_bytes <= node.recovery_budget:
                quality = 0.7 * self._backup_quality(service.primary_node_id, neighbor_id)
                candidate = (quality, -missing_bytes, neighbor_id)
                if best_cloud is None or candidate > best_cloud:
                    best_cloud = candidate

        if best_guard is not None:
            quality = min(1.0, best_guard[0])
            return {
                "mode": "guard",
                "benefit": 1.1 * quality,
                "recovery_cost": 0.0,
                "quality": quality,
                "target_node_id": best_guard[1],
            }
        if best_ready is not None:
            quality = 0.85 * best_ready[0]
            return {
                "mode": "ready",
                "benefit": 1.0 * quality,
                "recovery_cost": 0.0,
                "quality": quality,
                "target_node_id": best_ready[1],
            }
        if best_cloud is not None:
            quality = 0.60 * best_cloud[0]
            return {
                "mode": "cloud",
                "benefit": self.problem.cloud_assist_beta * quality,
                "recovery_cost": float(-best_cloud[1]),
                "quality": quality,
                "target_node_id": best_cloud[2],
            }

        return {
            "mode": "unrecoverable",
            "benefit": 0.0,
            "recovery_cost": float(self.problem.total_service_image_bytes(service)),
            "quality": 0.0,
            "target_node_id": -1,
        }

    def _apply_cascading_failures(
        self,
        svc_recovery: Dict[str, Dict[str, float]],
    ) -> None:
        """If an upstream dependency is unrecoverable, cascade failure downstream.

        Uses topological traversal: any service whose dependency is unrecoverable
        gets its recovery downgraded with a 0.7x quality penalty per failed dep.
        """
        deps = self.problem.service_dependencies
        if not deps:
            return

        dep_failed: Dict[str, bool] = {}
        visiting: Set[str] = set()

        def _is_chain_failed(sid: str) -> bool:
            if sid in dep_failed:
                return dep_failed[sid]
            if sid in visiting:
                dep_failed[sid] = False
                return False
            visiting.add(sid)
            own_mode = svc_recovery.get(sid, {}).get("mode", "unrecoverable")
            if own_mode == "unrecoverable":
                dep_failed[sid] = True
                visiting.discard(sid)
                return True
            for upstream in deps.get(sid, []):
                if upstream in self.problem.services and _is_chain_failed(upstream):
                    dep_failed[sid] = True
                    visiting.discard(sid)
                    return True
            dep_failed[sid] = False
            visiting.discard(sid)
            return False

        for sid in self.problem.services:
            if _is_chain_failed(sid) and svc_recovery[sid]["mode"] != "unrecoverable":
                failed_upstream_count = sum(
                    1 for u in deps.get(sid, []) if dep_failed.get(u, False)
                )
                penalty = 0.7 ** max(failed_upstream_count, 1)
                svc_recovery[sid]["benefit"] *= penalty
                svc_recovery[sid]["quality"] *= penalty
                svc_recovery[sid]["recovery_cost"] *= (1.0 + 0.3 * failed_upstream_count)

    @staticmethod
    def _node_can_host(node: AnalyticNode, service: AnalyticService) -> bool:
        return (
            node.free_cpu >= service.cpu_required
            and node.free_memory >= service.memory_required
            and node.free_storage >= service.storage_required
        )

    def _compute_score(self, metrics: Mapping[str, float]) -> float:
        """Unified chapter 5 score aligned with the robustness-cost tradeoff."""
        robustness = (
            0.50 * metrics["risk_weighted_ready_ratio"]
            + 0.25 * metrics["critical_ready_ratio"]
            + 0.15 * metrics["recoverable_ratio"]
            + 0.10 * metrics["guard_coverage_ratio"]
        )
        max_storage = max(sum(self.problem.extra_cache_capacity(nid) for nid in self.problem.nodes), 1e-9)
        max_reconfig = max(sum(self.problem.cloud_push_cost(lid) for lid in self.problem.layer_sizes), 1e-9)
        max_recovery = max(sum(self.problem.total_service_image_bytes(s) for s in self.problem.services.values()), 1e-9)
        cost = (
            0.45 * metrics["reconfiguration_cost"] / max_reconfig
            + 0.30 * metrics["expected_recovery_cost"] / max_recovery
            + 0.15 * metrics["storage_cost"] / max_storage
            + 0.10 * metrics.get("eviction_cost", 0.0) / max(max_reconfig, 1e-9)
        )
        violation_penalty = 2.0 * metrics["capacity_violation_bytes"] / max_storage
        return robustness - 0.25 * cost - violation_penalty

    def compute_robustness_cost(self, plan: LayerPlan, lambda_tradeoff: float = 0.6) -> Dict[str, float]:
        """Compute the simplified 2-objective metrics: robustness R(x) and cost C(x).

        R(x) = normalized weighted sum of recovery quality across all services
        C(x) = normalized total cache cost (push + transfer + eviction + alpha*storage)

        Returns dict with: 'robustness', 'cost', 'tradeoff_score' = lambda*R - (1-lambda)*C,
        plus the full existing metrics.
        """
        metrics = self.evaluate_plan(plan)

        robustness = (
            0.50 * metrics["risk_weighted_ready_ratio"]
            + 0.25 * metrics["critical_ready_ratio"]
            + 0.15 * metrics["recoverable_ratio"]
            + 0.10 * metrics["guard_coverage_ratio"]
        )

        max_reconfig = max(sum(self.problem.cloud_push_cost(lid) for lid in self.problem.layer_sizes), 1e-9)
        max_storage = max(sum(self.problem.extra_cache_capacity(nid) for nid in self.problem.nodes), 1e-9)
        max_recovery = max(sum(self.problem.total_service_image_bytes(s) for s in self.problem.services.values()), 1e-9)

        reconfig_norm = metrics["reconfiguration_cost"] / max_reconfig
        recovery_norm = metrics["expected_recovery_cost"] / max_recovery
        storage_norm = metrics["storage_cost"] / max_storage
        eviction_norm = metrics.get("eviction_cost", 0.0) / max(max_reconfig, 1e-9)

        cost = (
            0.45 * reconfig_norm
            + 0.30 * recovery_norm
            + 0.15 * storage_norm
            + 0.10 * eviction_norm
        )

        tradeoff_score = lambda_tradeoff * robustness - (1.0 - lambda_tradeoff) * cost

        metrics["robustness"] = robustness
        metrics["cost"] = cost
        metrics["tradeoff_score"] = tradeoff_score
        return metrics

    def evaluate_plan_under_q(
        self, plan: LayerPlan, q_mapping: Dict[int, float],
    ) -> Dict[str, float]:
        """Evaluate a plan under a specified failure probability vector q.

        Temporarily overrides failure_prob for each node in q_mapping,
        runs the full evaluation, and restores original values.
        """
        original: Dict[int, float] = {}
        for nid, prob in q_mapping.items():
            if nid in self.problem.nodes:
                original[nid] = self.problem.nodes[nid].failure_prob
                self.problem.nodes[nid].failure_prob = prob
        try:
            return self.evaluate_plan(plan)
        finally:
            for nid, prob in original.items():
                self.problem.nodes[nid].failure_prob = prob

    def score_under_q(
        self, plan: LayerPlan, q_mapping: Dict[int, float],
    ) -> float:
        """Return robustness_cost_score for a plan under a given q."""
        m = self.evaluate_plan_under_q(plan, q_mapping)
        return m.get("robustness_cost_score", 0.0)


@dataclass
class _PlannerState:
    current_cached_layers: Dict[int, Set[str]]
    evictable_initial_layers: Dict[int, Set[str]]
    remaining_budget: int
    edge_transfers: List[EdgeTransfer] = field(default_factory=list)
    cloud_pushes: Dict[int, Set[str]] = field(default_factory=dict)
    evictions: Dict[int, Set[str]] = field(default_factory=dict)
    accepted_layers: Dict[int, Set[str]] = field(default_factory=dict)
    guard_assignments: Dict[str, int] = field(default_factory=dict)
    selected_bundles: Dict[str, Dict[str, object]] = field(default_factory=dict)
    guard_usage: Dict[int, int] = field(default_factory=dict)
    leader_budget_used: int = 0


class RobustLayerGame:
    def __init__(
        self,
        problem: RobustLayerProblem,
        seed: int = 42,
        enable_guard: bool = True,
        enable_risk: bool = True,
        method_name: str = "gt_ft_plus",
    ):
        self.problem = problem
        self.rng = random.Random(seed)
        self.enable_guard = bool(enable_guard)
        self.enable_risk = bool(enable_risk)
        self.method_name = method_name
        self.layer_reuse = self._compute_layer_reuse()
        self.layer_popularity = self._compute_layer_popularity()
        self.max_layer_popularity = max(self.layer_popularity.values(), default=1.0)
        self.max_layer_reuse = max(self.layer_reuse.values(), default=1)
        self.max_layer_size = max(self.problem.layer_sizes.values(), default=1)
        self.node_layer_demand = self._compute_node_layer_demand()
        self.max_node_layer_demand = max(self.node_layer_demand.values(), default=1.0)
        self.max_service_criticality = max(
            (max(service.criticality, service.weight) for service in self.problem.services.values()),
            default=1.0,
        )

    def solve(self) -> LayerPlan:
        state = self._init_state()
        if self.enable_guard:
            self._allocate_guard_bundles(state)
        self._allocate_service_bundles(state)
        self._run_follower_best_responses(state)
        return LayerPlan(
            method=self.method_name,
            proposed_pushes={node_id: set(layers) for node_id, layers in state.accepted_layers.items()},
            accepted_pushes={node_id: set(layers) for node_id, layers in state.accepted_layers.items()},
            edge_transfers=list(state.edge_transfers),
            cloud_pushes={node_id: set(layers) for node_id, layers in state.cloud_pushes.items()},
            evictions={node_id: set(layers) for node_id, layers in state.evictions.items()},
            guard_assignments=dict(state.guard_assignments),
            selected_bundles={service_id: dict(bundle) for service_id, bundle in state.selected_bundles.items()},
            leader_budget_used=state.leader_budget_used,
        )

    def _init_state(self) -> _PlannerState:
        return _PlannerState(
            current_cached_layers={
                node_id: self.problem.initial_cached_layers(node_id)
                for node_id in self.problem.nodes
            },
            evictable_initial_layers={
                node_id: self.problem.initial_cached_layers(node_id)
                for node_id in self.problem.nodes
            },
            remaining_budget=int(self.problem.push_budget or 0),
            guard_usage={node_id: 0 for node_id in self.problem.nodes},
        )

    def _run_follower_best_responses(self, state: _PlannerState) -> None:
        for _ in range(5):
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

    def _allocate_guard_bundles(self, state: _PlannerState) -> None:
        guard_budget = int(self.problem.guard_budget_count or 0)
        if guard_budget <= 0:
            return

        services = self._critical_services()
        candidates_by_service: Dict[str, List[Dict[str, object]]] = {}
        for service in services:
            service_candidates = self._build_guard_candidates(service, state)
            if service_candidates:
                candidates_by_service[service.service_id] = service_candidates

        best_score = float("-inf")
        best_selection: Dict[str, Dict[str, object]] = {}
        suffix_bounds = [0.0] * (len(services) + 1)
        for idx in range(len(services) - 1, -1, -1):
            service = services[idx]
            best = 0.0
            if service.service_id in candidates_by_service:
                best = max(float(candidate["score"]) for candidate in candidates_by_service[service.service_id])
            suffix_bounds[idx] = suffix_bounds[idx + 1] + best

        def search(
            index: int,
            remaining_budget: int,
            remaining_guard_slots: int,
            guard_usage: Dict[int, int],
            current_score: float,
            current_selection: Dict[str, Dict[str, object]],
        ) -> None:
            nonlocal best_score, best_selection
            if index >= len(services) or remaining_guard_slots <= 0:
                if current_score > best_score:
                    best_score = current_score
                    best_selection = {service_id: dict(candidate) for service_id, candidate in current_selection.items()}
                return

            if current_score + suffix_bounds[index] <= best_score:
                return

            service = services[index]
            search(index + 1, remaining_budget, remaining_guard_slots, guard_usage, current_score, current_selection)

            for candidate in candidates_by_service.get(service.service_id, []):
                target_node_id = int(candidate["target_node_id"])
                budget_cost = int(candidate["budget_cost"])
                if budget_cost > remaining_budget:
                    continue
                if guard_usage.get(target_node_id, 0) >= max(self.problem.nodes[target_node_id].guard_slots, 0):
                    continue
                current_selection[service.service_id] = candidate
                guard_usage[target_node_id] = guard_usage.get(target_node_id, 0) + 1
                search(
                    index + 1,
                    remaining_budget - budget_cost,
                    remaining_guard_slots - 1,
                    guard_usage,
                    current_score + float(candidate["score"]),
                    current_selection,
                )
                guard_usage[target_node_id] -= 1
                if guard_usage[target_node_id] <= 0:
                    guard_usage.pop(target_node_id, None)
                current_selection.pop(service.service_id, None)

        search(0, state.remaining_budget, guard_budget, dict(state.guard_usage), 0.0, {})

        for service in services:
            candidate = best_selection.get(service.service_id)
            if candidate is None:
                continue
            self._apply_candidate(state, candidate)
            target_node_id = int(candidate["target_node_id"])
            state.guard_assignments[service.service_id] = target_node_id
            state.selected_bundles[service.service_id] = {
                "target_node_id": target_node_id,
                "layers": sorted(candidate["layers"]),
                "score": float(candidate["score"]),
                "is_guard": True,
            }
            state.guard_usage[target_node_id] = state.guard_usage.get(target_node_id, 0) + 1
            state.leader_budget_used += int(candidate["budget_cost"])

    def _critical_services(self) -> List[AnalyticService]:
        services = list(self.problem.services.values())
        if not services:
            return []
        if any(service.is_critical for service in services):
            filtered = [service for service in services if service.is_critical]
        else:
            count = max(1, (len(services) * 3 + 9) // 10)
            ranked = sorted(services, key=self._service_priority, reverse=True)
            filtered = ranked[:count]
        return sorted(filtered, key=self._service_priority, reverse=True)

    def _service_priority(self, service: AnalyticService) -> float:
        primary_risk = self.problem.nodes[service.primary_node_id].failure_prob if self.enable_risk else 1.0
        return max(service.criticality, service.weight) * primary_risk

    def _service_criticality_norm(self, service: AnalyticService) -> float:
        return max(service.criticality, service.weight) / max(self.max_service_criticality, 1.0)

    def _correlated_failure_penalty(self, service: AnalyticService, target_node_id: int) -> float:
        if not self.enable_risk:
            return 0.0
        primary = self.problem.nodes[service.primary_node_id]
        target = self.problem.nodes[target_node_id]
        return 1.0 if primary.correlated_risk_group == target.correlated_risk_group else 0.0

    def _select_best_guard_candidate(
        self,
        service: AnalyticService,
        state: _PlannerState,
    ) -> Optional[Dict[str, object]]:
        candidates = self._build_guard_candidates(service, state)
        if not candidates:
            return None
        return max(candidates, key=lambda candidate: float(candidate["score"]))

    def _build_guard_candidates(
        self,
        service: AnalyticService,
        state: _PlannerState,
    ) -> List[Dict[str, object]]:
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
                candidate["edge_transfer_cost"]
                + candidate["cloud_pull_cost"]
                + candidate["eviction_cost"]
            )
            service_bytes = max(self.problem.total_service_image_bytes(service), 1)
            support_ratio = self._bundle_support_ratio(service, target_node_id, state)
            readiness_gain = 1.0 if not missing_layers else 1.0 / max(len(missing_layers), 1)
            reuse_bonus = self._bundle_reuse_norm(missing_layers or service.required_layers)
            normalized_cost = cost / service_bytes
            backup_quality = self._backup_quality(service.primary_node_id, target_node_id)
            score = (
                0.40 * readiness_gain
                + 0.25 * self._service_criticality_norm(service)
                + 0.15 * support_ratio
                + 0.10 * reuse_bonus
                + (0.20 * backup_quality if self.enable_risk else 0.0)
                - 0.20 * normalized_cost
                - 0.20 * self._correlated_failure_penalty(service, target_node_id)
            )
            if score <= 0.0:
                continue
            candidate["score"] = score
            candidate["budget_cost"] = self.problem.layer_bytes(candidate["layers"])
            built.append(candidate)
        return built

    def _backup_quality(self, primary_node_id: int, target_node_id: int) -> float:
        target = self.problem.nodes[target_node_id]
        backup_reliability = max(0.0, 1.0 - target.failure_prob)
        corr_penalty = 0.5 if self.problem.nodes[primary_node_id].correlated_risk_group == target.correlated_risk_group else 0.0
        return max(0.0, backup_reliability * (1.0 - corr_penalty))

    def _allocate_service_bundles(self, state: _PlannerState) -> None:
        for node_id in sorted(self.problem.nodes):
            candidate = self._solve_node_bundle_packing(node_id, state)
            if candidate is None:
                continue
            self._apply_candidate(state, candidate)
            for service_id in candidate.get("selected_service_ids", []):
                state.selected_bundles.setdefault(
                    service_id,
                    {
                        "target_node_id": int(candidate["target_node_id"]),
                        "layers": sorted(candidate["layers"]),
                        "score": float(candidate["score"]),
                        "is_guard": False,
                    },
                )

    def _select_best_bundle_candidate(
        self,
        service: AnalyticService,
        state: _PlannerState,
    ) -> Optional[Dict[str, object]]:
        primary_node = self.problem.nodes[service.primary_node_id]
        best_candidate: Optional[Dict[str, object]] = None

        for target_node_id in sorted(primary_node.neighbors):
            target_node = self.problem.nodes.get(target_node_id)
            if target_node is None or not AnalyticRobustnessEvaluator._node_can_host(target_node, service):
                continue

            available_layers = self._available_layers(target_node_id, state)
            missing_layers = service.required_layers - available_layers
            if not missing_layers:
                continue

            candidate = self._build_candidate(
                target_node_id=target_node_id,
                layers=missing_layers,
                state=state,
                protected_layers=service.required_layers,
            )
            if candidate is None:
                continue

            bundle_priority = self._service_priority(service)
            completion_bonus = 1.0 if len(missing_layers) <= 1 else 0.0
            reuse_bonus = sum(self.layer_reuse.get(layer_id, 0) for layer_id in missing_layers)
            existing_support_bytes = self.problem.layer_bytes(
                service.required_layers.intersection(self._available_layers(target_node_id, state))
            )
            support_ratio = existing_support_bytes / max(self.problem.total_service_image_bytes(service), 1)
            cost = (
                candidate["edge_transfer_cost"]
                + candidate["cloud_pull_cost"]
                + candidate["eviction_cost"]
            )
            normalized_cost = cost / max(self.problem.total_service_image_bytes(service), 1)
            score = (
                0.45 * (1.0 / max(len(missing_layers), 1) + completion_bonus)
                + 0.25 * self._service_criticality_norm(service)
                + 0.15 * support_ratio
                + 0.15 * min(reuse_bonus / max(len(missing_layers), 1), 3.0) / 3.0
                - 0.20 * normalized_cost
            )
            score *= max(bundle_priority, 1e-6)
            candidate["score"] = score
            if best_candidate is None or score > float(best_candidate["score"]):
                best_candidate = candidate

        return best_candidate

    def _solve_node_bundle_packing(
        self,
        node_id: int,
        state: _PlannerState,
    ) -> Optional[Dict[str, object]]:
        node = self.problem.nodes[node_id]
        available_layers = self._available_layers(node_id, state)
        services = [
            service
            for service in _services_recoverable_from_node(self.problem, node_id)
            if service.service_id not in state.guard_assignments
            and AnalyticRobustnessEvaluator._node_can_host(node, service)
            and not service.required_layers.issubset(available_layers)
        ]
        if not services:
            return None

        services.sort(key=lambda service: (self._service_priority(service), -len(service.required_layers)), reverse=True)
        best_candidate: Optional[Dict[str, object]] = None
        best_score = 0.0
        max_suffix_priority = [0.0] * (len(services) + 1)
        for idx in range(len(services) - 1, -1, -1):
            max_suffix_priority[idx] = max_suffix_priority[idx + 1] + max(self._service_priority(services[idx]), 0.0)

        def search(index: int, chosen_services: List[AnalyticService]) -> None:
            nonlocal best_candidate, best_score
            if index >= len(services):
                if not chosen_services:
                    return
                candidate = self._build_joint_bundle_candidate(node_id, chosen_services, state)
                if candidate is None:
                    return
                score = self._bundle_subset_score(node_id, chosen_services, candidate, state)
                if score > best_score:
                    candidate["score"] = score
                    best_score = score
                    best_candidate = candidate
                return

            optimistic = sum(self._service_priority(service) for service in chosen_services) + max_suffix_priority[index]
            if optimistic <= best_score:
                return

            search(index + 1, chosen_services)
            chosen_services.append(services[index])
            search(index + 1, chosen_services)
            chosen_services.pop()

        search(0, [])
        return best_candidate

    def _build_joint_bundle_candidate(
        self,
        target_node_id: int,
        services: Sequence[AnalyticService],
        state: _PlannerState,
    ) -> Optional[Dict[str, object]]:
        if not services:
            return None
        available_layers = self._available_layers(target_node_id, state)
        union_layers = set()
        protected_layers = set()
        for service in services:
            protected_layers.update(service.required_layers)
            union_layers.update(service.required_layers - available_layers)
        if not union_layers:
            return None
        candidate = self._build_candidate(
            target_node_id=target_node_id,
            layers=union_layers,
            state=state,
            protected_layers=protected_layers,
        )
        if candidate is None:
            return None
        candidate["selected_service_ids"] = [service.service_id for service in services]
        return candidate

    def _bundle_subset_score(
        self,
        node_id: int,
        services: Sequence[AnalyticService],
        candidate: Mapping[str, object],
        state: _PlannerState,
    ) -> float:
        new_layers = set(candidate["layers"])
        available_after = self._available_layers(node_id, state) | new_layers
        added_bytes = self.problem.layer_bytes(new_layers)
        cost = (
            candidate["edge_transfer_cost"]
            + candidate["cloud_pull_cost"]
            + candidate["eviction_cost"]
        )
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
            risk_multiplier = self.problem.nodes[service.primary_node_id].failure_prob if self.enable_risk else 1.0
            total += risk_multiplier * (
                0.45 * (completion_gain + 0.5 * partial_gain)
                + 0.25 * critical_support
                + 0.15 * demand
                + 0.15 * reuse_bonus
            )

        size_penalty = added_bytes / max(sum(self.problem.extra_cache_capacity(nid) for nid in self.problem.nodes), 1)
        storage_pressure = (
            self.problem.layer_bytes(self.problem.initial_cached_layers(node_id) | set(state.current_cached_layers[node_id]) | new_layers)
            / max(self.problem.extra_cache_capacity(node_id), 1)
        )
        eviction_penalty = candidate["eviction_cost"] / max(cost, 1.0)
        reconfig_penalty = cost / max(sum(self.problem.layer_sizes.values()), 1)

        return (
            total
            - 0.20 * size_penalty
            - 0.15 * max(0.0, storage_pressure - 1.0)
            - 0.10 * eviction_penalty
            - 0.10 * reconfig_penalty
        )

    def _greedy_fill_shared_layers(self, state: _PlannerState) -> None:
        while state.remaining_budget > 0:
            best_candidate: Optional[Dict[str, object]] = None

            for node_id in sorted(self.problem.nodes):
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

                    follower_score = self._follower_score(node_id, layer_id, state)
                    cost = (
                        candidate["edge_transfer_cost"]
                        + candidate["cloud_pull_cost"]
                        + candidate["eviction_cost"]
                    )
                    score = follower_score - 0.02 * cost
                    candidate["score"] = score
                    if score <= 0:
                        continue
                    if best_candidate is None or score > float(best_candidate["score"]):
                        best_candidate = candidate

            if best_candidate is None:
                break

            self._apply_candidate(state, best_candidate)

    def _build_candidate(
        self,
        target_node_id: int,
        layers: Set[str],
        state: _PlannerState,
        protected_layers: Set[str],
        retention_scorer=None,
        allow_eviction: bool = True,
        supply_selector=None,
    ) -> Optional[Dict[str, object]]:
        current = state.current_cached_layers.get(target_node_id, set())
        layers = {
            lid for lid in layers
            if not self.problem.has_conflict(target_node_id, lid, current)
        }
        if not layers:
            return None
        add_bytes = self.problem.layer_bytes(layers)
        if add_bytes > state.remaining_budget:
            return None

        used_bytes = self.problem.layer_bytes(state.current_cached_layers[target_node_id])
        free_bytes = self.problem.extra_cache_capacity(target_node_id) - used_bytes
        if add_bytes > free_bytes and not allow_eviction:
            return None
        evictions = self._select_evictions(
            target_node_id,
            add_bytes,
            protected_layers,
            state,
            retention_scorer=retention_scorer,
        )
        if evictions is None:
            return None

        edge_transfers: List[EdgeTransfer] = []
        cloud_pushes: Set[str] = set()
        edge_transfer_cost = 0.0
        cloud_pull_cost = 0.0

        for layer_id in sorted(layers):
            selector = supply_selector or self._select_supply_action
            choice = selector(layer_id, target_node_id, state)
            if choice[0] == "edge":
                source_node_id = int(choice[1])
                edge_transfers.append(
                    EdgeTransfer(layer_id=layer_id, source_node_id=source_node_id, target_node_id=target_node_id)
                )
                edge_transfer_cost += self.problem.edge_transfer_cost(source_node_id, target_node_id, layer_id)
            else:
                cloud_pushes.add(layer_id)
                cloud_pull_cost += self.problem.cloud_push_cost(layer_id)

        eviction_cost = sum(self.problem.eviction_cost(layer_id) for layer_id in evictions)
        return {
            "target_node_id": target_node_id,
            "layers": set(layers),
            "evictions": set(evictions),
            "edge_transfers": edge_transfers,
            "cloud_pushes": cloud_pushes,
            "edge_transfer_cost": edge_transfer_cost,
            "cloud_pull_cost": cloud_pull_cost,
            "eviction_cost": eviction_cost,
        }

    def _apply_candidate(self, state: _PlannerState, candidate: Mapping[str, object]) -> None:
        target_node_id = int(candidate["target_node_id"])
        layers = set(candidate["layers"])
        evictions = set(candidate["evictions"])

        if evictions:
            state.current_cached_layers[target_node_id] -= evictions
            state.evictable_initial_layers[target_node_id] -= evictions
            state.evictions.setdefault(target_node_id, set()).update(evictions)

        for transfer in candidate["edge_transfers"]:
            state.edge_transfers.append(transfer)
        if candidate["cloud_pushes"]:
            state.cloud_pushes.setdefault(target_node_id, set()).update(candidate["cloud_pushes"])

        state.current_cached_layers[target_node_id].update(layers)
        state.accepted_layers.setdefault(target_node_id, set()).update(layers)
        state.remaining_budget -= self.problem.layer_bytes(layers)

    def _available_layers(self, node_id: int, state: _PlannerState) -> Set[str]:
        return self.problem.resident_layers(node_id) | state.current_cached_layers[node_id]

    def _candidate_layers_for_node(self, node_id: int) -> Set[str]:
        candidate_layers: Set[str] = set()
        for service in _services_recoverable_from_node(self.problem, node_id):
            candidate_layers.update(service.required_layers)
        candidate_layers -= self.problem.initial_available_layers(node_id)
        return candidate_layers

    def _select_supply_action(
        self,
        layer_id: str,
        target_node_id: int,
        state: _PlannerState,
    ) -> Tuple[str, Optional[int]]:
        best_edge_source: Optional[int] = None
        best_edge_cost = float("inf")

        for source_node_id in sorted(self.problem.nodes):
            if source_node_id == target_node_id:
                continue
            if layer_id not in self.problem.initial_available_layers(source_node_id):
                continue
            edge_cost = self.problem.edge_transfer_cost(source_node_id, target_node_id, layer_id)
            if edge_cost < best_edge_cost:
                best_edge_cost = edge_cost
                best_edge_source = source_node_id

        cloud_cost = self.problem.cloud_push_cost(layer_id)
        if best_edge_source is not None and best_edge_cost <= cloud_cost:
            return "edge", best_edge_source
        return "cloud", None

    def _greedy_supply_action(
        self,
        layer_id: str,
        target_node_id: int,
        state: _PlannerState,
    ) -> Tuple[str, Optional[int]]:
        resident_sources = [
            node_id
            for node_id in sorted(self.problem.nodes)
            if node_id != target_node_id and layer_id in self.problem.resident_layers(node_id)
        ]
        if resident_sources:
            return "edge", resident_sources[0]

        cached_sources = [
            node_id
            for node_id in sorted(self.problem.nodes)
            if node_id != target_node_id and layer_id in self.problem.initial_cached_layers(node_id)
        ]
        if cached_sources:
            return "edge", cached_sources[0]

        return "cloud", None

    def _select_evictions(
        self,
        target_node_id: int,
        add_bytes: int,
        protected_layers: Set[str],
        state: _PlannerState,
        retention_scorer=None,
    ) -> Optional[Set[str]]:
        used_bytes = self.problem.layer_bytes(state.current_cached_layers[target_node_id])
        free_bytes = self.problem.extra_cache_capacity(target_node_id) - used_bytes
        if add_bytes <= free_bytes:
            return set()

        need_to_free = add_bytes - free_bytes
        evictable_layers = [
            layer_id
            for layer_id in state.evictable_initial_layers[target_node_id]
            if layer_id not in protected_layers
        ]
        ranked_layers = sorted(
            evictable_layers,
            key=lambda layer_id: (
                (retention_scorer or self._retention_score)(target_node_id, layer_id),
                layer_id,
            ),
        )

        evictions: Set[str] = set()
        freed_bytes = 0
        for layer_id in ranked_layers:
            evictions.add(layer_id)
            freed_bytes += self.problem.layer_sizes.get(layer_id, 0)
            if freed_bytes >= need_to_free:
                return evictions

        return None

    def _retention_score(self, node_id: int, layer_id: str) -> float:
        score = 0.0
        for service in _services_recoverable_from_node(self.problem, node_id):
            if layer_id in service.required_layers:
                score += service.weight * self.problem.nodes[service.primary_node_id].failure_prob
        score += 0.15 * self.layer_reuse.get(layer_id, 0)
        return score

    def _compute_layer_popularity(self) -> Dict[str, float]:
        popularity: Dict[str, float] = {}
        for service in self.problem.services.values():
            value = service.popularity if service.popularity > 0 else service.weight
            for layer_id in service.required_layers:
                popularity[layer_id] = popularity.get(layer_id, 0.0) + value
        return popularity

    def _compute_node_layer_demand(self) -> Dict[Tuple[int, str], float]:
        demand: Dict[Tuple[int, str], float] = {}
        for node_id in self.problem.nodes:
            for service in _services_recoverable_from_node(self.problem, node_id):
                value = service.popularity if service.popularity > 0 else service.weight
                for layer_id in service.required_layers:
                    key = (node_id, layer_id)
                    demand[key] = demand.get(key, 0.0) + value
        return demand

    def _layer_popularity_norm(self, layer_id: str) -> float:
        return self.layer_popularity.get(layer_id, 0.0) / max(self.max_layer_popularity, 1.0)

    def _layer_reuse_norm(self, layer_id: str) -> float:
        return self.layer_reuse.get(layer_id, 0) / max(self.max_layer_reuse, 1)

    def _neighbor_demand_norm(self, node_id: int, layer_id: str) -> float:
        return self.node_layer_demand.get((node_id, layer_id), 0.0) / max(self.max_node_layer_demand, 1.0)

    def _size_penalty(self, layer_id: str) -> float:
        return self.problem.layer_sizes.get(layer_id, 0) / max(self.max_layer_size, 1)

    def _cross_edge_proximity(self, target_node_id: int, layer_id: str) -> float:
        best_cost = None
        for source_node_id in self.problem.nodes:
            if source_node_id == target_node_id:
                continue
            if layer_id not in self.problem.initial_available_layers(source_node_id):
                continue
            cost = self.problem.edge_transfer_cost(source_node_id, target_node_id, layer_id)
            if best_cost is None or cost < best_cost:
                best_cost = cost
        if best_cost is None:
            return 0.0
        return 1.0 / (1.0 + best_cost)

    def _retention_keep_score(self, node_id: int, layer_id: str) -> float:
        return (
            0.45 * self._layer_popularity_norm(layer_id)
            + 0.25 * self._layer_reuse_norm(layer_id)
            + 0.20 * self._neighbor_demand_norm(node_id, layer_id)
            - 0.10 * self._size_penalty(layer_id)
        )

    def _retention_add_score(self, node_id: int, layer_id: str) -> float:
        return (
            0.55 * self._layer_popularity_norm(layer_id)
            + 0.25 * self._layer_reuse_norm(layer_id)
            + 0.20 * self._neighbor_demand_norm(node_id, layer_id)
            - 0.25 * self._size_penalty(layer_id)
        )

    def _pcache_score(self, node_id: int, layer_id: str) -> float:
        return (
            0.40 * self._layer_popularity_norm(layer_id)
            + 0.20 * self._layer_reuse_norm(layer_id)
            + 0.25 * self._cross_edge_proximity(node_id, layer_id)
            + 0.15 * (1.0 - self._size_penalty(layer_id))
        )

    def _pcache_keep_score(self, node_id: int, layer_id: str) -> float:
        return (
            0.50 * self._layer_popularity_norm(layer_id)
            + 0.20 * self._layer_reuse_norm(layer_id)
            + 0.15 * self._neighbor_demand_norm(node_id, layer_id)
            + 0.15 * (1.0 - self._size_penalty(layer_id))
        )

    def _greedy_score(self, node_id: int, layer_id: str) -> float:
        return (
            0.55 * self._layer_popularity_norm(layer_id)
            + 0.25 * self._layer_reuse_norm(layer_id)
            + 0.20 * self._neighbor_demand_norm(node_id, layer_id)
        )

    def _service_demand(self, service: AnalyticService) -> float:
        return service.popularity if service.popularity > 0 else service.weight

    def _bundle_reuse_norm(self, layers: Set[str]) -> float:
        if not layers:
            return 0.0
        return sum(self._layer_reuse_norm(layer_id) for layer_id in layers) / len(layers)

    def _bundle_proximity(self, target_node_id: int, layers: Set[str]) -> float:
        if not layers:
            return 0.0
        return sum(self._cross_edge_proximity(target_node_id, layer_id) for layer_id in layers) / len(layers)

    def _bundle_support_ratio(
        self,
        service: AnalyticService,
        target_node_id: int,
        state: _PlannerState,
    ) -> float:
        available_layers = self._available_layers(target_node_id, state)
        available_bytes = self.problem.layer_bytes(service.required_layers.intersection(available_layers))
        return available_bytes / max(self.problem.total_service_image_bytes(service), 1)

    def _retention_bundle_score(
        self,
        service: AnalyticService,
        target_node_id: int,
        missing_layers: Set[str],
        state: _PlannerState,
        candidate: Mapping[str, object],
    ) -> float:
        demand = min(self._service_demand(service) / max(self.max_layer_popularity, 1.0), 1.0)
        critical_support = self._service_criticality_norm(service)
        support_ratio = self._bundle_support_ratio(service, target_node_id, state)
        reuse_bonus = self._bundle_reuse_norm(missing_layers)
        readiness_gain = 1.0 / max(len(missing_layers), 1)
        cost = (
            candidate["edge_transfer_cost"]
            + candidate["cloud_pull_cost"]
            + candidate["eviction_cost"]
        )
        normalized_cost = cost / max(self.problem.total_service_image_bytes(service), 1.0)
        eviction_ratio = candidate["eviction_cost"] / max(cost, 1.0)
        completion_bonus = 1.0 if len(missing_layers) <= 2 else 0.0
        return (
            0.18 * critical_support
            + 0.17 * demand
            + 0.26 * support_ratio
            + 0.08 * reuse_bonus
            + 0.24 * readiness_gain
            + 0.12 * completion_bonus
            - 0.04 * normalized_cost
            - 0.06 * eviction_ratio
        )

    def _pcache_bundle_score(
        self,
        service: AnalyticService,
        target_node_id: int,
        missing_layers: Set[str],
        state: _PlannerState,
        candidate: Mapping[str, object],
    ) -> float:
        demand = min(self._service_demand(service) / max(self.max_layer_popularity, 1.0), 1.0)
        critical_support = self._service_criticality_norm(service)
        support_ratio = self._bundle_support_ratio(service, target_node_id, state)
        proximity_bonus = self._bundle_proximity(target_node_id, missing_layers)
        cost = (
            candidate["edge_transfer_cost"]
            + candidate["cloud_pull_cost"]
            + candidate["eviction_cost"]
        )
        normalized_cost = cost / max(self.problem.total_service_image_bytes(service), 1.0)
        completion_bonus = 1.0 if len(missing_layers) <= 2 else 0.0
        edge_only_bonus = 1.0 if not candidate["cloud_pushes"] else 0.0
        source_count = len({transfer.source_node_id for transfer in candidate["edge_transfers"]})
        source_compactness = 1.0 / max(source_count, 1)
        return (
            0.25 * critical_support
            + 0.20 * demand
            + 0.20 * proximity_bonus
            + 0.15 * support_ratio
            + 0.10 * completion_bonus
            + 0.05 * edge_only_bonus
            + 0.05 * source_compactness
            - 0.10 * normalized_cost
        )

    def _collect_metric_bundle_candidates(
        self,
        state: _PlannerState,
        score_fn,
        retention_scorer,
    ) -> List[Dict[str, object]]:
        collected: List[Dict[str, object]] = []

        for service in sorted(
            self.problem.services.values(),
            key=lambda item: (self._service_demand(item), -len(item.required_layers)),
            reverse=True,
        ):
            primary_node = self.problem.nodes[service.primary_node_id]
            for target_node_id in sorted(primary_node.neighbors):
                target_node = self.problem.nodes.get(target_node_id)
                if target_node is None or not AnalyticRobustnessEvaluator._node_can_host(target_node, service):
                    continue

                available_layers = self._available_layers(target_node_id, state)
                missing_layers = service.required_layers - available_layers
                if not missing_layers:
                    continue

                candidate = self._build_candidate(
                    target_node_id=target_node_id,
                    layers=missing_layers,
                    state=state,
                    protected_layers=service.required_layers,
                    retention_scorer=retention_scorer,
                )
                if candidate is None:
                    continue

                score = score_fn(service, target_node_id, missing_layers, state, candidate)
                candidate["score"] = score
                candidate["service_id"] = service.service_id
                candidate["missing_layers"] = set(missing_layers)
                if score <= 0:
                    continue
                collected.append(candidate)

        collected.sort(key=lambda item: float(item["score"]), reverse=True)
        return collected

    def _select_best_metric_bundle_candidate(
        self,
        state: _PlannerState,
        score_fn,
        retention_scorer,
    ) -> Optional[Dict[str, object]]:
        candidates = self._collect_metric_bundle_candidates(state, score_fn, retention_scorer)
        if not candidates:
            return None
        return candidates[0]

    def _greedy_step_score(self, node_id: int, layer_id: str, state: _PlannerState) -> float:
        current_layers = self._available_layers(node_id, state)
        score = 0.0
        for service in _services_recoverable_from_node(self.problem, node_id):
            if layer_id not in service.required_layers:
                continue
            before_missing = service.required_layers - current_layers
            if layer_id not in before_missing:
                continue
            completion_bonus = 2.0 if len(before_missing) == 1 else 0.0
            score += service.weight * (completion_bonus + 1.0 / max(len(before_missing), 1))
        score += 0.15 * self._layer_reuse_norm(layer_id)
        return score

    def _tsic_adp_eviction_priority(self, node_id: int, layer_id: str) -> float:
        """Mou et al. (TSIC) **Algorithm 2** / Eq. (19)–(20): h_mn = f_mn * z_m; evict argmin h.

        Implementation note: ``_select_evictions`` uses ascending ``retention_scorer`` → smallest h
        evicted first. f_mn is a **static** proxy (neighbor-layer demand); not online LFU counts.
        See ``docs/ch5-paper-code-traceability.md``.
        """
        f_mn = float(self.node_layer_demand.get((node_id, layer_id), 0.0))
        z_m = float(self.problem.layer_sizes.get(layer_id, 0))
        eps = 1e-9
        return (f_mn + eps) * max(z_m, 1.0)

    def _tsic_adp_step_score(self, node_id: int, layer_id: str, state: _PlannerState) -> float:
        """Heuristic push score: greedy marginal benefit weighted by popularity/demand."""
        base = self._greedy_step_score(node_id, layer_id, state)
        demand_norm = self._neighbor_demand_norm(node_id, layer_id)
        pop_norm = self._layer_popularity_norm(layer_id)
        return base * (0.5 + 0.35 * demand_norm + 0.15 * pop_norm)

    def _lru_score(self, node_id: int, layer_id: str, state: _PlannerState) -> float:
        current_layers = self._available_layers(node_id, state)
        best_service_score = 0.0
        for service in _services_recoverable_from_node(self.problem, node_id):
            if layer_id not in service.required_layers:
                continue
            before_missing = service.required_layers - current_layers
            if layer_id not in before_missing:
                continue
            recent_weight = service.popularity if service.popularity > 0 else service.weight
            completion_bonus = 3.0 if len(before_missing) == 1 else 0.0
            candidate_score = recent_weight * (completion_bonus + 1.0 / max(len(before_missing), 1))
            if candidate_score > best_service_score:
                best_service_score = candidate_score
        return (
            best_service_score
            - 0.05 * self._layer_reuse_norm(layer_id)
            - 0.05 * self._size_penalty(layer_id)
        )

    def _follower_score(self, node_id: int, layer_id: str, state: _PlannerState) -> float:
        score = 0.0
        current_layers = self._available_layers(node_id, state)

        for service in _services_recoverable_from_node(self.problem, node_id):
            if layer_id not in service.required_layers:
                continue
            before_missing = service.required_layers - current_layers
            after_missing = before_missing - {layer_id}
            if len(before_missing) == len(after_missing):
                continue

            completion_gain = 3.5 if not after_missing else 0.0
            neighbor_gain = 1.0 / max(len(before_missing), 1)
            risk_multiplier = self.problem.nodes[service.primary_node_id].failure_prob if self.enable_risk else 1.0
            service_value = max(service.criticality, service.weight)
            score += service_value * risk_multiplier * (
                completion_gain + neighbor_gain + 0.2 * self.layer_reuse.get(layer_id, 0)
            )

        return score

    def _compute_layer_reuse(self) -> Dict[str, int]:
        reuse: Dict[str, int] = {}
        for service in self.problem.services.values():
            for layer_id in service.required_layers:
                reuse[layer_id] = reuse.get(layer_id, 0) + 1
        return reuse


def _knapsack_greedy_replan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
) -> LayerPlan:
    """Multi-knapsack style greedy: rank (node, layer) by marginal recovery value per byte."""
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)
    evaluator = AnalyticRobustnessEvaluator(problem)

    while state.remaining_budget > 0:
        best_ratio = -1.0
        best_pair: Optional[Tuple[int, str]] = None
        for node_id in sorted(problem.nodes):
            for layer_id in sorted(_candidate_layers_from_neighbors(problem, node_id)):
                if layer_id in planner._available_layers(node_id, state):
                    continue
                w = 0.0
                for svc in _services_recoverable_from_node(problem, node_id):
                    if layer_id not in svc.required_layers:
                        continue
                    missing = svc.required_layers - planner._available_layers(node_id, state)
                    if layer_id not in missing:
                        continue
                    nmiss = max(len(missing), 1)
                    w += float(evaluator._service_risk_weight(svc)) * float(
                        evaluator._backup_quality(svc.primary_node_id, node_id)
                    ) / float(nmiss)
                sz = float(problem.layer_sizes.get(layer_id, 0))
                if sz <= 0.0:
                    continue
                ratio = w / sz
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_pair = (node_id, layer_id)

        if best_pair is None or best_ratio <= 0.0:
            break

        candidate = planner._build_candidate(
            target_node_id=best_pair[0],
            layers={best_pair[1]},
            state=state,
            protected_layers=set(),
            allow_eviction=True,
            retention_scorer=planner._retention_score,
            supply_selector=planner._greedy_supply_action,
        )
        if candidate is None:
            break
        planner._apply_candidate(state, candidate)

    return LayerPlan(
        method=method,
        accepted_pushes={nid: set(layers) for nid, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={nid: set(layers) for nid, layers in state.cloud_pushes.items()},
        evictions={nid: set(layers) for nid, layers in state.evictions.items()},
    )


def _setcover_uncovered_services(
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    state: _PlannerState,
) -> Set[str]:
    """Services with no neighbor that already has all required layers cached."""
    uncovered: Set[str] = set()
    for svc in problem.services.values():
        primary = problem.nodes[svc.primary_node_id]
        ok = False
        for n_id in sorted(primary.neighbors):
            node = problem.nodes.get(n_id)
            if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                continue
            if svc.required_layers.issubset(planner._available_layers(n_id, state)):
                ok = True
                break
        if not ok:
            uncovered.add(svc.service_id)
    return uncovered


def _setcover_greedy_replan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
) -> LayerPlan:
    """Weighted set-cover greedy: pick (service, neighbor) bundle maximizing risk_weight / reconfig cost."""
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)
    evaluator = AnalyticRobustnessEvaluator(problem)

    uncovered = _setcover_uncovered_services(problem, planner, state)
    while state.remaining_budget > 0 and uncovered:
        best_score = -1.0
        best_candidate: Optional[Dict[str, object]] = None

        for svc in problem.services.values():
            if svc.service_id not in uncovered:
                continue
            primary = problem.nodes[svc.primary_node_id]
            for n_id in sorted(primary.neighbors):
                node = problem.nodes.get(n_id)
                if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                    continue
                missing = svc.required_layers - planner._available_layers(n_id, state)
                if not missing:
                    continue
                candidate = planner._build_candidate(
                    target_node_id=n_id,
                    layers=set(missing),
                    state=state,
                    protected_layers=set(),
                    allow_eviction=True,
                    retention_scorer=planner._retention_score,
                    supply_selector=planner._greedy_supply_action,
                )
                if candidate is None:
                    continue
                reconfig = (
                    float(candidate["edge_transfer_cost"])
                    + float(candidate["cloud_pull_cost"])
                    + float(candidate["eviction_cost"])
                )
                denom = max(reconfig, 1.0)
                w = float(evaluator._service_risk_weight(svc))
                score = w / denom
                if score > best_score:
                    best_score = score
                    best_candidate = candidate

        if best_candidate is None or best_score <= 0.0:
            break

        planner._apply_candidate(state, best_candidate)
        uncovered = _setcover_uncovered_services(problem, planner, state)

    return LayerPlan(
        method=method,
        accepted_pushes={nid: set(layers) for nid, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={nid: set(layers) for nid, layers in state.cloud_pushes.items()},
        evictions={nid: set(layers) for nid, layers in state.evictions.items()},
    )


def _lp_relax_replan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
) -> LayerPlan:
    """LP relaxation of layer placement + greedy rounding (scipy HiGHS)."""
    from scipy.optimize import linprog

    pairs: List[Tuple[int, str]] = []
    pair_to_idx: Dict[Tuple[int, str], int] = {}
    for node_id in sorted(problem.nodes):
        for lid in sorted(_candidate_layers_from_neighbors(problem, node_id)):
            key = (node_id, lid)
            pair_to_idx[key] = len(pairs)
            pairs.append(key)

    n_x = len(pairs)
    if n_x == 0:
        return LayerPlan(method=method)

    evaluator = AnalyticRobustnessEvaluator(problem)
    y_specs: List[Tuple[float, List[int]]] = []
    for svc in problem.services.values():
        primary = problem.nodes[svc.primary_node_id]
        for n_id in sorted(primary.neighbors):
            node = problem.nodes.get(n_id)
            if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                continue
            avail = problem.resident_layers(n_id) | set(problem.initial_cached_layers(n_id))
            missing = svc.required_layers - avail
            if not missing:
                continue
            idxs: List[int] = []
            ok = True
            for lid in missing:
                key = (n_id, lid)
                if key not in pair_to_idx:
                    ok = False
                    break
                idxs.append(pair_to_idx[key])
            if not ok:
                continue
            w = float(evaluator._service_risk_weight(svc))
            y_specs.append((w, idxs))

    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)

    if not y_specs:
        return _knapsack_greedy_replan(problem, method, seed)

    n_y = len(y_specs)
    n_vars = n_x + n_y
    c = [0.0] * n_x + [-w for w, _ in y_specs]

    A_ub: List[List[float]] = []
    b_ub: List[float] = []

    for j, (_, idxs) in enumerate(y_specs):
        for xi in idxs:
            row = [0.0] * n_vars
            row[xi] = -1.0
            row[n_x + j] = 1.0
            A_ub.append(row)
            b_ub.append(0.0)

    for nid in sorted(problem.nodes):
        cap = max(0.0, float(problem.extra_cache_capacity(nid) - problem.initial_cached_bytes(nid)))
        row = [0.0] * n_vars
        for i, (nn, lid) in enumerate(pairs):
            if nn == nid:
                row[i] = float(problem.layer_sizes.get(lid, 0))
        if any(v != 0.0 for v in row):
            A_ub.append(row)
            b_ub.append(cap)

    row_g = [0.0] * n_vars
    for i, (_, lid) in enumerate(pairs):
        row_g[i] = float(problem.layer_sizes.get(lid, 0))
    A_ub.append(row_g)
    b_ub.append(float(problem.push_budget or 0))

    bounds = [(0.0, 1.0)] * n_vars
    A_np = np.asarray(A_ub, dtype=np.float64)
    b_np = np.asarray(b_ub, dtype=np.float64)
    c_np = np.asarray(c, dtype=np.float64)

    res = linprog(c_np, A_ub=A_np, b_ub=b_np, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return _knapsack_greedy_replan(problem, method, seed)

    x_vals = res.x[:n_x]
    order = sorted(range(n_x), key=lambda i: float(x_vals[i]), reverse=True)

    for i in order:
        if float(x_vals[i]) <= 1e-9:
            continue
        node_id, lid = pairs[i]
        if lid in planner._available_layers(node_id, state):
            continue
        candidate = planner._build_candidate(
            target_node_id=node_id,
            layers={lid},
            state=state,
            protected_layers=set(),
            allow_eviction=True,
            retention_scorer=planner._retention_score,
            supply_selector=planner._greedy_supply_action,
        )
        if candidate is None:
            continue
        planner._apply_candidate(state, candidate)

    return LayerPlan(
        method=method,
        accepted_pushes={nid: set(layers) for nid, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={nid: set(layers) for nid, layers in state.cloud_pushes.items()},
        evictions={nid: set(layers) for nid, layers in state.evictions.items()},
    )


def _assign_guards_post_hoc(problem: RobustLayerProblem, plan: LayerPlan) -> None:
    """Label-only guard assignment: mark already-ready neighbors as guards.

    Does NOT push additional layers — purely assigns ``guard_assignments``
    so that baselines are evaluated on the same guard footing as DR-SLG.
    """
    guard_budget = int(problem.guard_budget_count or 0)
    if guard_budget <= 0 or not problem.services:
        return

    evaluator = AnalyticRobustnessEvaluator(problem)
    final_cached, _ = evaluator._apply_plan(plan)
    final_layers = {
        nid: problem.resident_layers(nid) | final_cached.get(nid, set())
        for nid in problem.nodes
    }

    critical = sorted(
        (s for s in problem.services.values() if evaluator._is_critical_service(s)),
        key=lambda s: evaluator._service_risk_weight(s),
        reverse=True,
    )
    if not critical:
        critical = sorted(
            problem.services.values(),
            key=lambda s: evaluator._service_risk_weight(s),
            reverse=True,
        )

    guard_usage: Dict[int, int] = {}
    remaining = guard_budget

    for svc in critical:
        if remaining <= 0:
            break
        if svc.service_id in plan.guard_assignments:
            continue
        primary = problem.nodes[svc.primary_node_id]
        best_node: Optional[int] = None
        best_quality = -1.0
        for nbr_id in sorted(primary.neighbors):
            node = problem.nodes.get(nbr_id)
            if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                continue
            if guard_usage.get(nbr_id, 0) >= max(node.guard_slots, 0):
                continue
            if not svc.required_layers.issubset(final_layers.get(nbr_id, set())):
                continue
            q = evaluator._backup_quality(svc.primary_node_id, nbr_id)
            if q > best_quality:
                best_quality = q
                best_node = nbr_id
        if best_node is not None:
            plan.guard_assignments[svc.service_id] = best_node
            guard_usage[best_node] = guard_usage.get(best_node, 0) + 1
            remaining -= 1


def build_baseline_plan(
    problem: RobustLayerProblem,
    method: str,
    seed: int = 42,
) -> LayerPlan:
    normalized = method.strip().lower().replace("-", "_")
    if normalized in {"cloud_rebuild_only", "no_cloud_push"}:
        return LayerPlan(method=method)
    if normalized in {"greedy_replan", "greedy"}:
        plan = _greedy_replan(problem, method, seed)
    elif normalized in {"tsic_adp", "tsic", "joint_tsic", "tsic_cache"}:
        plan = _tsic_adp_replan(problem, method, seed)
    elif normalized in {"tsic_dql", "tsic_dqn", "joint_tsic_dqn"}:
        from ch5.algorithms.tsic_dqn import _tsic_dql_replan

        plan = _tsic_dql_replan(problem, method, seed)
    elif normalized in {"rpm_mc", "rpm_proxy", "rpm_cache", "reliability_aware_placement"}:
        from ch5.algorithms.rpm_cache import _rpm_mc_replan

        plan = _rpm_mc_replan(problem, method, seed)
    elif normalized in {"rpm_wpmc", "rpm_full", "rpm_hierarchical", "rpm_pso_weibull"}:
        from ch5.algorithms.rpm_hierarchical import _rpm_wpmc_replan

        plan = _rpm_wpmc_replan(problem, method, seed)
    elif normalized in {"rpm_nsga2", "rpm_rrp", "rpm_nsga_ii"}:
        from ch5.algorithms.rpm_hierarchical import _rpm_nsga2_replan

        plan = _rpm_nsga2_replan(problem, method, seed)
    elif normalized in {"retention_aware_replan", "retention_aware"}:
        plan = _retention_aware_replan(problem, method, seed)
    elif normalized in {"cross_edge_pcache", "pcache", "cross_edge_probabilistic_caching"}:
        plan = _pcache_replan(problem, method, seed)
    elif normalized in {"random", "random_layer_placement"}:
        plan = _ranked_replan(problem, method, seed, ranking_mode="random")
    elif normalized in {"hot_layer_static", "hot_layer_cache", "hot_layer"}:
        plan = _ranked_replan(problem, method, seed, ranking_mode="hot")
    elif normalized in {"lru", "lru_layer_cache"}:
        plan = _ranked_replan(problem, method, seed, ranking_mode="lru")
    elif normalized in {"lp_relax", "lp_relaxation", "lp_baseline"}:
        plan = _lp_relax_replan(problem, method, seed)
    elif normalized in {"knapsack_greedy", "knapsack", "multi_knapsack"}:
        plan = _knapsack_greedy_replan(problem, method, seed)
    elif normalized in {"setcover_greedy", "setcover", "set_cover"}:
        plan = _setcover_greedy_replan(problem, method, seed)
    else:
        raise ValueError(f"Unsupported baseline method: {method}")

    _assign_guards_post_hoc(problem, plan)
    return plan


def _ranked_replan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
    ranking_mode: str,
) -> LayerPlan:
    rng = random.Random(seed)
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    layer_hotness = _global_layer_scores(problem)
    planner = RobustLayerGame(problem, seed=seed)

    for node_id in sorted(problem.nodes):
        candidate_layers = sorted(_candidate_layers_from_neighbors(problem, node_id))
        if ranking_mode == "random":
            rng.shuffle(candidate_layers)
        elif ranking_mode == "lru":
            candidate_layers.sort(
                key=lambda layer_id: (
                    planner._lru_score(node_id, layer_id, state),
                    layer_id,
                ),
                reverse=True,
            )
        else:
            candidate_layers.sort(key=lambda layer_id: (layer_hotness.get(layer_id, 0.0), layer_id), reverse=True)

        for layer_id in candidate_layers:
            if layer_id in planner._available_layers(node_id, state):
                continue
            candidate = planner._build_candidate(
                target_node_id=node_id,
                layers={layer_id},
                state=state,
                protected_layers=set(),
            )
            if candidate is None:
                continue
            planner._apply_candidate(state, candidate)

    return LayerPlan(
        method=method,
        accepted_pushes={node_id: set(layers) for node_id, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={node_id: set(layers) for node_id, layers in state.cloud_pushes.items()},
        evictions={node_id: set(layers) for node_id, layers in state.evictions.items()},
    )


def _tsic_adp_replan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
) -> LayerPlan:
    """TSIC surrogate: Mou et al. Algorithm 2 (adaptive LFU eviction h=f*z) + heuristic pushes.

    Full DQN / online MDP (Algorithms 1, 3) are not reproduced in static analytic evaluation.
    """
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)

    while state.remaining_budget > 0:
        best_candidate: Optional[Dict[str, object]] = None
        best_score = 0.0

        for node_id in sorted(problem.nodes):
            for layer_id in sorted(_candidate_layers_from_neighbors(problem, node_id)):
                if layer_id in planner._available_layers(node_id, state):
                    continue
                candidate = planner._build_candidate(
                    target_node_id=node_id,
                    layers={layer_id},
                    state=state,
                    protected_layers=set(),
                    allow_eviction=True,
                    retention_scorer=planner._tsic_adp_eviction_priority,
                    supply_selector=planner._greedy_supply_action,
                )
                if candidate is None:
                    continue

                reconfig_cost = (
                    candidate["edge_transfer_cost"]
                    + candidate["cloud_pull_cost"]
                    + candidate["eviction_cost"]
                )
                score = planner._tsic_adp_step_score(node_id, layer_id, state) / max(reconfig_cost, 1.0)
                if score > best_score:
                    best_score = score
                    best_candidate = candidate

        if best_candidate is None:
            break

        planner._apply_candidate(state, best_candidate)

    return LayerPlan(
        method=method,
        accepted_pushes={nid: set(layers) for nid, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={nid: set(layers) for nid, layers in state.cloud_pushes.items()},
        evictions={nid: set(layers) for nid, layers in state.evictions.items()},
    )


def _greedy_replan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
) -> LayerPlan:
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)
    used_target_nodes: Set[int] = set()

    while state.remaining_budget > 0:
        best_candidate: Optional[Dict[str, object]] = None
        best_score = 0.0

        for node_id in sorted(problem.nodes):
            if node_id in used_target_nodes:
                continue
            for layer_id in sorted(_candidate_layers_from_neighbors(problem, node_id)):
                if layer_id in planner._available_layers(node_id, state):
                    continue
                candidate = planner._build_candidate(
                    target_node_id=node_id,
                    layers={layer_id},
                    state=state,
                    protected_layers=set(),
                    allow_eviction=False,
                    supply_selector=planner._greedy_supply_action,
                )
                if candidate is None:
                    continue

                reconfig_cost = (
                    candidate["edge_transfer_cost"]
                    + candidate["cloud_pull_cost"]
                    + candidate["eviction_cost"]
                )
                score = planner._greedy_step_score(node_id, layer_id, state) / max(reconfig_cost, 1.0)
                if score > best_score:
                    best_score = score
                    best_candidate = candidate

        if best_candidate is None:
            break

        planner._apply_candidate(state, best_candidate)
        used_target_nodes.add(int(best_candidate["target_node_id"]))

    return LayerPlan(
        method=method,
        accepted_pushes={nid: set(layers) for nid, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={nid: set(layers) for nid, layers in state.cloud_pushes.items()},
        evictions={nid: set(layers) for nid, layers in state.evictions.items()},
    )


def _retention_aware_replan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
) -> LayerPlan:
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)

    while state.remaining_budget > 0:
        best_candidate = planner._select_best_metric_bundle_candidate(
            state=state,
            score_fn=planner._retention_bundle_score,
            retention_scorer=planner._retention_keep_score,
        )

        if best_candidate is None:
            break

        planner._apply_candidate(state, best_candidate)

    return LayerPlan(
        method=method,
        accepted_pushes={node_id: set(layers) for node_id, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={node_id: set(layers) for node_id, layers in state.cloud_pushes.items()},
        evictions={node_id: set(layers) for node_id, layers in state.evictions.items()},
    )


def _pcache_replan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
) -> LayerPlan:
    rng = random.Random(seed)
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)

    while state.remaining_budget > 0:
        bundle_candidates = planner._collect_metric_bundle_candidates(
            state=state,
            score_fn=planner._pcache_bundle_score,
            retention_scorer=planner._pcache_keep_score,
        )
        if not bundle_candidates:
            break
        top_candidates = bundle_candidates[: min(4, len(bundle_candidates))]
        top_score = float(top_candidates[0]["score"])
        weights = []
        for candidate in top_candidates:
            score = float(candidate["score"])
            score_gap = max(0.0, top_score - score)
            probability_mass = math.exp(-2.0 * score_gap)
            if candidate["edge_transfers"]:
                probability_mass *= 1.15
            if not candidate["cloud_pushes"]:
                probability_mass *= 1.10
            weights.append(probability_mass)
        bundle_candidate = rng.choices(top_candidates, weights=weights, k=1)[0]
        planner._apply_candidate(state, bundle_candidate)

    for node_id in sorted(problem.nodes):
        candidate_layers = list(_candidate_layers_from_neighbors(problem, node_id))
        scored_layers = []
        for layer_id in candidate_layers:
            score = planner._pcache_score(node_id, layer_id)
            proximity = planner._cross_edge_proximity(node_id, layer_id)
            scored_layers.append((layer_id, score, proximity))
        scored_layers.sort(key=lambda item: (item[1], item[2], item[0]), reverse=True)

        if not scored_layers:
            continue

        layer_pool = scored_layers[: min(5, len(scored_layers))]
        ordered_layers = []
        while layer_pool:
            weights = [max(0.0, score) * (1.0 + proximity) + 0.01 for _, score, proximity in layer_pool]
            chosen_index = rng.choices(range(len(layer_pool)), weights=weights, k=1)[0]
            ordered_layers.append(layer_pool.pop(chosen_index)[0])

        for layer_id in ordered_layers:
            if layer_id in planner._available_layers(node_id, state):
                continue
            candidate = planner._build_candidate(
                target_node_id=node_id,
                layers={layer_id},
                state=state,
                protected_layers=set(),
                retention_scorer=planner._pcache_keep_score,
            )
            if candidate is None:
                continue

            score = planner._pcache_score(node_id, layer_id)
            if score <= 0.0:
                continue
            if candidate["cloud_pushes"] and candidate["edge_transfers"]:
                continue
            planner._apply_candidate(state, candidate)

    return LayerPlan(
        method=method,
        accepted_pushes={node_id: set(layers) for node_id, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={node_id: set(layers) for node_id, layers in state.cloud_pushes.items()},
        evictions={node_id: set(layers) for node_id, layers in state.evictions.items()},
    )


def _candidate_layers_from_neighbors(problem: RobustLayerProblem, node_id: int) -> Set[str]:
    layers: Set[str] = set()
    for service in _services_recoverable_from_node(problem, node_id):
        layers.update(service.required_layers)
    layers -= problem.initial_available_layers(node_id)
    return layers


def _services_recoverable_from_node(
    problem: RobustLayerProblem,
    node_id: int,
) -> List[AnalyticService]:
    services: List[AnalyticService] = []
    for service in problem.services.values():
        primary_node = problem.nodes[service.primary_node_id]
        if node_id in primary_node.neighbors:
            services.append(service)
    return services


def _global_layer_scores(problem: RobustLayerProblem) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for service in problem.services.values():
        for layer_id in service.required_layers:
            scores[layer_id] = scores.get(layer_id, 0.0) + service.weight
    return scores
