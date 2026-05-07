"""RPM-MC surrogate baseline (Pallewatta et al., IEEE TMC-style reliability placement).

Monte Carlo over independent Bernoulli node failures (using AnalyticNode.failure_prob)
estimates marginal improvement in neighbor-based recovery when the primary fails.
DI motivation: bonus when target and primary are in different correlated_risk_group.

Does not implement PSO (TSP), NSGA-II (RRP), or continuous-time Weibull MC from the paper.
"""

from __future__ import annotations

import random
from typing import Dict, List, Mapping, Optional, Set

from ch5.algorithms.robust_layer_game import (
    AnalyticRobustnessEvaluator,
    AnalyticService,
    LayerPlan,
    RobustLayerGame,
    RobustLayerProblem,
    _PlannerState,
    _candidate_layers_from_neighbors,
)

# Tunable weights (see thesis: RPM-MC surrogate)
MC_SAMPLES = 32
W_MC = 1.0
ALPHA_GREEDY = 0.25
BETA_DI = 0.2
CRIT_SCALE = 0.15


def _hypothetical_layers(problem: RobustLayerProblem, state: _PlannerState) -> Dict[int, Set[str]]:
    return {
        int(nid): set(problem.resident_layers(nid)) | set(state.current_cached_layers.get(nid, set()))
        for nid in problem.nodes
    }


def _affected_services(
    problem: RobustLayerProblem, target_node_id: int, layer_id: str,
) -> List[AnalyticService]:
    out: List[AnalyticService] = []
    for service in problem.services.values():
        if layer_id not in service.required_layers:
            continue
        primary = problem.nodes[service.primary_node_id]
        if target_node_id not in primary.neighbors:
            continue
        out.append(service)
    return out


def _can_recover_when_primary_failed(
    service: AnalyticService,
    hyp_layers: Mapping[int, Set[str]],
    failed: Set[int],
    problem: RobustLayerProblem,
) -> bool:
    p = service.primary_node_id
    if p not in failed:
        return True
    primary = problem.nodes[p]
    for j in sorted(primary.neighbors):
        if j in failed:
            continue
        node = problem.nodes.get(j)
        if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, service):
            continue
        if service.required_layers <= hyp_layers.get(j, set()):
            return True
    return False


def _mc_marginal_gain(
    problem: RobustLayerProblem,
    state: _PlannerState,
    target_node_id: int,
    layer_id: str,
    rng: random.Random,
) -> float:
    """Expected (over failure samples) sum of per-service recoverability improvements."""
    affected = _affected_services(problem, target_node_id, layer_id)
    if not affected:
        return 0.0

    before = _hypothetical_layers(problem, state)
    after: Dict[int, Set[str]] = {k: set(v) for k, v in before.items()}
    if layer_id in before.get(target_node_id, set()):
        return 0.0
    after.setdefault(target_node_id, set())
    after[target_node_id] = before.get(target_node_id, set()) | {layer_id}

    total_delta = 0.0
    for _ in range(MC_SAMPLES):
        failed = {
            int(nid) for nid in problem.nodes
            if rng.random() < max(0.0, min(1.0, problem.nodes[nid].failure_prob))
        }
        for s in affected:
            p = s.primary_node_id
            if p not in failed:
                continue
            b = _can_recover_when_primary_failed(s, before, failed, problem)
            a = _can_recover_when_primary_failed(s, after, failed, problem)
            total_delta += float(a) - float(b)

    return total_delta / float(MC_SAMPLES)


def _di_multiplier(problem: RobustLayerProblem, target_node_id: int, layer_id: str) -> float:
    for service in _affected_services(problem, target_node_id, layer_id):
        t = problem.nodes[target_node_id]
        p = problem.nodes[service.primary_node_id]
        if t.correlated_risk_group != p.correlated_risk_group:
            return 1.0 + BETA_DI
    return 1.0


def _crit_weight(problem: RobustLayerProblem, target_node_id: int, layer_id: str) -> float:
    affected = _affected_services(problem, target_node_id, layer_id)
    if not affected:
        return 1.0
    mx = max(max(s.criticality, s.weight) for s in affected)
    max_global = max((max(s.criticality, s.weight) for s in problem.services.values()), default=1.0)
    return 1.0 + CRIT_SCALE * min(1.0, mx / max(1.0, max_global))


def _rpm_mc_replan(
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
        best_candidate: Optional[Dict[str, object]] = None
        best_score = 0.0

        for node_id in sorted(problem.nodes):
            for layer_id in sorted(_candidate_layers_from_neighbors(problem, node_id)):
                if layer_id in planner._available_layers(node_id, state):
                    continue
                rng = random.Random((seed * 1_000_003 + node_id * 7_919 + hash(layer_id)) % (2**31))
                gain_mc = _mc_marginal_gain(problem, state, node_id, layer_id, rng)
                greedy_m = planner._greedy_step_score(node_id, layer_id, state)
                di_m = _di_multiplier(problem, node_id, layer_id)
                cw = _crit_weight(problem, node_id, layer_id)

                candidate = planner._build_candidate(
                    target_node_id=node_id,
                    layers={layer_id},
                    state=state,
                    protected_layers=set(),
                    allow_eviction=True,
                    retention_scorer=planner._retention_score,
                    supply_selector=planner._greedy_supply_action,
                )
                if candidate is None:
                    continue

                reconfig_cost = (
                    candidate["edge_transfer_cost"]
                    + candidate["cloud_pull_cost"]
                    + candidate["eviction_cost"]
                )
                num = W_MC * gain_mc + ALPHA_GREEDY * greedy_m
                score = (num * di_m * cw) / max(reconfig_cost, 1.0)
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
