from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Set, Tuple

from ch5.algorithms.robust_layer_game import (
    AnalyticNode,
    AnalyticRobustnessEvaluator,
    AnalyticService,
    EdgeTransfer,
    LayerPlan,
    RobustLayerProblem,
    _PlannerState,
    _services_recoverable_from_node,
)
from ch5.algorithms.ambiguity import (
    AmbiguitySet,
    WorstCaseSearch,
    build_ambiguity_set,
)
from ch5.algorithms.follower_lp import solve_follower_lp


# ---------------------------------------------------------------------------
# Legacy 2x2+1 scenario generator kept for compatibility
# ---------------------------------------------------------------------------


@dataclass
class DRScenario:
    """A fault scenario with per-node failure probabilities."""
    name: str
    failure_probs: Dict[int, float]


class DRScenarioGenerator:
    """Generate 5 physically-grounded fault scenarios from a 2x2+1 framework.

    Two orthogonal fault dimensions:
      - Vulnerability f_vul: how likely a node is to fail (max resource utilization)
      - Recovery Difficulty f_diff: how hard it is to recover (1 / (|neighbors| + 1))

    Two perturbation modes:
      - Independent: each node perturbed individually
      - Correlated: nodes in same risk group perturbed together (amplified by group size)

    Produces 5 scenarios: 1 nominal + 4 from 2 dimensions x 2 modes.
    """

    def __init__(self, problem: RobustLayerProblem, epsilon: float = 0.3):
        self.problem = problem
        self.epsilon = epsilon

    def generate(self) -> List[DRScenario]:
        nodes = self.problem.nodes
        node_ids = sorted(nodes.keys())

        f_vul = self._compute_vulnerability(node_ids)
        f_diff = self._compute_recovery_difficulty(node_ids)
        group_sizes = self._compute_group_sizes(node_ids)
        total_nodes = max(len(node_ids), 1)

        scenarios: List[DRScenario] = []

        scenarios.append(DRScenario(
            name="omega_0_nominal",
            failure_probs={nid: nodes[nid].failure_prob for nid in node_ids},
        ))

        spec = [
            ("omega_1_vul_ind", 1.0, 0.0, False),
            ("omega_2_vul_corr", 1.0, 0.0, True),
            ("omega_3_diff_ind", 0.0, 1.0, False),
            ("omega_4_vul_diff_corr", 1.0, 1.0, True),
        ]

        for name, a1, a2, correlated in spec:
            probs: Dict[int, float] = {}
            for nid in node_ids:
                q_hat = nodes[nid].failure_prob
                gamma = 1.0
                if correlated:
                    gs = group_sizes.get(nodes[nid].correlated_risk_group, 1)
                    gamma = 1.0 + 0.5 * gs / total_nodes
                perturbation = self.epsilon * (a1 * f_vul[nid] + a2 * f_diff[nid]) * gamma
                probs[nid] = max(0.0, min(0.95, q_hat + perturbation))
            scenarios.append(DRScenario(name=name, failure_probs=probs))

        return scenarios

    def _compute_vulnerability(self, node_ids: List[int]) -> Dict[int, float]:
        """f_vul = max(cpu_util, mem_util, sto_util), normalized to [0,1]."""
        raw: Dict[int, float] = {}
        for nid in node_ids:
            n = self.problem.nodes[nid]
            total_cpu = n.free_cpu + 1e-9
            total_mem = n.free_memory + 1e-9
            total_sto = n.free_storage + 1e-9
            cpu_u = 1.0 - n.free_cpu / total_cpu
            mem_u = 1.0 - n.free_memory / total_mem
            sto_u = 1.0 - n.free_storage / total_sto
            raw[nid] = max(cpu_u, mem_u, sto_u, n.risk_score, n.failure_prob)
        mx = max(raw.values(), default=1.0) or 1.0
        return {nid: raw[nid] / mx for nid in node_ids}

    def _compute_recovery_difficulty(self, node_ids: List[int]) -> Dict[int, float]:
        """f_diff = 1 / (|neighbors| + 1), normalized to [0,1]."""
        raw: Dict[int, float] = {}
        for nid in node_ids:
            raw[nid] = 1.0 / (len(self.problem.nodes[nid].neighbors) + 1)
        mx = max(raw.values(), default=1.0) or 1.0
        return {nid: raw[nid] / mx for nid in node_ids}

    def _compute_group_sizes(self, node_ids: List[int]) -> Dict[str, int]:
        groups: Dict[str, int] = {}
        for nid in node_ids:
            g = self.problem.nodes[nid].correlated_risk_group
            groups[g] = groups.get(g, 0) + 1
        return groups


def _init_state(problem: RobustLayerProblem) -> _PlannerState:
    return _PlannerState(
        current_cached_layers={
            nid: problem.initial_cached_layers(nid) for nid in problem.nodes
        },
        evictable_initial_layers={
            nid: problem.initial_cached_layers(nid) for nid in problem.nodes
        },
        remaining_budget=int(problem.push_budget or 0),
        guard_usage={nid: 0 for nid in problem.nodes},
    )


def _available(problem: RobustLayerProblem, nid: int, state: _PlannerState) -> Set[str]:
    return problem.resident_layers(nid) | state.current_cached_layers[nid]


def _layer_recovery_value(
    problem: RobustLayerProblem, nid: int, lid: str,
    state: _PlannerState, lam: float,
) -> float:
    current = _available(problem, nid, state)
    if lid in current:
        return 0.0

    reuse = sum(1 for s in problem.services.values() if lid in s.required_layers)
    sharing = 0.25 * min(reuse / max(len(problem.services), 1), 1.0)

    val = 0.0
    for svc in _services_recoverable_from_node(problem, nid):
        if lid not in svc.required_layers:
            continue
        before = svc.required_layers - current
        if lid not in before:
            continue
        after = before - {lid}

        risk = problem.nodes[svc.primary_node_id].failure_prob
        w = max(svc.criticality, svc.weight)
        crit = 1.5 if svc.is_critical else 1.0

        if not after:
            gain = 5.0
        elif len(after) == 1:
            gain = 2.0
        else:
            gain = 1.0 / max(len(before), 1)

        bq = max(0.0, 1.0 - problem.nodes[nid].failure_prob)
        if problem.nodes[svc.primary_node_id].correlated_risk_group == problem.nodes[nid].correlated_risk_group:
            bq *= 0.4

        val += w * risk * gain * crit * (0.7 + 0.3 * bq)

    return lam * (val + sharing)


def _select_supply(
    problem: RobustLayerProblem, lid: str, target: int, state: _PlannerState,
) -> Tuple[str, Optional[int]]:
    best_src: Optional[int] = None
    best_cost = float("inf")
    for src in problem.nodes:
        if src == target:
            continue
        src_has = (
            lid in problem.resident_layers(src)
            or lid in problem.initial_cached_layers(src)
            or lid in state.current_cached_layers.get(src, set())
        )
        if not src_has:
            continue
        c = problem.edge_transfer_cost(src, target, lid)
        if c < best_cost:
            best_cost = c
            best_src = src
    cloud_cost = problem.cloud_push_cost(lid)
    if best_src is not None and best_cost < cloud_cost * 0.9:
        return "edge", best_src
    return "cloud", None


def _evict_for_space(
    problem: RobustLayerProblem, nid: int, need: int,
    protected: Set[str], state: _PlannerState, lam: float,
) -> Optional[Set[str]]:
    used = problem.layer_bytes(state.current_cached_layers[nid])
    free = problem.extra_cache_capacity(nid) - used
    if need <= free:
        return set()
    deficit = need - free
    evictable = [
        lid for lid in state.evictable_initial_layers[nid]
        if lid not in protected
    ]
    evictable.sort(key=lambda lid: (
        _layer_recovery_value(problem, nid, lid, state, lam), lid
    ))
    picked: Set[str] = set()
    freed = 0
    for lid in evictable:
        picked.add(lid)
        freed += problem.layer_sizes.get(lid, 0)
        if freed >= deficit:
            return picked
    return None


def _build_push_candidate(
    problem: RobustLayerProblem, nid: int, layers: Set[str],
    state: _PlannerState, protected: Set[str], lam: float,
) -> Optional[Dict[str, object]]:
    current = _available(problem, nid, state)
    conflict_free = set()
    for lid in layers:
        if not problem.has_conflict(nid, lid, current | conflict_free):
            conflict_free.add(lid)
    if not conflict_free:
        return None
    layers = conflict_free

    edge_transfers: List[EdgeTransfer] = []
    cloud_pushes: Set[str] = set()
    edge_cost = 0.0
    cloud_cost = 0.0
    for lid in sorted(layers):
        action, src = _select_supply(problem, lid, nid, state)
        if action == "edge" and src is not None:
            edge_transfers.append(EdgeTransfer(lid, src, nid))
            edge_cost += problem.edge_transfer_cost(src, nid, lid)
        else:
            cloud_pushes.add(lid)
            cloud_cost += problem.cloud_push_cost(lid)

    add_bytes = problem.layer_bytes(layers)
    if add_bytes > state.remaining_budget:
        return None
    evictions = _evict_for_space(problem, nid, add_bytes, protected, state, lam)
    if evictions is None:
        return None

    eviction_cost = sum(problem.eviction_cost(lid) for lid in evictions)
    return {
        "target_node_id": nid, "layers": set(layers), "evictions": set(evictions),
        "edge_transfers": edge_transfers, "cloud_pushes": cloud_pushes,
        "edge_transfer_cost": edge_cost, "cloud_pull_cost": cloud_cost,
        "eviction_cost": eviction_cost,
    }


def _apply(problem: RobustLayerProblem, state: _PlannerState,
           candidate: Mapping[str, object]) -> None:
    target = int(candidate["target_node_id"])
    layers: Set[str] = set(candidate["layers"])
    evictions: Set[str] = set(candidate["evictions"])
    if evictions:
        state.current_cached_layers[target] -= evictions
        state.evictable_initial_layers[target] -= evictions
        state.evictions.setdefault(target, set()).update(evictions)
    for t in candidate["edge_transfers"]:
        state.edge_transfers.append(t)
    if candidate["cloud_pushes"]:
        state.cloud_pushes.setdefault(target, set()).update(candidate["cloud_pushes"])
    state.current_cached_layers[target].update(layers)
    state.accepted_layers.setdefault(target, set()).update(layers)
    state.remaining_budget -= problem.layer_bytes(layers)


def _snapshot(state: _PlannerState) -> _PlannerState:
    return _PlannerState(
        current_cached_layers={n: set(l) for n, l in state.current_cached_layers.items()},
        evictable_initial_layers={n: set(l) for n, l in state.evictable_initial_layers.items()},
        remaining_budget=state.remaining_budget,
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={n: set(l) for n, l in state.cloud_pushes.items()},
        evictions={n: set(l) for n, l in state.evictions.items()},
        accepted_layers={n: set(l) for n, l in state.accepted_layers.items()},
        guard_assignments=dict(state.guard_assignments),
        selected_bundles={s: dict(b) for s, b in state.selected_bundles.items()},
        guard_usage=dict(state.guard_usage),
        leader_budget_used=state.leader_budget_used,
    )


def _state_to_plan(state: _PlannerState) -> LayerPlan:
    return LayerPlan(
        method="slg_cache",
        proposed_pushes={n: set(l) for n, l in state.accepted_layers.items()},
        accepted_pushes={n: set(l) for n, l in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={n: set(l) for n, l in state.cloud_pushes.items()},
        evictions={n: set(l) for n, l in state.evictions.items()},
        guard_assignments=dict(state.guard_assignments),
        selected_bundles={s: dict(b) for s, b in state.selected_bundles.items()},
        leader_budget_used=state.leader_budget_used,
    )


class EdgeFollower:
    def __init__(self, problem: RobustLayerProblem, node_id: int, seed: int = 42):
        self.problem = problem
        self.nid = node_id
        self.rng = random.Random(seed)

    def best_response(self, offered: Set[str], state: _PlannerState,
                      lam: float = 0.6) -> Optional[Dict[str, object]]:
        current = _available(self.problem, self.nid, state)
        useful = {lid for lid in offered if lid not in current}
        if not useful:
            near_complete = self._find_near_complete_layers(current, state, lam)
            useful = near_complete
        if not useful:
            return None

        scored = []
        for lid in useful:
            v = _layer_recovery_value(self.problem, self.nid, lid, state, lam)
            sz = max(self.problem.layer_sizes.get(lid, 1), 1)
            scored.append((lid, v / sz))
        scored.sort(key=lambda x: (-x[1], x[0]))

        accepted: Set[str] = set()
        for lid, _ in scored:
            if lid in current or lid in accepted:
                continue
            test_layers = accepted | {lid}
            protected = set()
            for svc in _services_recoverable_from_node(self.problem, self.nid):
                protected.update(svc.required_layers)
            c = _build_push_candidate(
                self.problem, self.nid, test_layers, state, protected, lam,
            )
            if c is not None:
                accepted.add(lid)

        if not accepted:
            return None
        protected = set()
        for svc in _services_recoverable_from_node(self.problem, self.nid):
            protected.update(svc.required_layers)
        return _build_push_candidate(
            self.problem, self.nid, accepted, state, protected, lam,
        )

    def _find_near_complete_layers(
        self, current: Set[str], state: _PlannerState, lam: float,
    ) -> Set[str]:
        needed: Set[str] = set()
        for svc in _services_recoverable_from_node(self.problem, self.nid):
            missing = svc.required_layers - current
            if 0 < len(missing) <= 2:
                for lid in missing:
                    for neighbor in self.problem.nodes[self.nid].neighbors:
                        if lid in self.problem.initial_available_layers(neighbor):
                            needed.add(lid)
                            break
        return needed


class DRCloudLeader:
    """Distributionally robust Stackelberg layer-caching optimizer (DR-SLG).

    Uses a unified DRO-GCC (DRO-Guided Critical Coverage) loop that merges
    critical service coverage and robust marginal enhancement into a single
    leader step.  Each outer iteration consists of:

      Step 1 — Leader DRO-GCC push: search worst-case q under adaptive
               epsilon, then push complete layer sets for top-priority
               uncovered services followed by marginal-value pushes.
      Step 2 — Follower LP response with counter-proposals: each edge
               node solves an acceptance/eviction LP and reports preferred
               alternatives for rejected layers.
      Step 3 — Leader adaptation: redistribute evicted layers guided by
               follower counter-proposals.

    The adaptive robustness radius (ARR) shrinks epsilon as layer readiness
    improves, preventing over-conservatism when coverage is already high.
    """

    def __init__(self, problem: RobustLayerProblem, seed: int = 42,
                 epsilon: float = 0.3, num_scenarios: int = 5,
                 gamma_fraction: float = 0.4,
                 worst_case_max_eval: int = 80,
                 follower_solver: str = "lp",
                 skip_follower: bool = False,
                 skip_csg: bool = False,
                 disable_sharing_amp: bool = False,
                 max_outer_iterations: int = 10,
                 eq_tolerance: float = 0.005,
                 follower_alpha: float = 0.6,
                 adaptive_beta: float = 0.6,
                 ood_weight: float = 0.25,
                 ood_shift_epsilon: float = 0.6,
                 disable_adaptive_epsilon: bool = False,
                 disable_counter_proposal: bool = False):
        self.problem = problem
        self.rng = random.Random(seed)
        self.evaluator = AnalyticRobustnessEvaluator(problem)
        self.epsilon = epsilon
        self.gamma_fraction = gamma_fraction
        self.worst_case_max_eval = worst_case_max_eval
        self.follower_solver = follower_solver
        self.skip_follower = skip_follower
        self.skip_csg = skip_csg
        self.disable_sharing_amp = disable_sharing_amp
        self.max_outer_iterations = max_outer_iterations
        self.eq_tolerance = eq_tolerance
        self.follower_alpha = follower_alpha
        self.adaptive_beta = adaptive_beta
        self.ood_weight = ood_weight
        self.ood_shift_epsilon = ood_shift_epsilon
        self.disable_adaptive_epsilon = disable_adaptive_epsilon
        self.disable_counter_proposal = disable_counter_proposal
        self.convergence_history: List[Dict[str, float]] = []
        self.outer_convergence_history: List[Dict[str, float]] = []
        self.fine_grained_convergence = False
        self._initial_budget = int(problem.push_budget or 0)
        self._layer_reuse_cache: Optional[Dict[str, int]] = None
        self._ood_probe_cache: Optional[List[Dict[int, float]]] = None

    # ------------------------------------------------------------------
    # Readiness & adaptive epsilon
    # ------------------------------------------------------------------

    def _compute_readiness_ratio(self, state: _PlannerState) -> float:
        """Weighted layer readiness ratio across critical services."""
        critical = self._critical_services()
        if not critical:
            return 0.0
        total_weight = 0.0
        weighted_ready = 0.0
        for svc in critical:
            w = max(svc.criticality, svc.weight)
            risk = self.problem.nodes[svc.primary_node_id].failure_prob
            svc_weight = w * risk
            total_weight += svc_weight

            primary = self.problem.nodes[svc.primary_node_id]
            best_ratio = 0.0
            for nid in sorted(primary.neighbors):
                if nid == svc.primary_node_id:
                    continue
                current = _available(self.problem, nid, state)
                if not svc.required_layers:
                    continue
                ratio = len(current & svc.required_layers) / len(svc.required_layers)
                best_ratio = max(best_ratio, ratio)
            weighted_ready += svc_weight * best_ratio
        return weighted_ready / max(total_weight, 1e-9)

    def _adaptive_epsilon(self, state: _PlannerState) -> float:
        """ARR: epsilon_k = epsilon_0 * (1 - beta * readiness_ratio)."""
        if self.disable_adaptive_epsilon or self.epsilon < 1e-9:
            return self.epsilon
        rr = self._compute_readiness_ratio(state)
        return self.epsilon * (1.0 - self.adaptive_beta * min(rr, 1.0))

    def _ood_enabled(self) -> bool:
        return self.epsilon > 1e-9 and self.ood_weight > 1e-9

    def _ensemble_weights(self) -> Tuple[float, float, float]:
        if not self._ood_enabled():
            return 1.0, 0.0, 0.0
        wc_w = min(0.25, self.epsilon / 1.2)
        ood_w = max(0.0, min(self.ood_weight, 0.5))
        nom_w = max(0.0, 1.0 - wc_w - ood_w)
        total = nom_w + wc_w + ood_w
        if total <= 1e-9:
            return 1.0, 0.0, 0.0
        return nom_w / total, wc_w / total, ood_w / total

    def _ensemble_push_value(self, nom_val: float, wc_val: float, ood_val: float) -> float:
        nom_w, wc_w, ood_w = self._ensemble_weights()
        return nom_w * nom_val + wc_w * wc_val + ood_w * ood_val

    def _ood_probe_mappings(self) -> List[Dict[int, float]]:
        if not self._ood_enabled():
            return []
        if self._ood_probe_cache is None:
            generator = DRScenarioGenerator(self.problem, epsilon=self.ood_shift_epsilon)
            self._ood_probe_cache = [
                dict(ds.failure_probs)
                for ds in generator.generate()
                if ds.name != "omega_0_nominal"
            ]
        return self._ood_probe_cache

    @staticmethod
    def _mean_of_tail(values: List[float], take_lowest: bool) -> float:
        if not values:
            return 0.0
        ordered = sorted(values, reverse=not take_lowest)
        take = min(2, len(ordered))
        return sum(ordered[:take]) / take

    def _ood_probe_objective(self, state: _PlannerState, lam: float) -> float:
        if not self._ood_enabled():
            return self._nominal_objective(state, lam)
        plan = _state_to_plan(state)
        plan.method = "dr_slg_cache"
        scores = [
            self.evaluator.score_under_q(plan, q_mapping)
            for q_mapping in self._ood_probe_mappings()
        ]
        return self._mean_of_tail(scores, take_lowest=True)

    def _ensemble_objective(
        self, state: _PlannerState, ambiguity: AmbiguitySet, lam: float,
    ) -> float:
        nom_obj = self._nominal_objective(state, lam)
        if not self._ood_enabled():
            return nom_obj
        wc_obj = self._worst_case_objective(state, ambiguity, lam)
        ood_obj = self._ood_probe_objective(state, lam)
        return self._ensemble_push_value(nom_obj, wc_obj, ood_obj)

    # ------------------------------------------------------------------
    # Main optimization loop — unified DRO-GCC
    # ------------------------------------------------------------------

    def optimize(self, lam: float = 0.6, max_iter: int = 25) -> LayerPlan:
        state = _init_state(self.problem)
        self.convergence_history.clear()
        self.outer_convergence_history.clear()

        eps_k = self._adaptive_epsilon(state)
        ambiguity = build_ambiguity_set(
            self.problem, eps_k, gamma_fraction=self.gamma_fraction,
        )

        self._record_convergence(-1.0, state, ambiguity, lam, outer_iteration=0)

        best_obj = self._worst_case_objective(state, ambiguity, lam)
        best_state = _snapshot(state)
        prev_layer_snapshot = self._take_layer_snapshot(state)
        consecutive_stable = 0
        follower_hints: Dict[int, Dict] = {}

        for outer_k in range(self.max_outer_iterations):
            pre_evictions = self._collect_evictions(state)

            eps_k = self._adaptive_epsilon(state)
            ambiguity = build_ambiguity_set(
                self.problem, eps_k, gamma_fraction=self.gamma_fraction,
            )

            iter_budget = max(3, max_iter // (outer_k + 1))
            self._dro_gcc_push(
                state, ambiguity, lam, iter_budget,
                outer_iteration=outer_k,
                follower_hints=follower_hints,
            )

            post_leader_obj = self._worst_case_objective(state, ambiguity, lam)

            if not self.skip_follower:
                follower_hints = self._phase3_follower_response(
                    state, ambiguity, lam,
                )
            else:
                follower_hints = {}
            post_follower_obj = self._worst_case_objective(state, ambiguity, lam)

            new_evictions = self._collect_evictions(state) - pre_evictions
            if new_evictions and outer_k < self.max_outer_iterations - 1:
                self._leader_redistribute(
                    state, new_evictions, ambiguity, lam,
                    follower_hints=follower_hints,
                )
                post_follower_obj = self._worst_case_objective(state, ambiguity, lam)

            cur_snapshot = self._take_layer_snapshot(state)
            strategy_delta = self._count_strategy_changes(
                prev_layer_snapshot, cur_snapshot,
            )
            prev_layer_snapshot = cur_snapshot

            gap = abs(post_follower_obj - post_leader_obj)
            self._record_outer_convergence(
                outer_k, state, ambiguity, lam,
                leader_obj=post_leader_obj,
                follower_obj=post_follower_obj,
                gap=gap,
                strategy_delta=strategy_delta,
                evictions_this_round=len(new_evictions),
            )

            if post_follower_obj > best_obj:
                best_obj = post_follower_obj
                best_state = _snapshot(state)

            if gap < self.eq_tolerance and strategy_delta == 0:
                consecutive_stable += 1
                if consecutive_stable >= 2:
                    break
            else:
                consecutive_stable = 0

        self._restore_state(state, best_state)
        self._detect_implicit_guards(state)

        plan = _state_to_plan(state)
        plan.method = "dr_slg_cache"
        return plan

    # ------------------------------------------------------------------
    # Strategy tracking helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _take_layer_snapshot(
        state: _PlannerState,
    ) -> Set[Tuple[int, str]]:
        result: Set[Tuple[int, str]] = set()
        for nid, layers in state.current_cached_layers.items():
            for lid in layers:
                result.add((nid, lid))
        return result

    @staticmethod
    def _collect_evictions(state: _PlannerState) -> Set[Tuple[int, str]]:
        result: Set[Tuple[int, str]] = set()
        for nid, layers in state.evictions.items():
            for lid in layers:
                result.add((nid, lid))
        return result

    @staticmethod
    def _count_strategy_changes(
        prev: Set[Tuple[int, str]], cur: Set[Tuple[int, str]],
    ) -> int:
        return len(prev.symmetric_difference(cur))

    def _leader_redistribute(
        self,
        state: _PlannerState,
        evicted_pairs: Set[Tuple[int, str]],
        ambiguity: AmbiguitySet,
        lam: float,
        follower_hints: Optional[Dict[int, Dict]] = None,
    ) -> None:
        """After Follower evictions, Leader tries to place evicted layers
        elsewhere, guided by follower counter-proposals.

        Nodes that reported ``rejected_all`` in counter-proposals are
        deprioritized.  Only redistributes the top 60% most valuable evicted
        layers per round, leaving the remainder for future rounds.
        """
        worst_q, _ = self._search_worst_case(state, ambiguity)
        hints = follower_hints or {}

        scored_evictions: List[Tuple[float, int, str]] = []
        for nid, lid in evicted_pairs:
            val = self._layer_value_under_q(nid, lid, state, worst_q, lam)
            scored_evictions.append((val, nid, lid))
        scored_evictions.sort(reverse=True)

        redist_limit = max(1, int(len(scored_evictions) * 0.6))
        redistributed = 0

        for val, src_nid, lid in scored_evictions:
            if redistributed >= redist_limit:
                break
            if state.remaining_budget <= 0:
                break
            layer_sz = self.problem.layer_sizes.get(lid, 0)
            best_alt: Optional[Tuple[float, int]] = None
            for nid in self.problem.nodes:
                if nid == src_nid:
                    continue
                current = _available(self.problem, nid, state)
                if lid in current:
                    continue

                nh = hints.get(nid, {})
                if nh.get("rejected_all"):
                    continue
                max_bytes = nh.get("max_accept_bytes", float("inf"))
                if layer_sz > max_bytes:
                    continue

                rejected_set = set(nh.get("rejected_layers", []))
                if lid in rejected_set:
                    continue

                used = self.problem.layer_bytes(
                    state.current_cached_layers.get(nid, set())
                )
                cap = max(self.problem.extra_cache_capacity(nid), 1)
                pressure = used / cap
                if pressure > 0.85:
                    continue

                candidate_val = self._layer_value_under_q(nid, lid, state, worst_q, lam)
                if candidate_val <= 0:
                    continue

                evictable_set = set(nh.get("evictable_layers", []))
                evictable_bonus = 1.15 if evictable_set else 1.0

                score = candidate_val * (1.0 - pressure) * evictable_bonus
                if best_alt is None or score > best_alt[0]:
                    best_alt = (score, nid)

            if best_alt is not None:
                _, alt_nid = best_alt
                c = _build_push_candidate(
                    self.problem, alt_nid, {lid}, state, set(), lam,
                )
                if c is not None:
                    _apply(self.problem, state, c)
                    redistributed += 1

    # ------------------------------------------------------------------
    # Phase 1: Critical Service Coverage Guarantee
    # ------------------------------------------------------------------

    def _phase1_critical_service_guarantee(self, state: _PlannerState,
                                           lam: float) -> None:
        phase1_cap = int(self._initial_budget * 0.25)
        phase1_used = 0

        critical = self._critical_services()
        if not critical:
            return

        completed_sids: Set[str] = set()

        while phase1_used < phase1_cap and state.remaining_budget > 0:
            best = self._best_service_completion(state, critical, completed_sids, lam)
            if best is None:
                break
            svc, nid, missing_layers, priority = best
            total_bytes = self.problem.layer_bytes(missing_layers)
            if total_bytes > state.remaining_budget or phase1_used + total_bytes > phase1_cap:
                smaller = self._try_partial_completion(
                    state, svc, nid, missing_layers, lam,
                    budget_left=min(state.remaining_budget, phase1_cap - phase1_used),
                )
                if smaller:
                    for lid in smaller:
                        c = _build_push_candidate(self.problem, nid, {lid}, state, svc.required_layers, lam)
                        if c is not None:
                            _apply(self.problem, state, c)
                            phase1_used += self.problem.layer_sizes.get(lid, 0)
                    completed_sids.add(svc.service_id)
                else:
                    completed_sids.add(svc.service_id)
                continue

            c = _build_push_candidate(self.problem, nid, missing_layers, state, svc.required_layers, lam)
            if c is not None:
                _apply(self.problem, state, c)
                phase1_used += total_bytes
                completed_sids.add(svc.service_id)
            else:
                for lid in sorted(missing_layers, key=lambda l: self.problem.layer_sizes.get(l, 0)):
                    c = _build_push_candidate(self.problem, nid, {lid}, state, svc.required_layers, lam)
                    if c is not None:
                        _apply(self.problem, state, c)
                        phase1_used += self.problem.layer_sizes.get(lid, 0)
                completed_sids.add(svc.service_id)

    def _best_service_completion(
        self, state: _PlannerState, critical: List[AnalyticService],
        completed_sids: Set[str], lam: float,
    ) -> Optional[Tuple[AnalyticService, int, Set[str], float]]:
        reuse = self._get_layer_reuse()
        total_svc = max(len(self.problem.services), 1)
        best: Optional[Tuple[AnalyticService, int, Set[str], float]] = None

        for svc in critical:
            if svc.service_id in completed_sids:
                continue
            primary = self.problem.nodes[svc.primary_node_id]
            risk = primary.failure_prob
            w = max(svc.criticality, svc.weight)

            for nid in sorted(primary.neighbors):
                if nid == svc.primary_node_id:
                    continue
                node = self.problem.nodes.get(nid)
                if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                    continue

                current = _available(self.problem, nid, state)
                missing = svc.required_layers - current
                if not missing:
                    completed_sids.add(svc.service_id)
                    continue

                cost_bytes = max(self.problem.layer_bytes(missing), 1)

                sharing_bonus = 0.0
                if not self.disable_sharing_amp:
                    for lid in missing:
                        k = reuse.get(lid, 1)
                        sharing_bonus += 0.3 * (k / total_svc) ** 0.5

                corr_penalty = 0.0
                if primary.correlated_risk_group == node.correlated_risk_group:
                    corr_penalty = 0.4
                reliability = max(0.0, 1.0 - node.failure_prob) * (1.0 - corr_penalty)

                completion_bonus = 3.0 if len(missing) <= 2 else (1.5 if len(missing) <= 4 else 1.0)
                priority = w * risk * reliability * completion_bonus * (1.0 + sharing_bonus) / cost_bytes

                if priority <= 0:
                    continue
                if best is None or priority > best[3]:
                    best = (svc, nid, missing, priority)

        return best

    def _try_partial_completion(
        self, state: _PlannerState, svc: AnalyticService,
        nid: int, missing: Set[str], lam: float, budget_left: int,
    ) -> List[str]:
        sorted_layers = sorted(missing, key=lambda l: self.problem.layer_sizes.get(l, 0))
        result: List[str] = []
        used = 0
        for lid in sorted_layers:
            sz = self.problem.layer_sizes.get(lid, 0)
            if used + sz > budget_left:
                continue
            result.append(lid)
            used += sz
        return result

    # ------------------------------------------------------------------
    # Worst-case search & marginal value computation
    # ------------------------------------------------------------------

    def _search_worst_case(
        self, state: _PlannerState, ambiguity: AmbiguitySet,
    ) -> Tuple[Dict[int, float], float]:
        plan = _state_to_plan(state)
        plan.method = "dr_slg_cache"
        searcher = WorstCaseSearch(
            self.problem,
            self.evaluator,
            ambiguity,
            max_eval=self.worst_case_max_eval,
        )
        return searcher.find_worst_case(plan)

    def _worst_case_objective(
        self, state: _PlannerState, ambiguity: AmbiguitySet, lam: float,
    ) -> float:
        """Compute the worst-case robustness_cost_score over Q_epsilon."""
        _, worst_score = self._search_worst_case(state, ambiguity)
        return worst_score

    def _compute_robust_marginals(
        self, state: _PlannerState, worst_q: Dict[int, float], lam: float,
        follower_hints: Optional[Dict[int, Dict]] = None,
    ) -> List[Tuple[int, str, float]]:
        """Compute marginal push values using nominal, in-range worst-case,
        and explicit OOD stress probes when DRO is enabled."""
        hints = follower_hints or {}
        max_layer_cost = max(
            (self.problem.cloud_push_cost(lid) for lid in self.problem.layer_sizes),
            default=1.0,
        )
        cost_scale = max(max_layer_cost, 1.0)
        reuse = self._get_layer_reuse()
        total_svc = max(len(self.problem.services), 1)

        nominal_q: Dict[int, float] = {
            nid: self.problem.nodes[nid].failure_prob
            for nid in self.problem.nodes
        }
        ood_probes = self._ood_probe_mappings()

        marginals: List[Tuple[int, str, float]] = []
        for nid in self.problem.nodes:
            current = _available(self.problem, nid, state)
            nh = hints.get(nid, {})
            rejected_set = set(nh.get("rejected_layers", []))
            has_evictable = bool(nh.get("evictable_layers"))

            for svc in _services_recoverable_from_node(self.problem, nid):
                for lid in svc.required_layers:
                    if lid in current:
                        continue
                    wc_val = self._layer_value_under_q(nid, lid, state, worst_q, lam)
                    nom_val = self._layer_value_under_q(nid, lid, state, nominal_q, lam)
                    if ood_probes:
                        ood_vals = [
                            self._layer_value_under_q(nid, lid, state, q_probe, lam)
                            for q_probe in ood_probes
                        ]
                        ood_val = self._mean_of_tail(ood_vals, take_lowest=True)
                    else:
                        ood_val = nom_val
                    val = self._ensemble_push_value(nom_val, wc_val, ood_val)
                    if val <= 0:
                        continue

                    if not self.disable_sharing_amp:
                        k = reuse.get(lid, 1)
                        val *= 1.0 + 0.5 * (k / total_svc) ** 0.5

                    if lid in rejected_set:
                        val *= 0.6
                    elif has_evictable:
                        val *= 1.08

                    cost_norm = self.problem.cloud_push_cost(lid) / cost_scale
                    net = val - (1.0 - lam) * cost_norm
                    if net <= 0:
                        continue
                    marginals.append((nid, lid, net))

        seen: Set[Tuple[int, str]] = set()
        deduped: List[Tuple[int, str, float]] = []
        for nid, lid, score in sorted(marginals, key=lambda x: x[2], reverse=True):
            if (nid, lid) not in seen:
                seen.add((nid, lid))
                deduped.append((nid, lid, score))
        return deduped

    def _layer_value_under_q(
        self, nid: int, lid: str, state: _PlannerState,
        q_mapping: Dict[int, float], lam: float,
    ) -> float:
        """Compute layer marginal value under a specific q vector."""
        current = _available(self.problem, nid, state)
        if lid in current:
            return 0.0

        val = 0.0
        for svc in _services_recoverable_from_node(self.problem, nid):
            if lid not in svc.required_layers:
                continue
            before = svc.required_layers - current
            if lid not in before:
                continue
            after = before - {lid}

            risk = q_mapping.get(
                svc.primary_node_id,
                self.problem.nodes[svc.primary_node_id].failure_prob,
            )
            w = max(svc.criticality, svc.weight)
            crit = 1.5 if svc.is_critical else 1.0

            if not after:
                gain = 5.0
            elif len(after) == 1:
                gain = 2.0
            else:
                gain = 1.0 / max(len(before), 1)

            target_risk = q_mapping.get(nid, self.problem.nodes[nid].failure_prob)
            bq = max(0.0, 1.0 - target_risk)
            if (self.problem.nodes[svc.primary_node_id].correlated_risk_group
                    == self.problem.nodes[nid].correlated_risk_group):
                bq *= 0.4

            val += w * risk * gain * crit * (0.7 + 0.3 * bq)

        return lam * val

    # ------------------------------------------------------------------
    # Unified DRO-GCC push (merges CSG + DRO marginal enhancement)
    # ------------------------------------------------------------------

    def _nominal_objective(self, state: _PlannerState, lam: float) -> float:
        """Evaluate current state under nominal probabilities (no DRO)."""
        plan = _state_to_plan(state)
        plan.method = "dr_slg_cache"
        metrics = self.evaluator.evaluate_plan(plan)
        return metrics.get("robustness_cost_score", 0.0)

    def _dro_gcc_push(
        self, state: _PlannerState, ambiguity: AmbiguitySet,
        lam: float, max_iter: int,
        outer_iteration: int = 0,
        follower_hints: Optional[Dict[int, Dict]] = None,
    ) -> None:
        """DRO-Guided Critical Coverage: worst-case q drives both
        critical-service completion and marginal pushes in a single step.

        Sub-step A: under worst-case q, rank uncovered critical services
                    and push complete layer sets for the highest-priority ones.
        Sub-step B: use remaining budget for marginal-value pushes under
                    the same worst-case q (identical to former Phase 2).

        The inner-loop acceptance gate uses a lightly DRO-blended objective
        (20% worst-case) to prevent the gate from rejecting structurally
        diversified pushes that would be accepted under nominal-only evaluation.
        The moderate weight avoids excessive conservatism while preserving the
        diversification benefit, especially under tight resource budgets.
        """
        best_obj = self._ensemble_objective(state, ambiguity, lam)
        best_state = _snapshot(state)
        stagnant = 0

        completed_sids: Set[str] = set()
        critical = self._critical_services() if not self.skip_csg else []

        for iteration in range(max_iter):
            worst_q, _ = self._search_worst_case(state, ambiguity)

            if critical and iteration < 3:
                gcc_pushed = self._gcc_complete_services(
                    state, worst_q, lam, critical, completed_sids,
                    follower_hints=follower_hints,
                )
            else:
                gcc_pushed = 0

            marginals = self._compute_robust_marginals(
                state, worst_q, lam, follower_hints=follower_hints,
            )
            if not marginals and gcc_pushed == 0:
                break

            batch_size = 1 if self.fine_grained_convergence else max(3, len(self.problem.nodes))
            pushed = gcc_pushed
            for nid, lid, score in marginals:
                if pushed >= batch_size:
                    break
                if score <= 0:
                    continue
                layer_sz = self.problem.layer_sizes.get(lid, 0)
                if layer_sz > state.remaining_budget:
                    continue
                c = _build_push_candidate(self.problem, nid, {lid}, state, set(), lam)
                if c is None:
                    continue
                _apply(self.problem, state, c)
                pushed += 1

            if pushed == 0:
                break

            obj = self._ensemble_objective(state, ambiguity, lam)

            if obj > best_obj:
                best_obj = obj
                best_state = _snapshot(state)
                stagnant = 0
            else:
                stagnant += 1

            self._record_convergence(
                float(iteration), state, ambiguity, lam,
                best_objective=best_obj, outer_iteration=outer_iteration,
            )

            if stagnant >= 3:
                self._restore_state(state, best_state)
                break

        self._restore_state(state, best_state)

    def _gcc_complete_services(
        self, state: _PlannerState, worst_q: Dict[int, float],
        lam: float, critical: List[AnalyticService],
        completed_sids: Set[str],
        follower_hints: Optional[Dict[int, Dict]] = None,
    ) -> int:
        """Push complete layer sets for top-priority critical services.

        Both service priority ranking and backup node quality assessment use
        worst-case q.  DRO thus influences *which* services are covered first
        (structural diversification) **and** *where* layers are placed.
        When epsilon=0, worst_q equals nominal, so behaviour is unchanged.
        """
        reuse = self._get_layer_reuse()
        total_svc = max(len(self.problem.services), 1)
        pushed_count = 0
        ood_probes = self._ood_probe_mappings()

        candidates: List[Tuple[float, AnalyticService, int, Set[str]]] = []
        for svc in critical:
            if svc.service_id in completed_sids:
                continue
            primary = self.problem.nodes[svc.primary_node_id]
            wc_risk = worst_q.get(svc.primary_node_id, primary.failure_prob)
            if ood_probes:
                ood_risk = self._mean_of_tail(
                    [q_probe.get(svc.primary_node_id, primary.failure_prob) for q_probe in ood_probes],
                    take_lowest=False,
                )
            else:
                ood_risk = primary.failure_prob
            risk = self._ensemble_push_value(primary.failure_prob, wc_risk, ood_risk)
            w = max(svc.criticality, svc.weight)

            for nid in sorted(primary.neighbors):
                if nid == svc.primary_node_id:
                    continue
                node = self.problem.nodes.get(nid)
                if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                    continue

                if follower_hints and nid in follower_hints:
                    hint = follower_hints[nid]
                    if hint.get("max_accept_bytes", float("inf")) < 1:
                        continue

                current = _available(self.problem, nid, state)
                missing = svc.required_layers - current
                if not missing:
                    completed_sids.add(svc.service_id)
                    continue

                cost_bytes = max(self.problem.layer_bytes(missing), 1)
                sharing_bonus = 0.0
                if not self.disable_sharing_amp:
                    for lid in missing:
                        k = reuse.get(lid, 1)
                        sharing_bonus += 0.3 * (k / total_svc) ** 0.5

                corr_penalty = 0.0
                target_risk_wc = worst_q.get(nid, node.failure_prob)
                if ood_probes:
                    target_risk_ood = self._mean_of_tail(
                        [q_probe.get(nid, node.failure_prob) for q_probe in ood_probes],
                        take_lowest=False,
                    )
                else:
                    target_risk_ood = node.failure_prob
                target_risk = self._ensemble_push_value(
                    node.failure_prob, target_risk_wc, target_risk_ood,
                )
                if primary.correlated_risk_group == node.correlated_risk_group:
                    corr_penalty = 0.4
                reliability = max(0.0, 1.0 - target_risk) * (1.0 - corr_penalty)

                completion_bonus = 3.0 if len(missing) <= 2 else (1.5 if len(missing) <= 4 else 1.0)
                priority = w * risk * reliability * completion_bonus * (1.0 + sharing_bonus) / cost_bytes

                if priority > 0:
                    candidates.append((priority, svc, nid, missing))

        candidates.sort(key=lambda x: x[0], reverse=True)

        gcc_budget = int(self._initial_budget * 0.25)
        gcc_used = 0

        for priority, svc, nid, missing in candidates:
            if svc.service_id in completed_sids:
                continue
            total_bytes = self.problem.layer_bytes(missing)
            if total_bytes > state.remaining_budget or gcc_used + total_bytes > gcc_budget:
                partial = self._try_partial_completion(
                    state, svc, nid, missing, lam,
                    budget_left=min(state.remaining_budget, gcc_budget - gcc_used),
                )
                if partial:
                    for lid in partial:
                        c = _build_push_candidate(self.problem, nid, {lid}, state, svc.required_layers, lam)
                        if c is not None:
                            _apply(self.problem, state, c)
                            gcc_used += self.problem.layer_sizes.get(lid, 0)
                            pushed_count += 1
                completed_sids.add(svc.service_id)
                continue

            c = _build_push_candidate(self.problem, nid, missing, state, svc.required_layers, lam)
            if c is not None:
                _apply(self.problem, state, c)
                gcc_used += total_bytes
                pushed_count += 1
                completed_sids.add(svc.service_id)
            else:
                for lid in sorted(missing, key=lambda l: self.problem.layer_sizes.get(l, 0)):
                    c = _build_push_candidate(self.problem, nid, {lid}, state, svc.required_layers, lam)
                    if c is not None:
                        _apply(self.problem, state, c)
                        gcc_used += self.problem.layer_sizes.get(lid, 0)
                        pushed_count += 1
                completed_sids.add(svc.service_id)

        return pushed_count

    # ------------------------------------------------------------------
    # Phase 3: LP-Based Follower Response
    # ------------------------------------------------------------------

    def _phase3_follower_response(
        self, state: _PlannerState, ambiguity: AmbiguitySet, lam: float,
    ) -> Dict[int, Dict]:
        """Each edge node solves an LP acceptance/eviction subproblem.

        Returns counter-proposals: per-node hints indicating the follower's
        willingness to accept layers (max acceptable bytes, evictable layers).
        The leader uses these in the next round's DRO-GCC and redistribution.
        """
        pre_score = self._worst_case_objective(state, ambiguity, lam)
        counter_proposals: Dict[int, Dict] = {}

        for round_idx in range(5):
            changed = False
            for nid in sorted(self.problem.nodes):
                current = _available(self.problem, nid, state)

                candidate_layers: Set[str] = set()
                for svc in _services_recoverable_from_node(self.problem, nid):
                    missing = svc.required_layers - current
                    if missing:
                        candidate_layers.update(missing)

                if not candidate_layers:
                    continue

                protected = set()
                for sid, gnid in state.guard_assignments.items():
                    if gnid == nid:
                        protected |= self.problem.services[sid].required_layers

                if self.follower_solver != "lp":
                    raise NotImplementedError(
                        f"Unsupported follower solver: {self.follower_solver}"
                    )
                if self.follower_alpha == 0.0:
                    node_alpha = 0.0
                elif hasattr(self.problem.nodes[nid], 'alpha'):
                    node_alpha = self.problem.nodes[nid].alpha
                else:
                    node_alpha = self.follower_alpha

                used_bytes = self.problem.layer_bytes(
                    state.current_cached_layers.get(nid, set())
                )
                cap = max(self.problem.extra_cache_capacity(nid), 1)
                storage_pressure = used_bytes / cap
                if node_alpha > 0 and storage_pressure > 0.65:
                    node_alpha *= min(1.0, 0.65 / max(0.01, storage_pressure))

                result = solve_follower_lp(
                    self.problem, nid, candidate_layers, state, lam, protected,
                    alpha=node_alpha,
                )
                if isinstance(result, tuple) and len(result) == 3:
                    accepted, evicted, proposals = result
                else:
                    accepted, evicted = result
                    proposals = None

                if not self.disable_counter_proposal and proposals:
                    counter_proposals[nid] = proposals

                if not accepted:
                    if not self.disable_counter_proposal:
                        used = self.problem.layer_bytes(
                            state.current_cached_layers.get(nid, set()))
                        cap = max(self.problem.extra_cache_capacity(nid), 1)
                        counter_proposals.setdefault(nid, {}).update({
                            "max_accept_bytes": max(0, cap - used),
                            "rejected_all": True,
                        })
                    continue

                snap = _snapshot(state)

                for lid in evicted:
                    if lid in state.current_cached_layers.get(nid, set()):
                        state.current_cached_layers[nid].discard(lid)
                        freed = self.problem.layer_sizes.get(lid, 0)
                        state.remaining_budget += freed
                        state.evictions.setdefault(nid, set()).add(lid)

                for lid in sorted(accepted):
                    c = _build_push_candidate(
                        self.problem, nid, {lid}, state, protected, lam,
                    )
                    if c is not None:
                        _apply(self.problem, state, c)

                test_score = self._worst_case_objective(state, ambiguity, lam)
                if test_score >= pre_score - 1e-9:
                    pre_score = max(pre_score, test_score)
                    changed = True
                else:
                    self._restore_state(state, snap)

            if not changed:
                break

        return counter_proposals

    def _rank_completion_opportunities(
        self, state: _PlannerState,
    ) -> List[Tuple[AnalyticService, int, Set[str]]]:
        opps: List[Tuple[float, AnalyticService, int, Set[str]]] = []
        for nid in self.problem.nodes:
            node = self.problem.nodes[nid]
            current = _available(self.problem, nid, state)
            for svc in _services_recoverable_from_node(self.problem, nid):
                if not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                    continue
                missing = svc.required_layers - current
                if not missing or len(missing) > 3:
                    continue
                risk = self.problem.nodes[svc.primary_node_id].failure_prob
                w = max(svc.criticality, svc.weight)
                priority = w * risk * (4 - len(missing))
                opps.append((priority, svc, nid, missing))
        opps.sort(key=lambda x: x[0], reverse=True)
        return [(svc, nid, m) for _, svc, nid, m in opps]

    # ------------------------------------------------------------------
    # Shared utilities
    # ------------------------------------------------------------------

    def _critical_services(self) -> List[AnalyticService]:
        services = list(self.problem.services.values())
        if not services:
            return []
        if any(s.is_critical for s in services):
            filtered = [s for s in services if s.is_critical]
        else:
            count = max(1, (len(services) * 3 + 9) // 10)
            ranked = sorted(services, key=lambda s: (
                max(s.criticality, s.weight) * self.problem.nodes[s.primary_node_id].failure_prob
            ), reverse=True)
            filtered = ranked[:count]
        return sorted(filtered, key=lambda s: (
            max(s.criticality, s.weight) * self.problem.nodes[s.primary_node_id].failure_prob
        ), reverse=True)

    def _get_layer_reuse(self) -> Dict[str, int]:
        if self._layer_reuse_cache is None:
            reuse: Dict[str, int] = {}
            for svc in self.problem.services.values():
                for lid in svc.required_layers:
                    reuse[lid] = reuse.get(lid, 0) + 1
            self._layer_reuse_cache = reuse
        return self._layer_reuse_cache

    def _detect_implicit_guards(self, state: _PlannerState) -> None:
        for svc in self.problem.services.values():
            if not svc.is_critical:
                continue
            if svc.service_id in state.guard_assignments:
                continue
            primary = self.problem.nodes[svc.primary_node_id]
            best_guard: Optional[Tuple[float, int]] = None
            for nid in sorted(primary.neighbors):
                if nid == svc.primary_node_id:
                    continue
                node = self.problem.nodes.get(nid)
                if node is None:
                    continue
                available = _available(self.problem, nid, state)
                if svc.required_layers.issubset(available):
                    reliability = max(0.0, 1.0 - node.failure_prob)
                    corr = 0.6 if primary.correlated_risk_group == node.correlated_risk_group else 0.0
                    quality = reliability * (1.0 - corr)
                    if best_guard is None or quality > best_guard[0]:
                        best_guard = (quality, nid)
            if best_guard is not None:
                state.guard_assignments[svc.service_id] = best_guard[1]
                state.guard_usage[best_guard[1]] = state.guard_usage.get(best_guard[1], 0) + 1

    def _record_convergence(
        self, iteration: float, state: _PlannerState,
        ambiguity: AmbiguitySet, lam: float,
        best_objective: float | None = None,
        outer_iteration: int = 0,
    ) -> None:
        plan = _state_to_plan(state)
        plan.method = "dr_slg_cache"
        metrics = self.evaluator.evaluate_plan(plan)
        obj = self._worst_case_objective(state, ambiguity, lam)
        self.convergence_history.append({
            "outer_iteration": outer_iteration,
            "iteration": iteration,
            "objective": obj,
            "best_objective": best_objective if best_objective is not None else obj,
            "robustness_benefit": metrics.get("robustness_benefit", 0.0),
            "reconfiguration_cost": metrics.get("reconfiguration_cost", 0.0),
            "recoverable_ratio": metrics.get("recoverable_ratio", 0.0),
            "layer_ready_ratio": metrics.get("layer_ready_ratio", 0.0),
            "guard_coverage_ratio": metrics.get("guard_coverage_ratio", 0.0),
            "critical_ready_ratio": metrics.get("critical_ready_ratio", 0.0),
            "risk_weighted_ready_ratio": metrics.get("risk_weighted_ready_ratio", 0.0),
        })

    def _record_outer_convergence(
        self, outer_k: int, state: _PlannerState,
        ambiguity: AmbiguitySet, lam: float,
        leader_obj: float, follower_obj: float, gap: float,
        strategy_delta: int = 0, evictions_this_round: int = 0,
    ) -> None:
        plan = _state_to_plan(state)
        plan.method = "dr_slg_cache"
        metrics = self.evaluator.evaluate_plan(plan)
        self.outer_convergence_history.append({
            "outer_iteration": outer_k,
            "leader_obj": leader_obj,
            "follower_obj": follower_obj,
            "leader_follower_gap": gap,
            "strategy_delta": strategy_delta,
            "evictions_this_round": evictions_this_round,
            "robustness_benefit": metrics.get("robustness_benefit", 0.0),
            "reconfiguration_cost": metrics.get("reconfiguration_cost", 0.0),
            "recoverable_ratio": metrics.get("recoverable_ratio", 0.0),
            "layer_ready_ratio": metrics.get("layer_ready_ratio", 0.0),
            "guard_coverage_ratio": metrics.get("guard_coverage_ratio", 0.0),
            "critical_ready_ratio": metrics.get("critical_ready_ratio", 0.0),
            "risk_weighted_ready_ratio": metrics.get("risk_weighted_ready_ratio", 0.0),
        })

    @staticmethod
    def _restore_state(state: _PlannerState, snapshot: _PlannerState) -> None:
        state.current_cached_layers = snapshot.current_cached_layers
        state.evictable_initial_layers = snapshot.evictable_initial_layers
        state.remaining_budget = snapshot.remaining_budget
        state.edge_transfers = snapshot.edge_transfers
        state.cloud_pushes = snapshot.cloud_pushes
        state.evictions = snapshot.evictions
        state.accepted_layers = snapshot.accepted_layers
        state.guard_assignments = snapshot.guard_assignments
        state.selected_bundles = snapshot.selected_bundles
        state.guard_usage = snapshot.guard_usage
        state.leader_budget_used = snapshot.leader_budget_used


class CloudLeader:
    def __init__(self, problem: RobustLayerProblem, seed: int = 42,
                 skip_guard: bool = False, skip_bundle: bool = False,
                 skip_refine: bool = False):
        self.problem = problem
        self.rng = random.Random(seed)
        self.evaluator = AnalyticRobustnessEvaluator(problem)
        self.convergence_history: List[Dict[str, float]] = []
        self.skip_guard = skip_guard
        self.skip_bundle = skip_bundle
        self.skip_refine = skip_refine
        self.fine_grained_convergence = False

    def optimize(self, lam: float = 0.6, max_iter: int = 25) -> LayerPlan:
        state = _init_state(self.problem)
        if not self.skip_guard:
            self._phase1_guards(state, lam)
        if not self.skip_bundle:
            self._phase2_service_bundles(state, lam)
        self._phase3_iterative_push(state, lam, max_iter)
        if not self.skip_refine:
            self._phase4_follower_refinement(state, lam)
        return _state_to_plan(state)

    def _phase1_guards(self, state: _PlannerState, lam: float) -> None:
        budget = int(self.problem.guard_budget_count or 0)
        if budget <= 0:
            return
        critical = self._critical_services()
        candidates: List[Tuple[str, int, float]] = []
        for svc in critical:
            best = self._best_guard_node(svc, state)
            if best:
                candidates.append((svc.service_id, best[0], best[1]))
        candidates.sort(key=lambda x: x[2], reverse=True)

        allocated = 0
        for sid, guard_nid, _ in candidates:
            if allocated >= budget:
                break
            svc = self.problem.services[sid]
            missing = svc.required_layers - _available(self.problem, guard_nid, state)
            if not missing:
                state.guard_assignments[sid] = guard_nid
                state.guard_usage[guard_nid] = state.guard_usage.get(guard_nid, 0) + 1
                allocated += 1
                continue
            c = _build_push_candidate(self.problem, guard_nid, missing, state,
                                      svc.required_layers, lam)
            if c is not None:
                _apply(self.problem, state, c)
                state.guard_assignments[sid] = guard_nid
                state.guard_usage[guard_nid] = state.guard_usage.get(guard_nid, 0) + 1
                state.selected_bundles[sid] = {
                    "target_node_id": guard_nid,
                    "layers": sorted(c["layers"]),
                    "score": 0.0, "is_guard": True,
                }
                allocated += 1
                continue
            pushable: Set[str] = set()
            for lid in sorted(missing,
                              key=lambda l: _layer_recovery_value(
                                  self.problem, guard_nid, l, state, lam),
                              reverse=True):
                test = _build_push_candidate(
                    self.problem, guard_nid, pushable | {lid}, state,
                    svc.required_layers, lam,
                )
                if test is not None:
                    pushable.add(lid)
            if pushable:
                c = _build_push_candidate(self.problem, guard_nid, pushable, state,
                                          svc.required_layers, lam)
                if c is not None:
                    _apply(self.problem, state, c)
            state.guard_assignments[sid] = guard_nid
            state.guard_usage[guard_nid] = state.guard_usage.get(guard_nid, 0) + 1
            allocated += 1

    def _phase2_service_bundles(self, state: _PlannerState, lam: float) -> None:
        phase2_budget = int(state.remaining_budget * 0.5)
        budget_used = 0

        services = sorted(
            self.problem.services.values(),
            key=lambda s: max(s.criticality, s.weight) * self.problem.nodes[s.primary_node_id].failure_prob,
            reverse=True,
        )
        for svc in services:
            if budget_used >= phase2_budget:
                break
            if svc.service_id in state.guard_assignments:
                continue
            primary = self.problem.nodes[svc.primary_node_id]
            best_candidate = None
            best_score = 0.0
            for nid in sorted(primary.neighbors):
                if nid == svc.primary_node_id:
                    continue
                node = self.problem.nodes.get(nid)
                if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                    continue
                avail = _available(self.problem, nid, state)
                missing = svc.required_layers - avail
                if not missing:
                    continue
                c = _build_push_candidate(self.problem, nid, missing, state,
                                          svc.required_layers, lam)
                if c is None:
                    continue
                cost = c["edge_transfer_cost"] + c["cloud_pull_cost"] + c["eviction_cost"]
                svc_bytes = max(self.problem.layer_bytes(svc.required_layers), 1)
                support = self.problem.layer_bytes(svc.required_layers & avail) / svc_bytes
                score = (
                    0.40 * (1.0 / max(len(missing), 1))
                    + 0.25 * max(svc.criticality, svc.weight)
                    + 0.20 * support
                    - 0.15 * cost / svc_bytes
                )
                if score > best_score:
                    best_score = score
                    best_candidate = c
            if best_candidate is not None and best_score > 0:
                push_bytes = self.problem.layer_bytes(best_candidate["layers"])
                _apply(self.problem, state, best_candidate)
                budget_used += push_bytes

    def _phase3_iterative_push(self, state: _PlannerState, lam: float,
                               max_iter: int) -> None:
        self.convergence_history.clear()

        init_plan = _state_to_plan(state)
        init_metrics = self.evaluator.evaluate_plan(init_plan)
        self.convergence_history.append({
            "iteration": -1.0,
            "objective": init_metrics.get("robustness_cost_score", 0.0),
            "robustness_benefit": init_metrics.get("robustness_benefit", 0.0),
            "reconfiguration_cost": init_metrics.get("reconfiguration_cost", 0.0),
            "recoverable_ratio": init_metrics.get("recoverable_ratio", 0.0),
            "layer_ready_ratio": init_metrics.get("layer_ready_ratio", 0.0),
            "guard_coverage_ratio": init_metrics.get("guard_coverage_ratio", 0.0),
            "critical_ready_ratio": init_metrics.get("critical_ready_ratio", 0.0),
            "risk_weighted_ready_ratio": init_metrics.get("risk_weighted_ready_ratio", 0.0),
        })

        best_obj = init_metrics.get("robustness_cost_score", float("-inf"))
        best_state = _snapshot(state)
        stagnant = 0

        for iteration in range(max_iter):
            marginals = self._compute_marginals(state, lam)
            if not marginals:
                break

            pre_snap = _snapshot(state)
            batch_size = 1 if self.fine_grained_convergence else max(3, len(self.problem.nodes))
            pushed = 0
            for nid, lid, net_score in marginals:
                if pushed >= batch_size:
                    break
                if net_score <= 0:
                    continue
                layer_sz = self.problem.layer_sizes.get(lid, 0)
                if layer_sz > state.remaining_budget:
                    continue
                c = _build_push_candidate(
                    self.problem, nid, {lid}, state, set(), lam,
                )
                if c is None:
                    continue
                _apply(self.problem, state, c)
                pushed += 1

            if pushed == 0:
                break

            plan = _state_to_plan(state)
            metrics = self.evaluator.evaluate_plan(plan)
            obj = metrics.get("robustness_cost_score", 0.0)

            self.convergence_history.append({
                "iteration": float(iteration),
                "objective": obj,
                "robustness_benefit": metrics.get("robustness_benefit", 0.0),
                "reconfiguration_cost": metrics.get("reconfiguration_cost", 0.0),
                "recoverable_ratio": metrics.get("recoverable_ratio", 0.0),
                "layer_ready_ratio": metrics.get("layer_ready_ratio", 0.0),
                "guard_coverage_ratio": metrics.get("guard_coverage_ratio", 0.0),
                "critical_ready_ratio": metrics.get("critical_ready_ratio", 0.0),
                "risk_weighted_ready_ratio": metrics.get("risk_weighted_ready_ratio", 0.0),
            })

            if obj > best_obj:
                best_obj = obj
                best_state = _snapshot(state)
                stagnant = 0
            else:
                stagnant += 1
                if stagnant >= 5:
                    break

        state.current_cached_layers = best_state.current_cached_layers
        state.evictable_initial_layers = best_state.evictable_initial_layers
        state.remaining_budget = best_state.remaining_budget
        state.edge_transfers = best_state.edge_transfers
        state.cloud_pushes = best_state.cloud_pushes
        state.evictions = best_state.evictions
        state.accepted_layers = best_state.accepted_layers
        state.guard_assignments = best_state.guard_assignments
        state.selected_bundles = best_state.selected_bundles
        state.guard_usage = best_state.guard_usage
        state.leader_budget_used = best_state.leader_budget_used

    def _phase4_follower_refinement(self, state: _PlannerState, lam: float) -> None:
        evaluator = self.evaluator
        pre_plan = _state_to_plan(state)
        pre_score = evaluator.evaluate_plan(pre_plan).get("robustness_cost_score", 0.0)

        for round_idx in range(5):
            changed = False
            for nid in sorted(self.problem.nodes):
                current = _available(self.problem, nid, state)

                near_complete: Set[str] = set()
                for svc in _services_recoverable_from_node(self.problem, nid):
                    missing = svc.required_layers - current
                    if 0 < len(missing) <= 4:
                        near_complete.update(missing)

                if near_complete:
                    follower = EdgeFollower(self.problem, nid, seed=self.rng.randint(0, 2**31))
                    response = follower.best_response(near_complete, state, lam)
                    if response is not None and response["layers"]:
                        snap = _snapshot(state)
                        _apply(self.problem, state, response)
                        test_plan = _state_to_plan(state)
                        test_score = evaluator.evaluate_plan(test_plan).get("robustness_cost_score", 0.0)
                        if test_score >= pre_score - 0.01:
                            pre_score = test_score
                            changed = True
                        else:
                            state.current_cached_layers = snap.current_cached_layers
                            state.remaining_budget = snap.remaining_budget
                            state.edge_transfers = snap.edge_transfers
                            state.cloud_pushes = snap.cloud_pushes
                            state.evictions = snap.evictions
                            state.accepted_layers = snap.accepted_layers
                        continue

                node_cached = state.current_cached_layers.get(nid, set())
                non_initial = node_cached - self.problem.initial_available_layers(nid)
                if not non_initial:
                    continue
                scored = []
                for lid in non_initial:
                    v = _layer_recovery_value(self.problem, nid, lid, state, lam)
                    scored.append((lid, v))
                scored.sort(key=lambda x: x[1])
                worst_lid, worst_val = scored[0]
                best_unplaced = None
                best_val = worst_val
                for svc in _services_recoverable_from_node(self.problem, nid):
                    for lid in svc.required_layers - current:
                        v = _layer_recovery_value(self.problem, nid, lid, state, lam)
                        if v > best_val:
                            best_val = v
                            best_unplaced = lid
                if best_unplaced is not None and best_val > worst_val * 1.2:
                    snap = _snapshot(state)
                    state.current_cached_layers[nid].discard(worst_lid)
                    evict_sz = self.problem.layer_sizes.get(worst_lid, 0)
                    state.remaining_budget += evict_sz
                    state.evictions.setdefault(nid, set()).add(worst_lid)
                    c = _build_push_candidate(
                        self.problem, nid, {best_unplaced}, state, set(), lam,
                    )
                    if c is not None:
                        _apply(self.problem, state, c)
                        test_plan = _state_to_plan(state)
                        test_score = evaluator.evaluate_plan(test_plan).get("robustness_cost_score", 0.0)
                        if test_score >= pre_score:
                            pre_score = test_score
                            changed = True
                        else:
                            state.current_cached_layers = snap.current_cached_layers
                            state.remaining_budget = snap.remaining_budget
                            state.edge_transfers = snap.edge_transfers
                            state.cloud_pushes = snap.cloud_pushes
                            state.evictions = snap.evictions
                            state.accepted_layers = snap.accepted_layers
                    else:
                        state.current_cached_layers = snap.current_cached_layers
                        state.remaining_budget = snap.remaining_budget
                        state.evictions = snap.evictions
            if not changed:
                break

    def _compute_marginals(self, state: _PlannerState,
                           lam: float) -> List[Tuple[int, str, float]]:
        max_layer_cost = max(
            (self.problem.cloud_push_cost(lid) for lid in self.problem.layer_sizes),
            default=1.0,
        )
        cost_scale = max(max_layer_cost, 1.0)

        marginals: List[Tuple[int, str, float]] = []
        for nid in self.problem.nodes:
            current = _available(self.problem, nid, state)
            for svc in _services_recoverable_from_node(self.problem, nid):
                for lid in svc.required_layers:
                    if lid in current:
                        continue
                    v = _layer_recovery_value(self.problem, nid, lid, state, lam)
                    if v <= 0:
                        continue
                    cost_norm = self.problem.cloud_push_cost(lid) / cost_scale
                    net = v - (1.0 - lam) * cost_norm
                    if net <= 0:
                        continue
                    marginals.append((nid, lid, net))
        seen: Set[Tuple[int, str]] = set()
        deduped: List[Tuple[int, str, float]] = []
        for nid, lid, score in sorted(marginals, key=lambda x: x[2], reverse=True):
            if (nid, lid) not in seen:
                seen.add((nid, lid))
                deduped.append((nid, lid, score))
        return deduped

    def _best_guard_node(
        self, svc: AnalyticService, state: _PlannerState,
    ) -> Optional[Tuple[int, float]]:
        primary = self.problem.nodes[svc.primary_node_id]
        best: Optional[Tuple[int, float]] = None
        for nid in sorted(primary.neighbors):
            if nid == svc.primary_node_id:
                continue
            node = self.problem.nodes.get(nid)
            if node is None or not AnalyticRobustnessEvaluator._node_can_host(node, svc):
                continue
            if state.guard_usage.get(nid, 0) >= max(node.guard_slots, 0):
                continue
            reliability = max(0.0, 1.0 - node.failure_prob)
            corr = 0.6 if primary.correlated_risk_group == node.correlated_risk_group else 0.0
            avail = _available(self.problem, nid, state)
            cached_ratio = len(svc.required_layers & avail) / max(len(svc.required_layers), 1)
            score = reliability * (1.0 - corr) + 0.3 * cached_ratio
            if best is None or score > best[1]:
                best = (nid, score)
        return best

    def _critical_services(self) -> List[AnalyticService]:
        services = list(self.problem.services.values())
        if not services:
            return []
        if any(s.is_critical for s in services):
            filtered = [s for s in services if s.is_critical]
        else:
            count = max(1, (len(services) * 3 + 9) // 10)
            ranked = sorted(services, key=lambda s: (
                max(s.criticality, s.weight) * self.problem.nodes[s.primary_node_id].failure_prob
            ), reverse=True)
            filtered = ranked[:count]
        return sorted(filtered, key=lambda s: (
            max(s.criticality, s.weight) * self.problem.nodes[s.primary_node_id].failure_prob
        ), reverse=True)


class StackelbergCacheSolver:
    def __init__(self, problem: RobustLayerProblem, seed: int = 42,
                 lambda_tradeoff: float = 0.6, max_iterations: int = 25,
                 skip_guard: bool = False, skip_bundle: bool = False,
                 skip_refine: bool = False,
                 fine_grained_convergence: bool = False,
                 epsilon: float = 0.3, num_scenarios: int = 5,
                 gamma_fraction: float = 0.4,
                 follower_solver: str = "lp",
                 worst_case_max_eval: int = 80,
                 use_dr: bool = True, skip_follower: bool = False,
                 skip_csg: bool = False,
                 disable_sharing_amp: bool = False,
                 max_outer_iterations: int = 10,
                 eq_tolerance: float = 0.005,
                 follower_alpha: float = 0.6,
                 adaptive_beta: float = 0.6,
                 ood_weight: float = 0.25,
                 ood_shift_epsilon: float = 0.6,
                 disable_adaptive_epsilon: bool = False,
                 disable_counter_proposal: bool = False):
        self.problem = problem
        self.seed = seed
        self.lambda_tradeoff = lambda_tradeoff
        self.max_iterations = max_iterations
        self.skip_guard = skip_guard
        self.skip_bundle = skip_bundle
        self.skip_refine = skip_refine
        self.fine_grained_convergence = fine_grained_convergence
        self.epsilon = epsilon
        self.num_scenarios = num_scenarios
        self.gamma_fraction = gamma_fraction
        self.follower_solver = follower_solver
        self.worst_case_max_eval = worst_case_max_eval
        self.use_dr = use_dr
        self.skip_follower = skip_follower
        self.skip_csg = skip_csg
        self.disable_sharing_amp = disable_sharing_amp
        self.max_outer_iterations = max_outer_iterations
        self.eq_tolerance = eq_tolerance
        self.follower_alpha = follower_alpha
        self.adaptive_beta = adaptive_beta
        self.ood_weight = ood_weight
        self.ood_shift_epsilon = ood_shift_epsilon
        self.disable_adaptive_epsilon = disable_adaptive_epsilon
        self.disable_counter_proposal = disable_counter_proposal
        self.convergence_history: List[Dict[str, float]] = []
        self.outer_convergence_history: List[Dict[str, float]] = []

    def solve(self) -> LayerPlan:
        if self.use_dr:
            leader = DRCloudLeader(
                self.problem, seed=self.seed,
                epsilon=self.epsilon,
                num_scenarios=self.num_scenarios,
                gamma_fraction=self.gamma_fraction,
                worst_case_max_eval=self.worst_case_max_eval,
                follower_solver=self.follower_solver,
                skip_follower=self.skip_follower,
                skip_csg=self.skip_csg,
                disable_sharing_amp=self.disable_sharing_amp,
                max_outer_iterations=self.max_outer_iterations,
                eq_tolerance=self.eq_tolerance,
                follower_alpha=self.follower_alpha,
                adaptive_beta=self.adaptive_beta,
                ood_weight=self.ood_weight,
                ood_shift_epsilon=self.ood_shift_epsilon,
                disable_adaptive_epsilon=self.disable_adaptive_epsilon,
                disable_counter_proposal=self.disable_counter_proposal,
            )
            leader.fine_grained_convergence = self.fine_grained_convergence
            plan = leader.optimize(lam=self.lambda_tradeoff, max_iter=self.max_iterations)
            plan.method = "dr_slg_cache"
            self.convergence_history = leader.convergence_history
            self.outer_convergence_history = leader.outer_convergence_history
            return plan

        leader = CloudLeader(
            self.problem, seed=self.seed,
            skip_guard=self.skip_guard,
            skip_bundle=self.skip_bundle,
            skip_refine=self.skip_refine,
        )
        leader.fine_grained_convergence = self.fine_grained_convergence
        plan = leader.optimize(lam=self.lambda_tradeoff, max_iter=self.max_iterations)
        plan.method = "slg_cache"
        self.convergence_history = leader.convergence_history
        return plan
