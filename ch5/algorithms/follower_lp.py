"""LP-based follower response for the Stackelberg layer-caching game.

The follower's subproblem at each edge node is:

    max  sum_l  v_l * z_l  -  sum_l  e_l * y_l  -  alpha * P(n)
    s.t. sum_l  s_l * z_l  <=  C_free + sum_l s_l * y_l   (capacity)
         z_l in {0, 1} for offered layers               (accept/reject)
         y_l in {0, 1} for evictable layers              (evict/keep)
         z_l = 0  for layers not offered
         y_l = 0  for non-evictable or protected layers

where alpha * P(n) is a local storage-pressure penalty that captures the
edge node's selfish interest in preserving free capacity for local tasks.
This creates a genuine incentive divergence from the Leader's global
robustness objective, producing non-trivial Stackelberg equilibrium dynamics.

We solve via LP relaxation (z_l, y_l in [0,1]) and greedy rounding.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linprog

from ch5.algorithms.robust_layer_game import (
    EdgeTransfer,
    RobustLayerProblem,
    _PlannerState,
    _services_recoverable_from_node,
)


def _layer_value_for_follower(
    problem: RobustLayerProblem,
    nid: int,
    lid: str,
    current_layers: Set[str],
    lam: float,
    storage_pressure: float = 0.0,
    alpha: float = 0.3,
) -> float:
    """Compute the follower's marginal value of accepting layer lid at node nid.

    Unlike the Leader's global robustness objective, the Follower uses a
    *local* objective that discounts layer value by storage pressure:
        V_follower = V_recovery - alpha * pressure * size_fraction
    This creates a genuine incentive gap: the Leader wants to maximize
    global coverage, while the Follower resists when local storage is scarce.
    """
    if lid in current_layers:
        return 0.0

    val = 0.0
    for svc in _services_recoverable_from_node(problem, nid):
        if lid not in svc.required_layers:
            continue
        before = svc.required_layers - current_layers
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
        if (problem.nodes[svc.primary_node_id].correlated_risk_group
                == problem.nodes[nid].correlated_risk_group):
            bq *= 0.4

        val += w * risk * gain * crit * (0.7 + 0.3 * bq)

    capacity = max(problem.extra_cache_capacity(nid), 1)
    layer_sz = problem.layer_sizes.get(lid, 0)
    size_frac = layer_sz / capacity
    pressure_penalty = alpha * storage_pressure * size_frac

    return lam * val - pressure_penalty


def _eviction_penalty(
    problem: RobustLayerProblem,
    nid: int,
    lid: str,
    current_layers: Set[str],
    lam: float,
    storage_pressure: float = 0.0,
    alpha: float = 0.3,
) -> float:
    """Compute the follower's cost of evicting layer lid from node nid.

    Under high storage pressure, the Follower is more willing to evict
    (penalty is reduced), creating a dynamic where the Leader's pushes
    can be partially undone by a storage-stressed Follower.
    """
    direct_cost = problem.eviction_cost(lid)
    retain_value = _layer_value_for_follower(
        problem, nid, lid, current_layers - {lid}, lam,
        storage_pressure=storage_pressure, alpha=alpha,
    )
    capacity = max(problem.extra_cache_capacity(nid), 1)
    layer_sz = problem.layer_sizes.get(lid, 0)
    pressure_relief = alpha * storage_pressure * (layer_sz / capacity)
    return max(0.0, direct_cost + retain_value - pressure_relief)


def solve_follower_lp(
    problem: RobustLayerProblem,
    nid: int,
    offered_layers: Set[str],
    state: _PlannerState,
    lam: float = 0.6,
    protected_layers: Optional[Set[str]] = None,
    alpha: float = 0.3,
) -> Tuple[Set[str], Set[str], Optional[Dict]]:
    """Solve the follower's acceptance/eviction subproblem via LP relaxation.

    The follower's objective includes a local storage-pressure penalty
    controlled by alpha, creating divergence from the leader's global view.

    Returns ``(accepted_layers, evicted_layers, counter_proposal)``.

    The *counter_proposal* dict contains signals that the leader can use in
    the next round:

    - ``max_accept_bytes``: maximum total layer bytes the follower is willing
      to accept given its current pressure.
    - ``evictable_layers``: layers the follower would consider evicting
      (sorted by ascending retention value) — i.e. the follower's offer of
      "what I can free up".
    """
    if protected_layers is None:
        protected_layers = set()

    current = problem.resident_layers(nid) | state.current_cached_layers.get(nid, set())

    offer_list = sorted(
        lid for lid in offered_layers
        if lid not in current and not problem.has_conflict(nid, lid, current)
    )
    evict_list = sorted(
        lid for lid in state.evictable_initial_layers.get(nid, set())
        if lid not in protected_layers and lid in state.current_cached_layers.get(nid, set())
    )

    n_offer = len(offer_list)
    n_evict = len(evict_list)
    n_vars = n_offer + n_evict

    used_bytes = problem.layer_bytes(state.current_cached_layers.get(nid, set()))
    capacity = problem.extra_cache_capacity(nid)
    free_space = capacity - used_bytes
    storage_pressure = used_bytes / max(capacity, 1)

    if n_offer == 0:
        proposal = _build_counter_proposal(
            problem, nid, evict_list, current, lam,
            storage_pressure, alpha, free_space,
        )
        return set(), set(), proposal

    c_obj = np.zeros(n_vars)
    for i, lid in enumerate(offer_list):
        v = _layer_value_for_follower(
            problem, nid, lid, current, lam,
            storage_pressure=storage_pressure, alpha=alpha,
        )
        c_obj[i] = -v

    for j, lid in enumerate(evict_list):
        ep = _eviction_penalty(
            problem, nid, lid, current, lam,
            storage_pressure=storage_pressure, alpha=alpha,
        )
        c_obj[n_offer + j] = ep

    offer_sizes = np.array([problem.layer_sizes.get(lid, 0) for lid in offer_list], dtype=float)
    evict_sizes = np.array([problem.layer_sizes.get(lid, 0) for lid in evict_list], dtype=float)

    A_ub = np.zeros((1, n_vars))
    A_ub[0, :n_offer] = offer_sizes
    A_ub[0, n_offer:] = -evict_sizes
    b_ub = np.array([free_space])

    budget_left = state.remaining_budget
    A_budget = np.zeros((1, n_vars))
    A_budget[0, :n_offer] = offer_sizes
    b_budget = np.array([budget_left])

    A_ub_full = np.vstack([A_ub, A_budget])
    b_ub_full = np.concatenate([b_ub, b_budget])

    bounds = [(0.0, 1.0)] * n_vars

    try:
        res = linprog(
            c_obj, A_ub=A_ub_full, b_ub=b_ub_full,
            bounds=bounds, method="highs",
        )
    except Exception:
        a, e = _greedy_fallback(problem, nid, offered_layers, state, lam, protected_layers, alpha)
        proposal = _build_counter_proposal(
            problem, nid, evict_list, current, lam,
            storage_pressure, alpha, free_space,
        )
        return a, e, proposal

    if not res.success:
        a, e = _greedy_fallback(problem, nid, offered_layers, state, lam, protected_layers, alpha)
        proposal = _build_counter_proposal(
            problem, nid, evict_list, current, lam,
            storage_pressure, alpha, free_space,
        )
        return a, e, proposal

    x_lp = res.x
    accepted, evicted = _round_lp_solution(
        x_lp, offer_list, evict_list, offer_sizes, evict_sizes,
        free_space, budget_left, c_obj, n_offer, n_evict,
    )

    rejected = set(offer_list) - accepted
    proposal = _build_counter_proposal(
        problem, nid, evict_list, current, lam,
        storage_pressure, alpha, free_space,
        rejected_layers=rejected,
    )

    return accepted, evicted, proposal


def _build_counter_proposal(
    problem: RobustLayerProblem,
    nid: int,
    evict_list: List[str],
    current: Set[str],
    lam: float,
    storage_pressure: float,
    alpha: float,
    free_space: int,
    rejected_layers: Optional[Set[str]] = None,
) -> Dict:
    """Generate counter-proposal signals for the leader."""
    evictable_scored = []
    for lid in evict_list:
        rv = _layer_value_for_follower(
            problem, nid, lid, current, lam,
            storage_pressure=storage_pressure, alpha=alpha,
        )
        evictable_scored.append((rv, lid))
    evictable_scored.sort()

    evictable_bytes = sum(
        problem.layer_sizes.get(lid, 0)
        for _, lid in evictable_scored
    )

    return {
        "max_accept_bytes": max(0, free_space + evictable_bytes),
        "evictable_layers": [lid for _, lid in evictable_scored[:5]],
        "rejected_layers": sorted(rejected_layers) if rejected_layers else [],
        "storage_pressure": storage_pressure,
    }


def _round_lp_solution(
    x_lp: np.ndarray,
    offer_list: List[str],
    evict_list: List[str],
    offer_sizes: np.ndarray,
    evict_sizes: np.ndarray,
    free_space: float,
    budget_left: float,
    c_obj: np.ndarray,
    n_offer: int,
    n_evict: int,
) -> Tuple[Set[str], Set[str]]:
    """Round the LP relaxation solution greedily by value density."""

    evicted: Set[str] = set()
    for j in range(n_evict):
        if x_lp[n_offer + j] > 0.5:
            evicted.add(evict_list[j])

    freed = sum(evict_sizes[j] for j in range(n_evict) if evict_list[j] in evicted)
    available = free_space + freed
    budget = budget_left

    accept_candidates = []
    for i in range(n_offer):
        if x_lp[i] < 1e-6:
            continue
        v = -c_obj[i]
        sz = max(offer_sizes[i], 1)
        accept_candidates.append((v / sz, i))
    accept_candidates.sort(reverse=True)

    accepted: Set[str] = set()
    for _, i in accept_candidates:
        sz = offer_sizes[i]
        if sz <= available and sz <= budget:
            accepted.add(offer_list[i])
            available -= sz
            budget -= sz

    if not accepted and accept_candidates:
        for j in range(n_evict):
            if evict_list[j] in evicted:
                continue
            ep = c_obj[n_offer + j]
            if ep < 0:
                continue
            evicted.add(evict_list[j])
            freed_extra = evict_sizes[j]
            available += freed_extra

        for _, i in accept_candidates:
            sz = offer_sizes[i]
            if offer_list[i] in accepted:
                continue
            if sz <= available and sz <= budget:
                accepted.add(offer_list[i])
                available -= sz
                budget -= sz

    return accepted, evicted


def _greedy_fallback(
    problem: RobustLayerProblem,
    nid: int,
    offered_layers: Set[str],
    state: _PlannerState,
    lam: float,
    protected_layers: Set[str],
    alpha: float = 0.3,
) -> Tuple[Set[str], Set[str]]:
    """Greedy fallback when LP solver fails."""
    current = problem.resident_layers(nid) | state.current_cached_layers.get(nid, set())

    used = problem.layer_bytes(state.current_cached_layers.get(nid, set()))
    capacity = problem.extra_cache_capacity(nid)
    storage_pressure = used / max(capacity, 1)

    scored = []
    for lid in offered_layers:
        if lid in current or problem.has_conflict(nid, lid, current):
            continue
        v = _layer_value_for_follower(
            problem, nid, lid, current, lam,
            storage_pressure=storage_pressure, alpha=alpha,
        )
        sz = max(problem.layer_sizes.get(lid, 1), 1)
        scored.append((v / sz, lid))
    scored.sort(reverse=True)

    available = capacity - used
    budget = state.remaining_budget

    accepted: Set[str] = set()
    evicted: Set[str] = set()

    for _, lid in scored:
        sz = problem.layer_sizes.get(lid, 0)
        while sz > available:
            evictable = [
                el for el in state.evictable_initial_layers.get(nid, set())
                if el not in protected_layers and el not in evicted
                and el in state.current_cached_layers.get(nid, set())
            ]
            if not evictable:
                break
            worst = min(evictable, key=lambda l: _layer_value_for_follower(
                problem, nid, l, current, lam,
                storage_pressure=storage_pressure, alpha=alpha,
            ))
            evicted.add(worst)
            available += problem.layer_sizes.get(worst, 0)

        if sz <= available and sz <= budget:
            accepted.add(lid)
            available -= sz
            budget -= sz

    return accepted, evicted
