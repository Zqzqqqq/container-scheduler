"""RPM closer to Pallewatta et al.: Weibull MC + PSO / NSGA-II (RRP stage) on a static layer-push model.

Implements:
- **Weibull MC failure draw** (inverse CDF), calibrated per node from ``failure_prob`` at a fixed
  observation horizon (discrete analogue of Alg.1 first-failure draw; no virtual-age Kijima chain).
- **PSO** (``rpm_wpmc``): order feasible layer pushes before greedy application.
- **NSGA-II** (``rpm_nsga2``): true Deb-style fast non-dominated sorting + crowding distance +
  binary tournament + one-point crossover + bit-flip mutation on a **binary mask chromosome**
  over a fixed candidate list; objectives = (max mean recovery, max bottleneck recovery, min cost)
  under Weibull MC, mapped to minimization. **Simplified AHI** seeds half the population; **RDS-style**
  tie-break picks the final solution from the first front.

Full paper RRP (2-D placement chromosomes, custom crossover/mutation on replicas, Eq.16 exactly)
is not replicated; this is the closest multi-objective evolutionary loop compatible with Ch5
``RobustLayerProblem`` / ``LayerPlan``.
"""

from __future__ import annotations

import hashlib
import math
import random
from typing import Dict, List, Sequence, Set, Tuple

from ch5.algorithms.rpm_cache import (
    ALPHA_GREEDY,
    BETA_DI,
    CRIT_SCALE,
    W_MC,
    _affected_services,
    _can_recover_when_primary_failed,
    _hypothetical_layers,
)
from ch5.algorithms.robust_layer_game import (
    AnalyticService,
    LayerPlan,
    RobustLayerGame,
    RobustLayerProblem,
    _PlannerState,
    _candidate_layers_from_neighbors,
)

# Weibull shape (paper: empirical fits often >1); fixed for reproducibility
WEIBULL_SHAPE = 1.5
# Normalised mission time for "failed at observation" draw
T_HORIZON = 1.0
# MC replications per marginal estimate (lower than rpm_cache for PSO inner fitness speed)
MC_SAMPLES_W = 30
PSO_SWARM = 12
PSO_ITERS = 15
W_INERTIA = 0.72
C_COGNITIVE = 1.6
C_SOCIAL = 1.6
V_CLAMP = 0.2
MAX_CANDIDATES = 45
# NSGA-II (RRP-style stage)
NSGA2_POP = 30
NSGA2_GENERATIONS = 40
NSGA2_MC_OBJ = 24
NSGA2_CROSSOVER_PROB = 0.9
NSGA2_MUTATION_PROB = 0.05


def _weibull_scale_from_p(p: float, t_h: float, k: float) -> float:
    """Choose scale λ so P(T < t_h) ≈ p for Weibull(k, λ)."""
    p = max(1e-6, min(1.0 - 1e-6, p))
    return t_h / max((-math.log(1.0 - p)) ** (1.0 / max(k, 1e-6)), 1e-9)


def _weibull_sample(rng: random.Random, lam: float, k: float) -> float:
    u = max(1e-12, min(1.0 - 1e-12, rng.random()))
    return lam * (-math.log(1.0 - u)) ** (1.0 / max(k, 1e-6))


def _failed_nodes_weibull(problem: RobustLayerProblem, rng: random.Random) -> Set[int]:
    failed: Set[int] = set()
    for nid, node in problem.nodes.items():
        lam = _weibull_scale_from_p(float(node.failure_prob), T_HORIZON, WEIBULL_SHAPE)
        ttf = _weibull_sample(rng, lam, WEIBULL_SHAPE)
        if ttf < T_HORIZON:
            failed.add(int(nid))
    return failed


def _mc_marginal_gain_weibull(
    problem: RobustLayerProblem,
    state: _PlannerState,
    target_node_id: int,
    layer_id: str,
    rng: random.Random,
) -> float:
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
    for _ in range(MC_SAMPLES_W):
        failed = _failed_nodes_weibull(problem, rng)
        for s in affected:
            p = s.primary_node_id
            if p not in failed:
                continue
            b = _can_recover_when_primary_failed(s, before, failed, problem)
            a = _can_recover_when_primary_failed(s, after, failed, problem)
            total_delta += float(a) - float(b)
    return total_delta / float(MC_SAMPLES_W)


def _di_multiplier(problem: RobustLayerProblem, target_node_id: int, layer_id: str) -> float:
    for service in _affected_services(problem, target_node_id, layer_id):
        t = problem.nodes[target_node_id]
        p = problem.nodes[service.primary_node_id]
        if t.correlated_risk_group != p.correlated_risk_group:
            return 1.0 + BETA_DI
    return 1.0


def _crit_weight(problem: RobustLayerProblem, target_node_id: int, layer_id: str) -> float:
    affected: List[AnalyticService] = _affected_services(problem, target_node_id, layer_id)
    if not affected:
        return 1.0
    mx = max(max(s.criticality, s.weight) for s in affected)
    max_global = max((max(s.criticality, s.weight) for s in problem.services.values()), default=1.0)
    return 1.0 + CRIT_SCALE * min(1.0, mx / max(1.0, max_global))


def _collect_candidates(
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    state: _PlannerState,
) -> List[Tuple[int, str]]:
    out: List[Tuple[int, str]] = []
    for node_id in sorted(problem.nodes):
        for layer_id in sorted(_candidate_layers_from_neighbors(problem, node_id)):
            if layer_id in planner._available_layers(node_id, state):
                continue
            cand = planner._build_candidate(
                target_node_id=node_id,
                layers={layer_id},
                state=state,
                protected_layers=set(),
                allow_eviction=True,
                retention_scorer=planner._retention_score,
                supply_selector=planner._greedy_supply_action,
            )
            if cand is not None:
                out.append((node_id, layer_id))
            if len(out) >= MAX_CANDIDATES:
                return out
    return out


def _evaluate_order(
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    base_state: _PlannerState,
    order: List[Tuple[int, str]],
    budget: int,
    seed: int,
) -> float:
    """Simulate applying ordered pushes; return cumulative score (higher better)."""
    st = _clone_planner_state(base_state, budget)
    total = 0.0
    used = 0
    for idx, (node_id, layer_id) in enumerate(order):
        if st.remaining_budget <= 0:
            break
        if layer_id in planner._available_layers(node_id, st):
            continue
        rng = random.Random((seed + idx * 97 + node_id * 13 + hash(layer_id)) % (2**31))
        gain = _mc_marginal_gain_weibull(problem, st, node_id, layer_id, rng)
        gm = planner._greedy_step_score(node_id, layer_id, st)
        di = _di_multiplier(problem, node_id, layer_id)
        cw = _crit_weight(problem, node_id, layer_id)
        cand = planner._build_candidate(
            target_node_id=node_id,
            layers={layer_id},
            state=st,
            protected_layers=set(),
            allow_eviction=True,
            retention_scorer=planner._retention_score,
            supply_selector=planner._greedy_supply_action,
        )
        if cand is None:
            continue
        cost = cand["edge_transfer_cost"] + cand["cloud_pull_cost"] + cand["eviction_cost"]
        step_score = (W_MC * gain + ALPHA_GREEDY * gm) * di * cw / max(cost, 1.0)
        planner._apply_candidate(st, cand)
        total += step_score
        used += 1
    return total


def _clone_planner_state(base: _PlannerState, budget: int) -> _PlannerState:
    return _PlannerState(
        current_cached_layers={k: set(v) for k, v in base.current_cached_layers.items()},
        evictable_initial_layers={k: set(v) for k, v in base.evictable_initial_layers.items()},
        remaining_budget=int(budget),
        accepted_layers={k: set(v) for k, v in base.accepted_layers.items()},
        edge_transfers=list(base.edge_transfers),
        cloud_pushes={k: set(v) for k, v in base.cloud_pushes.items()},
        evictions={k: set(v) for k, v in base.evictions.items()},
        guard_assignments=dict(base.guard_assignments),
        selected_bundles={k: dict(v) for k, v in base.selected_bundles.items()},
        guard_usage=dict(base.guard_usage),
        leader_budget_used=int(base.leader_budget_used),
    )


def _decode_chromosome(
    bits: Sequence[int],
    candidates: List[Tuple[int, str]],
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    base_state: _PlannerState,
    budget: int,
) -> Tuple[_PlannerState, float]:
    """Apply candidate pushes in index order where bits[i]==1 until budget exhausted."""
    st = _clone_planner_state(base_state, budget)
    total_cost = 0.0
    for i, b in enumerate(bits):
        if not b:
            continue
        if st.remaining_budget <= 0:
            break
        node_id, layer_id = candidates[i]
        if layer_id in planner._available_layers(node_id, st):
            continue
        cand = planner._build_candidate(
            target_node_id=node_id,
            layers={layer_id},
            state=st,
            protected_layers=set(),
            allow_eviction=True,
            retention_scorer=planner._retention_score,
            supply_selector=planner._greedy_supply_action,
        )
        if cand is None:
            continue
        cost = float(cand["edge_transfer_cost"] + cand["cloud_pull_cost"] + cand["eviction_cost"])
        planner._apply_candidate(st, cand)
        total_cost += cost
    return st, total_cost


def _global_di_factor(problem: RobustLayerProblem, state: _PlannerState) -> float:
    """Loose DI analogue: reward spreading cache across correlated_risk groups (paper §3.3.3)."""
    hyp = _hypothetical_layers(problem, state)
    num = 0.0
    den = 0.0
    for svc in problem.services.values():
        primary = problem.nodes[svc.primary_node_id]
        for nid in primary.neighbors:
            if nid not in hyp:
                continue
            if not svc.required_layers <= hyp.get(nid, set()):
                continue
            den += 1.0
            if problem.nodes[nid].correlated_risk_group != primary.correlated_risk_group:
                num += 1.0
    if den <= 0:
        return 1.0
    return 1.0 + 0.25 * (num / den)


def _mc_mean_min_recovery(
    problem: RobustLayerProblem,
    state: _PlannerState,
    rng: random.Random,
    n_samples: int,
) -> Tuple[float, float]:
    """Monte Carlo estimates: mean and min (over services) of P(service OK | Weibull failures)."""
    hyp = _hypothetical_layers(problem, state)
    services = list(problem.services.values())
    if not services:
        return 0.0, 0.0
    acc = [0.0] * len(services)
    for _ in range(n_samples):
        failed = _failed_nodes_weibull(problem, rng)
        for si, s in enumerate(services):
            p = s.primary_node_id
            if p not in failed:
                acc[si] += 1.0
            elif _can_recover_when_primary_failed(s, hyp, failed, problem):
                acc[si] += 1.0
    rates = [acc[i] / float(n_samples) for i in range(len(services))]
    return float(sum(rates) / len(rates)), float(min(rates))


def _chromosome_fitness_paper_triple(
    bits: Sequence[int],
    candidates: List[Tuple[int, str]],
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    base_state: _PlannerState,
    budget: int,
    seed: int,
) -> Tuple[float, float, float]:
    """Eq.(16) spirit for Ch5: (f1, f2, cost) with f1,f2 **maximized**, cost **minimized** in RDS."""
    st, cost = _decode_chromosome(bits, candidates, problem, planner, base_state, budget)
    if sum(bits) == 0:
        return 0.0, 0.0, 1e12
    rng = random.Random(seed)
    mean_r, min_r = _mc_mean_min_recovery(problem, st, rng, NSGA2_MC_OBJ)
    di = _global_di_factor(problem, st)
    return mean_r * di, min_r * di, cost


def _chromosome_objectives(
    bits: Sequence[int],
    candidates: List[Tuple[int, str]],
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    base_state: _PlannerState,
    budget: int,
    seed: int,
) -> Tuple[float, float, float]:
    """Return (m0,m1,m2) for **minimization** (Deb NSGA-II): m0=-f1, m1=-f2, m2=cost."""
    f1, f2, cost = _chromosome_fitness_paper_triple(
        bits, candidates, problem, planner, base_state, budget, seed
    )
    if sum(bits) == 0:
        return 1e6, 1e6, 1e6
    return -f1, -f2, cost


def _rds_dominates_algorithm5(
    fit_i: Tuple[float, float, float],
    fit_j: Tuple[float, float, float],
) -> bool:
    """Paper Algorithm 5 (RDS): compare chromosomes i vs j on (f1, f2, cost).

    fit = (f1, f2, cost) with **maximize** f1,f2 and **minimize** cost.
    Returns True iff i **RDS-dominates** j (i strictly better by paper's first rule, or tie-break).
    """
    f1i, f2i, ci = fit_i
    f1j, f2j, cj = fit_j
    if f1i > f1j:
        return True
    if f1i < f1j:
        return False
    better_f2 = f2i > f2j
    better_c = ci < cj
    return (f2i >= f2j and ci <= cj) and (better_f2 or better_c)


def _rds_pick_best_from_front0(
    front0: List[int],
    paper_triples: List[Tuple[float, float, float]],
) -> int:
    """Pick one solution from first NSGA-II front (Alg.5: prioritize f1, then f2 & cost).

    Lexicographic order matches the nested if-structure in ``_rds_dominates_algorithm5``.
    """
    return min(
        front0,
        key=lambda idx: (-paper_triples[idx][0], -paper_triples[idx][1], paper_triples[idx][2]),
    )


def _dominates_minimize(a: Tuple[float, float, float], b: Tuple[float, float, float]) -> bool:
    return (
        a[0] <= b[0]
        and a[1] <= b[1]
        and a[2] <= b[2]
        and (a[0] < b[0] or a[1] < b[1] or a[2] < b[2])
    )


def _fast_non_dominated_sort(
    objectives: List[Tuple[float, float, float]],
) -> List[List[int]]:
    n = len(objectives)
    dom_count = [0] * n
    dominated: List[List[int]] = [[] for _ in range(n)]
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates_minimize(objectives[p], objectives[q]):
                dominated[p].append(q)
            elif _dominates_minimize(objectives[q], objectives[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)

    i = 0
    while i < len(fronts) and fronts[i]:
        next_front: List[int] = []
        for p in fronts[i]:
            for q in dominated[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    next_front.append(q)
        i += 1
        if next_front:
            fronts.append(next_front)
    return fronts


def _crowding_distance(
    front: List[int],
    objectives: List[Tuple[float, float, float]],
) -> Dict[int, float]:
    dist: Dict[int, float] = {i: 0.0 for i in front}
    if not front:
        return dist
    if len(front) <= 2:
        for i in front:
            dist[i] = float("inf")
        return dist
    m = 3
    for obj_idx in range(m):
        sorted_front = sorted(front, key=lambda idx: objectives[idx][obj_idx])
        dist[sorted_front[0]] = float("inf")
        dist[sorted_front[-1]] = float("inf")
        vmin = objectives[sorted_front[0]][obj_idx]
        vmax = objectives[sorted_front[-1]][obj_idx]
        span = vmax - vmin if abs(vmax - vmin) > 1e-18 else 1.0
        for j in range(1, len(sorted_front) - 1):
            prev_v = objectives[sorted_front[j - 1]][obj_idx]
            next_v = objectives[sorted_front[j + 1]][obj_idx]
            dist[sorted_front[j]] += (next_v - prev_v) / span
    return dist


def _crowding_compare(
    idx_a: int,
    idx_b: int,
    rank: List[int],
    crowd: Dict[int, float],
) -> int:
    """Return index of winner (NSGA-II tournament: lower rank, then higher crowding)."""
    if rank[idx_a] < rank[idx_b]:
        return idx_a
    if rank[idx_b] < rank[idx_a]:
        return idx_b
    ca = crowd.get(idx_a, 0.0)
    cb = crowd.get(idx_b, 0.0)
    return idx_a if ca > cb else idx_b


def _binary_tournament(
    rng: random.Random,
    pop_indices: List[int],
    rank: List[int],
    crowd: Dict[int, float],
) -> int:
    i1 = rng.choice(pop_indices)
    i2 = rng.choice(pop_indices)
    return _crowding_compare(i1, i2, rank, crowd)


def _one_point_crossover(
    rng: random.Random,
    p1: List[int],
    p2: List[int],
) -> Tuple[List[int], List[int]]:
    k = len(p1)
    if k <= 1:
        return p1[:], p2[:]
    pt = rng.randrange(1, k)
    c1 = p1[:pt] + p2[pt:]
    c2 = p2[:pt] + p1[pt:]
    return c1, c2


def _mutate_bits(rng: random.Random, bits: List[int], p_flip: float) -> None:
    for i in range(len(bits)):
        if rng.random() < p_flip:
            bits[i] = 1 - bits[i]


def _build_alt_device_table(
    problem: RobustLayerProblem,
    rng: random.Random,
) -> Dict[int, List[Tuple[int, float]]]:
    """Paper Eq.(15a–c) style **discrete** Alt_Score: device pairs not in same CCFG get bonus.

    Full TTF/AV integrals from the paper are not computed; we use failure_prob + decorrelation
    as a traceable proxy (see ``docs/ch5-paper-code-traceability.md``).
    """
    nodes = sorted(problem.nodes.keys())
    alt: Dict[int, List[Tuple[int, float]]] = {}
    for d in nodes:
        row: List[Tuple[int, float]] = []
        for d2 in nodes:
            if d2 == d:
                continue
            g1 = problem.nodes[d].correlated_risk_group
            g2 = problem.nodes[d2].correlated_risk_group
            if g1 == g2:
                score = 0.0
            else:
                pd = max(0.0, min(1.0, problem.nodes[d].failure_prob))
                p2 = max(0.0, min(1.0, problem.nodes[d2].failure_prob))
                score = (1.0 - pd) * (1.0 - p2) - (1.0 - pd) + 0.25 * (1.0 - p2)
            row.append((d2, score + rng.random() * 1e-6))
        row.sort(key=lambda x: -x[1])
        alt[d] = row
    return alt


def _ahi_chromosome_algorithm4(
    candidates: List[Tuple[int, str]],
    problem: RobustLayerProblem,
    budget: int,
    rng: random.Random,
    alt_table: Dict[int, List[Tuple[int, float]]],
) -> List[int]:
    """Algorithm 4 (AHI) analogue: shuffle mapping order, bias bits toward high Alt_Score & DI."""
    k = len(candidates)
    bits = [0] * k
    order = list(range(k))
    rng.shuffle(order)
    max_pick = min(max(budget, 1), k, max(2, k // 2 + 2))
    picks = 0
    for idx in order:
        if picks >= max_pick:
            break
        nid, lid = candidates[idx]
        alt_bonus = 0.0
        for svc in _affected_services(problem, nid, lid):
            prim = svc.primary_node_id
            al = alt_table.get(prim, [])
            if al:
                alt_bonus = max(alt_bonus, al[0][1])
        di_bonus = 0.0
        for svc in _affected_services(problem, nid, lid):
            if problem.nodes[nid].correlated_risk_group != problem.nodes[svc.primary_node_id].correlated_risk_group:
                di_bonus += 1.0
        if alt_bonus + di_bonus > 0.15 or rng.random() < 0.35:
            bits[idx] = 1
            picks += 1
    return bits


def _ahi_seed_chromosome(
    candidates: List[Tuple[int, str]],
    problem: RobustLayerProblem,
    budget: int,
    rng: random.Random,
) -> List[int]:
    """AHI population seed (Alg.4); uses ``_build_alt_device_table`` + ``_ahi_chromosome_algorithm4``."""
    alt = _build_alt_device_table(problem, rng)
    return _ahi_chromosome_algorithm4(candidates, problem, budget, rng, alt)


def _random_chromosome(k: int, rng: random.Random, bias_one: float = 0.35) -> List[int]:
    return [1 if rng.random() < bias_one else 0 for _ in range(k)]


def _assign_rank(fronts: List[List[int]], n: int) -> List[int]:
    rank = [0] * n
    for r, front in enumerate(fronts):
        for idx in front:
            rank[idx] = r
    return rank


def _stable_mc_seed(base_seed: int, bits: Sequence[int]) -> int:
    """Deterministic per-chromosome MC seed (process-stable)."""
    h = hashlib.md5(bytes(bytearray(bits))).hexdigest()
    return base_seed + int(h[:8], 16) % (2**20)


def _nsga2_evolve_mask(
    candidates: List[Tuple[int, str]],
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    base_state: _PlannerState,
    budget: int,
    seed: int,
) -> List[int]:
    rng = random.Random(seed ^ 0xBEE5)
    k = len(candidates)
    if k == 0:
        return []

    def eval_ind(bits: List[int]) -> Tuple[float, float, float]:
        mc_seed = _stable_mc_seed(seed, bits)
        return _chromosome_objectives(bits, candidates, problem, planner, base_state, budget, mc_seed)

    population: List[List[int]] = []
    for i in range(NSGA2_POP):
        if i < NSGA2_POP // 2:
            population.append(_ahi_seed_chromosome(candidates, problem, budget, rng))
        else:
            population.append(_random_chromosome(k, rng))

    for gen in range(NSGA2_GENERATIONS):
        objectives = [eval_ind(ind) for ind in population]
        n = len(population)
        fronts = _fast_non_dominated_sort(objectives)
        rank = _assign_rank(fronts, n)
        crowd_all: Dict[int, float] = {}
        for front in fronts:
            if not front:
                continue
            cd = _crowding_distance(front, objectives)
            for global_i in front:
                crowd_all[global_i] = cd.get(global_i, 0.0)

        children: List[List[int]] = []
        while len(children) < NSGA2_POP:
            ia = _binary_tournament(rng, list(range(n)), rank, crowd_all)
            ib = _binary_tournament(rng, list(range(n)), rank, crowd_all)
            pa = population[ia][:]
            pb = population[ib][:]
            if rng.random() < NSGA2_CROSSOVER_PROB:
                pa, pb = _one_point_crossover(rng, pa, pb)
            _mutate_bits(rng, pa, NSGA2_MUTATION_PROB)
            _mutate_bits(rng, pb, NSGA2_MUTATION_PROB)
            children.append(pa)
            if len(children) < NSGA2_POP:
                children.append(pb)

        combined = population + children
        objectives = [eval_ind(combined[i]) for i in range(len(combined))]
        fronts2 = _fast_non_dominated_sort(objectives)
        new_pop: List[List[int]] = []
        for front in fronts2:
            if not front:
                continue
            if len(new_pop) + len(front) <= NSGA2_POP:
                for idx in front:
                    new_pop.append(combined[idx][:])
            else:
                cd = _crowding_distance(front, objectives)
                sorted_front = sorted(front, key=lambda idx: cd.get(idx, 0.0), reverse=True)
                need = NSGA2_POP - len(new_pop)
                for idx in sorted_front[:need]:
                    new_pop.append(combined[idx][:])
                break
        population = new_pop

    final_obj = [eval_ind(ind) for ind in population]
    fronts_f = _fast_non_dominated_sort(final_obj)
    front0 = fronts_f[0] if fronts_f else []
    if not front0:
        return _random_chromosome(k, rng)
    paper_triples = [
        _chromosome_fitness_paper_triple(
            population[i], candidates, problem, planner, base_state, budget, _stable_mc_seed(seed, population[i])
        )
        for i in range(len(population))
    ]
    pick = _rds_pick_best_from_front0(front0, paper_triples)
    return population[pick][:]


def _pso_best_order(
    candidates: List[Tuple[int, str]],
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    state: _PlannerState,
    budget: int,
    seed: int,
) -> List[Tuple[int, str]]:
    d = len(candidates)
    rng = random.Random(seed ^ 0xC0FFEE)
    particles = [[rng.random() for _ in range(d)] for _ in range(PSO_SWARM)]
    velocities = [[rng.uniform(-0.1, 0.1) for _ in range(d)] for _ in range(PSO_SWARM)]
    pbest = [row[:] for row in particles]
    pbest_fit = [-1e18] * PSO_SWARM
    gbest_fit = -1e18
    gbest_pos = particles[0][:]

    def decode(pos: List[float]) -> List[Tuple[int, str]]:
        idx = sorted(range(d), key=lambda i: pos[i])
        return [candidates[i] for i in idx]

    for p in range(PSO_SWARM):
        order = decode(particles[p])
        fit = _evaluate_order(problem, planner, state, order, budget, seed + p)
        pbest_fit[p] = fit
        if fit > gbest_fit:
            gbest_fit = fit
            gbest_pos = particles[p][:]

    for _it in range(PSO_ITERS):
        for p in range(PSO_SWARM):
            for i in range(d):
                r1, r2 = rng.random(), rng.random()
                velocities[p][i] = (
                    W_INERTIA * velocities[p][i]
                    + C_COGNITIVE * r1 * (pbest[p][i] - particles[p][i])
                    + C_SOCIAL * r2 * (gbest_pos[i] - particles[p][i])
                )
                velocities[p][i] = max(-V_CLAMP, min(V_CLAMP, velocities[p][i]))
                particles[p][i] = max(0.0, min(1.0, particles[p][i] + velocities[p][i]))
            order = decode(particles[p])
            fit = _evaluate_order(problem, planner, state, order, budget, seed + p + _it * 17)
            if fit > pbest_fit[p]:
                pbest_fit[p] = fit
                pbest[p] = particles[p][:]
                if fit > gbest_fit:
                    gbest_fit = fit
                    gbest_pos = particles[p][:]
    return decode(gbest_pos)


def _apply_chromosome_inplace(
    bits: Sequence[int],
    candidates: List[Tuple[int, str]],
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    state: _PlannerState,
) -> int:
    """Apply selected pushes in candidate index order; return number of successful pushes."""
    applied = 0
    for i, b in enumerate(bits):
        if not b:
            continue
        if state.remaining_budget <= 0:
            break
        node_id, layer_id = candidates[i]
        if layer_id in planner._available_layers(node_id, state):
            continue
        cand = planner._build_candidate(
            target_node_id=node_id,
            layers={layer_id},
            state=state,
            protected_layers=set(),
            allow_eviction=True,
            retention_scorer=planner._retention_score,
            supply_selector=planner._greedy_supply_action,
        )
        if cand is None:
            continue
        planner._apply_candidate(state, cand)
        applied += 1
    return applied


def _rpm_nsga2_replan(problem: RobustLayerProblem, method: str, seed: int) -> LayerPlan:
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)
    outer = 0
    while state.remaining_budget > 0:
        cands = _collect_candidates(problem, planner, state)
        if not cands:
            break
        best_bits = _nsga2_evolve_mask(
            cands, problem, planner, state, state.remaining_budget, seed + outer * 10_007
        )
        if not best_bits or not any(best_bits):
            break
        n = _apply_chromosome_inplace(best_bits, cands, problem, planner, state)
        if n == 0:
            break
        outer += 1
    return LayerPlan(
        method=method,
        accepted_pushes={nid: set(layers) for nid, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={nid: set(layers) for nid, layers in state.cloud_pushes.items()},
        evictions={nid: set(layers) for nid, layers in state.evictions.items()},
    )


def _rpm_wpmc_replan(problem: RobustLayerProblem, method: str, seed: int) -> LayerPlan:
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)
    budget = int(problem.push_budget or 0)

    while state.remaining_budget > 0:
        cands = _collect_candidates(problem, planner, state)
        if not cands:
            break
        order = _pso_best_order(cands, problem, planner, state, state.remaining_budget, seed)
        progressed = False
        for node_id, layer_id in order:
            if state.remaining_budget <= 0:
                break
            if layer_id in planner._available_layers(node_id, state):
                continue
            cand = planner._build_candidate(
                target_node_id=node_id,
                layers={layer_id},
                state=state,
                protected_layers=set(),
                allow_eviction=True,
                retention_scorer=planner._retention_score,
                supply_selector=planner._greedy_supply_action,
            )
            if cand is None:
                continue
            planner._apply_candidate(state, cand)
            progressed = True
            break
        if not progressed:
            break

    return LayerPlan(
        method=method,
        accepted_pushes={nid: set(layers) for nid, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={nid: set(layers) for nid, layers in state.cloud_pushes.items()},
        evictions={nid: set(layers) for nid, layers in state.evictions.items()},
    )
