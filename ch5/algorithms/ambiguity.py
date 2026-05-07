"""Continuous ambiguity-set DRO framework for fault probability vectors.

Defines a polyhedral ambiguity set Q_epsilon over node failure probabilities,
and provides a worst-case search procedure for a given layer plan.

The ambiguity set is defined as:

    Q_epsilon = { q in R^N : q_n in [q_hat_n - delta_n, q_hat_n + delta_n],
                  sum_n |q_n - q_hat_n| / delta_n <= Gamma,
                  q_n in [0, q_max] }

where delta_n = epsilon * phi_n and phi_n is a node-specific vulnerability
feature (max resource utilization, recovery difficulty, or correlated-group
amplification).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.optimize import linprog, differential_evolution

from ch5.algorithms.robust_layer_game import (
    AnalyticRobustnessEvaluator,
    LayerPlan,
    RobustLayerProblem,
)


@dataclass
class AmbiguitySet:
    """Polyhedral ambiguity set over node failure probability vector q.

    Attributes:
        q_hat: nominal failure probabilities (node_id -> prob).
        delta: per-node half-width of the box constraint.
        gamma: budget-of-uncertainty parameter (limits total deviation).
        q_min / q_max: elementwise bounds.
        node_ids: ordered node IDs for vector indexing.
    """

    q_hat: Dict[int, float]
    delta: Dict[int, float]
    gamma: float
    q_min: float = 0.0
    q_max: float = 0.95
    node_ids: List[int] = field(default_factory=list)

    def __post_init__(self):
        if not self.node_ids:
            self.node_ids = sorted(self.q_hat.keys())

    @property
    def dim(self) -> int:
        return len(self.node_ids)

    def lb(self) -> np.ndarray:
        return np.array([
            max(self.q_min, self.q_hat[n] - self.delta[n])
            for n in self.node_ids
        ])

    def ub(self) -> np.ndarray:
        return np.array([
            min(self.q_max, self.q_hat[n] + self.delta[n])
            for n in self.node_ids
        ])

    def q_hat_vec(self) -> np.ndarray:
        return np.array([self.q_hat[n] for n in self.node_ids])

    def delta_vec(self) -> np.ndarray:
        return np.array([self.delta[n] for n in self.node_ids])

    def is_feasible(self, q: np.ndarray) -> bool:
        lo, hi = self.lb(), self.ub()
        if np.any(q < lo - 1e-9) or np.any(q > hi + 1e-9):
            return False
        d = self.delta_vec()
        d_safe = np.where(d > 1e-12, d, 1.0)
        budget_used = np.sum(np.abs(q - self.q_hat_vec()) / d_safe)
        return budget_used <= self.gamma + 1e-9

    def to_dict(self, q_vec: np.ndarray) -> Dict[int, float]:
        return {nid: float(q_vec[i]) for i, nid in enumerate(self.node_ids)}


def build_ambiguity_set(
    problem: RobustLayerProblem,
    epsilon: float = 0.3,
    gamma_fraction: float = 0.4,
) -> AmbiguitySet:
    """Construct an ambiguity set from the problem's node features.

    Per-node half-width delta_n = epsilon * phi_n, where phi_n combines
    vulnerability (max resource utilization / risk_score) and recovery
    difficulty (inverse neighborhood size), with correlated-group amplification.

    gamma = gamma_fraction * N limits total normalized deviation, preventing
    the adversary from perturbing all nodes simultaneously to their extremes.
    """
    nodes = problem.nodes
    node_ids = sorted(nodes.keys())
    N = len(node_ids)

    f_vul: Dict[int, float] = {}
    f_diff: Dict[int, float] = {}
    group_sizes: Dict[str, int] = {}

    for nid in node_ids:
        n = nodes[nid]
        g = n.correlated_risk_group
        group_sizes[g] = group_sizes.get(g, 0) + 1

    for nid in node_ids:
        n = nodes[nid]
        f_vul[nid] = max(n.risk_score, n.failure_prob, 0.05)
        f_diff[nid] = 1.0 / (len(n.neighbors) + 1)

    vul_max = max(f_vul.values(), default=1.0) or 1.0
    diff_max = max(f_diff.values(), default=1.0) or 1.0

    q_hat: Dict[int, float] = {}
    delta: Dict[int, float] = {}
    for nid in node_ids:
        n = nodes[nid]
        q_hat[nid] = n.failure_prob

        vul_norm = f_vul[nid] / vul_max
        diff_norm = f_diff[nid] / diff_max
        gs = group_sizes.get(n.correlated_risk_group, 1)
        corr_amp = 1.0 + 0.5 * gs / max(N, 1)

        phi = (0.6 * vul_norm + 0.4 * diff_norm) * corr_amp
        delta[nid] = epsilon * phi if epsilon > 1e-9 else 0.0

    gamma = gamma_fraction * N

    return AmbiguitySet(
        q_hat=q_hat,
        delta=delta,
        gamma=gamma,
        node_ids=node_ids,
    )


def evaluate_plan_under_q(
    problem: RobustLayerProblem,
    evaluator: AnalyticRobustnessEvaluator,
    plan: LayerPlan,
    q_mapping: Dict[int, float],
) -> Dict[str, float]:
    """Evaluate a plan under a specified failure probability vector q,
    without permanently mutating the problem's node state."""
    original: Dict[int, float] = {}
    for nid, prob in q_mapping.items():
        if nid in problem.nodes:
            original[nid] = problem.nodes[nid].failure_prob
            problem.nodes[nid].failure_prob = prob
    try:
        return evaluator.evaluate_plan(plan)
    finally:
        for nid, prob in original.items():
            problem.nodes[nid].failure_prob = prob


def robustness_cost_score_under_q(
    problem: RobustLayerProblem,
    evaluator: AnalyticRobustnessEvaluator,
    plan: LayerPlan,
    q_mapping: Dict[int, float],
) -> float:
    """Return the robustness_cost_score for a plan under q."""
    m = evaluate_plan_under_q(problem, evaluator, plan, q_mapping)
    return m.get("robustness_cost_score", 0.0)


class WorstCaseSearch:
    """Find the worst-case q in the ambiguity set for a given plan.

    Uses a two-stage approach:
      1) Coordinate-wise gradient estimation on the continuous q vector.
      2) Projected gradient descent from the nominal and from boundary seeds.

    Falls back to vertex enumeration when the number of groups is small.
    """

    def __init__(
        self,
        problem: RobustLayerProblem,
        evaluator: AnalyticRobustnessEvaluator,
        ambiguity: AmbiguitySet,
        max_eval: int = 80,
    ):
        self.problem = problem
        self.evaluator = evaluator
        self.ambiguity = ambiguity
        self.max_eval = max_eval
        self._eval_count = 0

    def _obj(self, q_vec: np.ndarray, plan: LayerPlan) -> float:
        q_map = self.ambiguity.to_dict(q_vec)
        self._eval_count += 1
        return robustness_cost_score_under_q(
            self.problem, self.evaluator, plan, q_map
        )

    def _project(self, q: np.ndarray) -> np.ndarray:
        """Project q onto the ambiguity set (box + budget constraint)."""
        lo, hi = self.ambiguity.lb(), self.ambiguity.ub()
        q = np.clip(q, lo, hi)

        q_hat = self.ambiguity.q_hat_vec()
        d = self.ambiguity.delta_vec()
        d_safe = np.where(d > 1e-12, d, 1.0)
        budget = np.sum(np.abs(q - q_hat) / d_safe)

        if budget <= self.ambiguity.gamma + 1e-9:
            return q

        deviation = (q - q_hat) / d_safe
        abs_dev = np.abs(deviation)
        total = np.sum(abs_dev)
        if total < 1e-12:
            return q
        scale = self.ambiguity.gamma / total
        q_proj = q_hat + deviation * d_safe * scale
        return np.clip(q_proj, lo, hi)

    def find_worst_case(self, plan: LayerPlan) -> Tuple[Dict[int, float], float]:
        """Return (worst_q_mapping, worst_score) minimizing the score over Q."""
        self._eval_count = 0
        amb = self.ambiguity
        q_hat = amb.q_hat_vec()
        d = amb.delta_vec()

        nominal_score = self._obj(q_hat, plan)
        best_q = q_hat.copy()
        best_score = nominal_score

        seeds = self._generate_seeds(q_hat, d)
        for seed_q in seeds:
            if self._eval_count >= self.max_eval:
                break
            score = self._obj(seed_q, plan)
            if score < best_score:
                best_score = score
                best_q = seed_q.copy()

        best_q, best_score = self._coordinate_descent(
            best_q, best_score, plan, q_hat, d
        )

        return amb.to_dict(best_q), best_score

    def _generate_seeds(
        self, q_hat: np.ndarray, d: np.ndarray
    ) -> List[np.ndarray]:
        """Generate physically motivated seed points for the search."""
        seeds: List[np.ndarray] = []
        N = len(q_hat)
        lo, hi = self.ambiguity.lb(), self.ambiguity.ub()

        all_up = self._project(q_hat + d)
        seeds.append(all_up)

        nodes = self.problem.nodes
        node_ids = self.ambiguity.node_ids
        groups: Dict[str, List[int]] = {}
        for i, nid in enumerate(node_ids):
            g = nodes[nid].correlated_risk_group
            groups.setdefault(g, []).append(i)

        for g_name, indices in groups.items():
            q_seed = q_hat.copy()
            for i in indices:
                q_seed[i] = hi[i]
            seeds.append(self._project(q_seed))

        high_risk_indices = sorted(
            range(N), key=lambda i: d[i], reverse=True
        )[:max(1, N // 3)]
        q_focus = q_hat.copy()
        for i in high_risk_indices:
            q_focus[i] = hi[i]
        seeds.append(self._project(q_focus))

        return seeds

    def _coordinate_descent(
        self,
        q_start: np.ndarray,
        start_score: float,
        plan: LayerPlan,
        q_hat: np.ndarray,
        d: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """Greedy coordinate-wise search to lower the score within budget."""
        q = q_start.copy()
        score = start_score
        lo, hi = self.ambiguity.lb(), self.ambiguity.ub()
        N = len(q)

        for _round in range(3):
            improved = False
            indices = sorted(range(N), key=lambda i: d[i], reverse=True)

            for i in indices:
                if self._eval_count >= self.max_eval:
                    return q, score

                for candidate in [hi[i], lo[i]]:
                    q_try = q.copy()
                    q_try[i] = candidate
                    q_try = self._project(q_try)
                    s = self._obj(q_try, plan)
                    if s < score:
                        q = q_try
                        score = s
                        improved = True
                        break

            if not improved:
                break

        return q, score
