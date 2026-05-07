"""Smoke tests for heavier paper-faithful baselines (TSIC-DQL, RPM Weibull+PSO)."""

from __future__ import annotations

import unittest

from ch5.algorithms.robust_layer_game import (
    AnalyticNode,
    AnalyticService,
    RobustLayerProblem,
    build_baseline_plan,
)


class FullPaperBaselinesTests(unittest.TestCase):
    def _tiny_problem(self) -> RobustLayerProblem:
        nodes = {
            0: AnalyticNode(
                node_id=0,
                neighbors={1},
                cache_capacity=50,
                failure_prob=0.15,
                recovery_budget=1,
                resident_layers={"L0"},
                initial_cached_layers=set(),
                free_cpu=4.0,
            ),
            1: AnalyticNode(
                node_id=1,
                neighbors={0},
                cache_capacity=50,
                failure_prob=0.2,
                recovery_budget=1,
                resident_layers={"L1"},
                initial_cached_layers=set(),
                free_cpu=4.0,
            ),
        }
        services = {
            "s1": AnalyticService(
                service_id="s1",
                required_layers={"L1"},
                primary_node_id=0,
                weight=1.0,
                popularity=1.0,
            ),
        }
        return RobustLayerProblem(
            layer_sizes={"L0": 100, "L1": 200},
            nodes=nodes,
            services=services,
            push_budget=2,
        )

    def test_tsic_dql_builds_plan(self) -> None:
        prob = self._tiny_problem()
        plan = build_baseline_plan(prob, "tsic_dql", seed=7)
        self.assertEqual(plan.method, "tsic_dql")

    def test_rpm_wpmc_builds_plan(self) -> None:
        prob = self._tiny_problem()
        plan = build_baseline_plan(prob, "rpm_wpmc", seed=7)
        self.assertEqual(plan.method, "rpm_wpmc")

    def test_rpm_nsga2_builds_plan(self) -> None:
        prob = self._tiny_problem()
        plan = build_baseline_plan(prob, "rpm_nsga2", seed=7)
        self.assertEqual(plan.method, "rpm_nsga2")

    def test_lp_relax_builds_plan(self) -> None:
        prob = self._tiny_problem()
        plan = build_baseline_plan(prob, "lp_relax", seed=7)
        self.assertEqual(plan.method, "lp_relax")

    def test_knapsack_greedy_builds_plan(self) -> None:
        prob = self._tiny_problem()
        plan = build_baseline_plan(prob, "knapsack_greedy", seed=7)
        self.assertEqual(plan.method, "knapsack_greedy")

    def test_setcover_greedy_builds_plan(self) -> None:
        prob = self._tiny_problem()
        plan = build_baseline_plan(prob, "setcover_greedy", seed=7)
        self.assertEqual(plan.method, "setcover_greedy")


if __name__ == "__main__":
    unittest.main()
