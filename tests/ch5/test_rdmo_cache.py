from __future__ import annotations

import unittest

from ch5.algorithms.rdmo_cache import RDMOCacheOptimizer
from ch5.algorithms.robust_layer_game import (
    AnalyticNode,
    AnalyticService,
    RobustLayerProblem,
)


class Chapter5RDMOCacheTests(unittest.TestCase):
    def test_optimizer_builds_multiple_internal_robustness_scenarios(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "app": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2, 3},
                    cache_capacity=20,
                    failure_prob=0.5,
                    recovery_budget=6,
                    resident_layers={"base", "app"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=8,
                    failure_prob=0.1,
                    recovery_budget=6,
                    initial_cached_layers={"base"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1},
                    cache_capacity=8,
                    failure_prob=0.2,
                    recovery_budget=6,
                    initial_cached_layers={"base"},
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"base", "app"},
                    primary_node_id=1,
                    weight=1.0,
                    criticality=1.0,
                    is_critical=True,
                )
            },
            push_budget=6,
        )

        optimizer = RDMOCacheOptimizer(problem, seed=7)
        scenarios = optimizer.build_robustness_scenarios()

        self.assertGreaterEqual(len(scenarios), 3)
        self.assertEqual(scenarios[0].name, "nominal")

    def test_optimizer_repair_produces_capacity_feasible_plan(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "app": 6, "stale": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=24,
                    failure_prob=0.5,
                    recovery_budget=6,
                    resident_layers={"base", "app"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=10,
                    failure_prob=0.1,
                    recovery_budget=6,
                    initial_cached_layers={"base", "stale"},
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"base", "app"},
                    primary_node_id=1,
                    weight=1.0,
                    criticality=1.0,
                    is_critical=True,
                )
            },
            push_budget=6,
        )

        optimizer = RDMOCacheOptimizer(problem, seed=11)
        plan = optimizer.solve()

        final_layers = problem.initial_cached_layers(2) | problem.resident_layers(2)
        final_layers |= set(plan.accepted_pushes.get(2, set()))
        final_layers -= set(plan.evictions.get(2, set()))
        total_bytes = problem.layer_bytes(final_layers)

        self.assertLessEqual(total_bytes, problem.extra_cache_capacity(2))

    def test_optimizer_emits_rdmo_method_and_structured_metadata(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "app": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2, 3},
                    cache_capacity=24,
                    failure_prob=0.6,
                    recovery_budget=6,
                    resident_layers={"base", "app"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=10,
                    failure_prob=0.1,
                    recovery_budget=6,
                    initial_cached_layers={"base"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1},
                    cache_capacity=10,
                    failure_prob=0.2,
                    recovery_budget=6,
                    initial_cached_layers={"base"},
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"base", "app"},
                    primary_node_id=1,
                    weight=1.0,
                    criticality=1.0,
                    is_critical=True,
                )
            },
            push_budget=6,
        )

        optimizer = RDMOCacheOptimizer(problem, seed=13)
        plan = optimizer.solve()

        self.assertEqual(plan.method, "rdmo_cache")
        self.assertTrue(plan.selected_bundles)
        self.assertIn("svc-a", plan.selected_bundles)

    def test_optimizer_explores_multiple_plan_signatures_on_multi_service_problem(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "a": 6, "b": 6, "shared": 5},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={3, 4},
                    cache_capacity=24,
                    failure_prob=0.55,
                    recovery_budget=8,
                    resident_layers={"base", "a"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={3, 4},
                    cache_capacity=24,
                    failure_prob=0.50,
                    recovery_budget=8,
                    resident_layers={"base", "b"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1, 2},
                    cache_capacity=12,
                    failure_prob=0.10,
                    recovery_budget=8,
                    initial_cached_layers={"base", "shared"},
                ),
                4: AnalyticNode(
                    node_id=4,
                    neighbors={1, 2},
                    cache_capacity=12,
                    failure_prob=0.20,
                    recovery_budget=8,
                    initial_cached_layers={"base"},
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"base", "shared", "a"},
                    primary_node_id=1,
                    weight=1.0,
                    criticality=1.0,
                    is_critical=True,
                ),
                "svc-b": AnalyticService(
                    service_id="svc-b",
                    required_layers={"base", "shared", "b"},
                    primary_node_id=2,
                    weight=0.9,
                    criticality=0.9,
                    is_critical=True,
                ),
            },
            push_budget=12,
        )

        optimizer = RDMOCacheOptimizer(problem, seed=17, population_size=8, generations=2)
        signatures = optimizer.sample_plan_signatures(limit=8)

        self.assertGreaterEqual(len(signatures), 2)


if __name__ == "__main__":
    unittest.main()
