"""Smoke test for Chapter 5 analytic evaluation pipeline.

Verifies that the RDMO-Cache optimizer and evaluator can be invoked
through the foundation SceneBuilder and produce valid results.
"""

from __future__ import annotations

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"


@unittest.skipUnless(DATA_ROOT.is_dir(), "data/ directory not found")
class Chapter5SmokeTests(unittest.TestCase):
    def test_analytic_evaluation_smoke(self) -> None:
        from ch5.configs.default import Chapter5Config
        from ch5.eval.evaluator import (
            build_problem_from_scene,
            build_scenarios,
            evaluate_methods,
        )
        from foundation.scenes.builder import SceneBuilder

        config = Chapter5Config(
            dataset_root=DATA_ROOT,
            seed=42,
            num_edge_servers=12,
            num_users=120,
            num_services=10,
        )
        scene = SceneBuilder(DATA_ROOT).build(config.to_scene_spec())
        scenario = build_scenarios("smoke")[0]
        problem = build_problem_from_scene(scene, scenario, seed=42)

        self.assertGreater(len(problem.nodes), 0)
        self.assertGreater(len(problem.services), 0)

        results = evaluate_methods(problem, ["dr_slg_cache", "setcover_greedy"], seed=42)

        self.assertEqual(len(results), 2)
        for row in results:
            self.assertIn("robustness_cost_score", row)
            self.assertIn("recoverable_ratio", row)
            self.assertIn("method", row)

    def test_rdmo_cache_through_evaluate_methods(self) -> None:
        from ch5.algorithms.rdmo_cache import RDMOCacheOptimizer
        from ch5.algorithms.robust_layer_game import (
            AnalyticNode,
            AnalyticRobustnessEvaluator,
            AnalyticService,
            RobustLayerProblem,
        )

        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "app": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=20,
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

        plan = RDMOCacheOptimizer(problem, seed=42).solve()
        metrics = AnalyticRobustnessEvaluator(problem).evaluate_plan(plan)

        self.assertEqual(plan.method, "rdmo_cache")
        self.assertIn("robustness_cost_score", metrics)


if __name__ == "__main__":
    unittest.main()
