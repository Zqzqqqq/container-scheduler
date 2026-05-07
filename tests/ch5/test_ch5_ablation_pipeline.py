from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from ch5.algorithms.robust_layer_game import (
    AnalyticNode,
    AnalyticService,
    LayerPlan,
    RobustLayerProblem,
)
from ch5.eval import run_full_experiments as exp


def _tiny_problem() -> RobustLayerProblem:
    return RobustLayerProblem(
        layer_sizes={"base": 4, "app": 6},
        nodes={
            1: AnalyticNode(
                node_id=1,
                neighbors={2},
                cache_capacity=20,
                failure_prob=0.6,
                recovery_budget=6,
                resident_layers={"base", "app"},
            ),
            2: AnalyticNode(
                node_id=2,
                neighbors={1},
                cache_capacity=12,
                failure_prob=0.1,
                recovery_budget=6,
                initial_cached_layers={"base"},
            ),
        },
        services={
            "svc": AnalyticService(
                service_id="svc",
                required_layers={"base", "app"},
                primary_node_id=1,
                weight=1.0,
                criticality=1.0,
                is_critical=True,
            )
        },
        push_budget=6,
    )


class AblationPipelineTests(unittest.TestCase):
    def test_ablation_variant_reports_common_worst_case_score(self) -> None:
        problem = _tiny_problem()
        plan = LayerPlan(method="dr_slg_cache")

        with (
            patch.object(exp, "StackelbergCacheSolver") as solver_cls,
            patch.object(exp, "build_ambiguity_set", return_value=SimpleNamespace()),
            patch.object(exp, "WorstCaseSearch") as search_cls,
            patch.object(exp, "AnalyticRobustnessEvaluator") as eval_cls,
        ):
            solver_cls.return_value.solve.return_value = plan
            eval_cls.return_value.compute_robustness_cost.return_value = {
                "method": "placeholder",
                "robustness_cost_score": 0.91,
                "robustness": 0.81,
                "cost": 0.11,
                "tradeoff_score": 0.44,
                "layer_ready_ratio": 0.7,
                "guard_coverage_ratio": 0.6,
                "critical_ready_ratio": 0.6,
                "recoverable_ratio": 0.9,
                "reconfiguration_cost": 10.0,
                "expected_recovery_cost": 5.0,
            }
            search_cls.return_value.find_worst_case.return_value = ({1: 0.7}, 0.37)

            row = exp._evaluate_ablation_variant(
                problem=problem,
                variant_name="DR-SLG-Full",
                flags={"use_dr": True, "epsilon": 0.3},
                seed=42,
                dr_solver_kwargs={
                    "gamma_fraction": 0.4,
                    "follower_solver": "lp",
                    "worst_case_max_eval": 80,
                },
                common_epsilon=0.3,
            )

        self.assertEqual(row["method"], "DR-SLG-Full")
        self.assertEqual(row["nominal_robustness_cost_score"], 0.91)
        self.assertEqual(row["worst_case_robustness_cost_score"], 0.37)


if __name__ == "__main__":
    unittest.main()
