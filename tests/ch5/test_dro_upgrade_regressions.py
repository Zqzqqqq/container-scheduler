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
from ch5.algorithms.stackelberg_cache import (
    DRCloudLeader,
    StackelbergCacheSolver,
    _init_state,
)
from ch5.eval.evaluator import evaluate_methods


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
                correlated_risk_group="g-primary",
            ),
            2: AnalyticNode(
                node_id=2,
                neighbors={1},
                cache_capacity=12,
                failure_prob=0.1,
                recovery_budget=6,
                initial_cached_layers={"base"},
                correlated_risk_group="g-safe",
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


class DroUpgradeRegressionTests(unittest.TestCase):
    def test_ensemble_push_value_includes_ood_term_when_dro_enabled(self) -> None:
        leader = DRCloudLeader(
            _tiny_problem(),
            seed=3,
            epsilon=0.3,
            ood_weight=0.25,
        )

        score = leader._ensemble_push_value(nom_val=1.0, wc_val=0.6, ood_val=0.2)

        self.assertAlmostEqual(score, 0.7)

    def test_ensemble_push_value_reverts_to_nominal_when_epsilon_zero(self) -> None:
        leader = DRCloudLeader(
            _tiny_problem(),
            seed=3,
            epsilon=0.0,
            ood_weight=0.25,
        )

        score = leader._ensemble_push_value(nom_val=1.0, wc_val=0.6, ood_val=0.2)

        self.assertAlmostEqual(score, 1.0)

    def test_phase3_reverts_when_worst_case_objective_drops_even_slightly(self) -> None:
        problem = _tiny_problem()
        leader = DRCloudLeader(problem, seed=7)
        state = _init_state(problem)
        ambiguity = SimpleNamespace(dim=2)

        with (
            patch(
                "ch5.algorithms.stackelberg_cache.solve_follower_lp",
                return_value=({"app"}, set()),
            ),
            patch.object(
                leader,
                "_worst_case_objective",
                side_effect=[1.0, 0.999, 0.999],
            ) as worst_obj,
        ):
            leader._phase3_follower_response(state, ambiguity, lam=0.6)

        self.assertGreaterEqual(worst_obj.call_count, 2)
        self.assertNotIn("app", state.current_cached_layers[2])

    def test_phase3_reverts_when_worst_case_objective_drops(self) -> None:
        problem = _tiny_problem()
        leader = DRCloudLeader(problem, seed=7)
        state = _init_state(problem)
        ambiguity = SimpleNamespace(dim=2)

        with (
            patch(
                "ch5.algorithms.stackelberg_cache.solve_follower_lp",
                return_value=({"app"}, set()),
            ),
            patch.object(
                leader.evaluator,
                "evaluate_plan",
                return_value={"robustness_cost_score": 1.0},
            ),
            patch.object(
                leader,
                "_worst_case_objective",
                side_effect=[1.0, 0.0, 0.0],
            ) as worst_obj,
        ):
            leader._phase3_follower_response(state, ambiguity, lam=0.6)

        self.assertGreaterEqual(worst_obj.call_count, 2)
        self.assertNotIn("app", state.current_cached_layers[2])

    def test_dr_leader_builds_ambiguity_with_configured_gamma(self) -> None:
        problem = _tiny_problem()
        leader = DRCloudLeader(
            problem,
            seed=11,
            epsilon=0.25,
            gamma_fraction=0.7,
            worst_case_max_eval=17,
        )

        with (
            patch(
                "ch5.algorithms.stackelberg_cache.build_ambiguity_set",
                return_value=SimpleNamespace(dim=2),
            ) as build_amb,
            patch.object(leader, "_record_convergence"),
            patch.object(leader, "_worst_case_objective", return_value=0.0),
            patch.object(leader, "_dro_gcc_push"),
            patch.object(leader, "_phase3_follower_response", return_value={}),
            patch.object(leader, "_detect_implicit_guards"),
            patch.object(leader, "_adaptive_epsilon", return_value=0.25),
        ):
            leader.max_outer_iterations = 0
            leader.optimize(lam=0.6, max_iter=0)

        self.assertTrue(build_amb.called)
        call_kwargs = build_amb.call_args[1]
        self.assertEqual(call_kwargs.get("gamma_fraction"), 0.7)

    def test_evaluate_methods_forwards_dr_solver_kwargs(self) -> None:
        problem = _tiny_problem()

        with patch("ch5.eval.evaluator.StackelbergCacheSolver") as solver_cls:
            solver_cls.return_value.solve.return_value = LayerPlan(method="dr_slg_cache")

            rows = evaluate_methods(
                problem,
                ["dr_slg_cache"],
                seed=5,
                dr_solver_kwargs={
                    "epsilon": 0.2,
                    "gamma_fraction": 0.65,
                    "worst_case_max_eval": 19,
                    "follower_solver": "lp",
                },
            )

        self.assertEqual(len(rows), 1)
        _, kwargs = solver_cls.call_args
        self.assertEqual(kwargs["epsilon"], 0.2)
        self.assertEqual(kwargs["gamma_fraction"], 0.65)
        self.assertEqual(kwargs["worst_case_max_eval"], 19)
        self.assertEqual(kwargs["follower_solver"], "lp")

    def test_stackelberg_solver_forwards_ood_kwargs(self) -> None:
        problem = _tiny_problem()

        with patch("ch5.algorithms.stackelberg_cache.DRCloudLeader") as leader_cls:
            leader_cls.return_value.optimize.return_value = LayerPlan(method="dr_slg_cache")

            solver = StackelbergCacheSolver(
                problem,
                seed=5,
                epsilon=0.3,
                ood_weight=0.35,
                ood_shift_epsilon=0.9,
            )
            solver.solve()

        _, kwargs = leader_cls.call_args
        self.assertEqual(kwargs["ood_weight"], 0.35)
        self.assertEqual(kwargs["ood_shift_epsilon"], 0.9)


if __name__ == "__main__":
    unittest.main()
