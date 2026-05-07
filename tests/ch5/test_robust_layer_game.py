from __future__ import annotations

import unittest

from ch5.algorithms.robust_layer_game import (
    AnalyticNode,
    AnalyticRobustnessEvaluator,
    AnalyticService,
    EdgeTransfer,
    LayerPlan,
    RobustLayerGame,
    RobustLayerProblem,
    build_baseline_plan,
)
from ch5.eval.evaluator import evaluate_methods


class Chapter5AnalyticEvaluatorTests(unittest.TestCase):
    def test_ready_and_cloud_assisted_recovery_are_separated(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"L1": 10, "L2": 20, "L3": 5, "L4": 7},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=100,
                    failure_prob=0.2,
                    recovery_budget=0,
                    resident_layers={"L1", "L2"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1, 3},
                    cache_capacity=100,
                    failure_prob=0.1,
                    recovery_budget=10,
                    resident_layers={"L1", "L2", "L3"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={2},
                    cache_capacity=100,
                    failure_prob=0.4,
                    recovery_budget=10,
                    resident_layers={"L3", "L4"},
                ),
            },
            services={
                "svc-ready": AnalyticService(
                    service_id="svc-ready",
                    required_layers={"L1", "L2"},
                    primary_node_id=1,
                    weight=1.0,
                ),
                "svc-cloud": AnalyticService(
                    service_id="svc-cloud",
                    required_layers={"L3", "L4"},
                    primary_node_id=3,
                    weight=1.0,
                ),
            },
        )

        metrics = AnalyticRobustnessEvaluator(problem).evaluate_plan(LayerPlan(method="base"))

        self.assertAlmostEqual(metrics["recoverable_ratio"], 1.0)
        self.assertAlmostEqual(metrics["layer_ready_ratio"], 0.5)
        self.assertAlmostEqual(metrics["neighbor_recovery_ratio"], 0.5)
        self.assertAlmostEqual(metrics["cloud_assisted_recovery_ratio"], 0.5)
        self.assertAlmostEqual(metrics["expected_recovery_cost"], 2.8)

    def test_guard_assignment_surfaces_guard_and_critical_metrics(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"L1": 10, "L2": 20},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=64,
                    failure_prob=0.5,
                    recovery_budget=0,
                    resident_layers={"L1", "L2"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=64,
                    failure_prob=0.1,
                    recovery_budget=0,
                    initial_cached_layers={"L1", "L2"},
                ),
            },
            services={
                "svc-critical": AnalyticService(
                    service_id="svc-critical",
                    required_layers={"L1", "L2"},
                    primary_node_id=1,
                    weight=1.0,
                    criticality=0.95,
                    is_critical=True,
                )
            },
        )

        plan = LayerPlan(
            method="gt_ft_plus",
            guard_assignments={"svc-critical": 2},
        )
        metrics = AnalyticRobustnessEvaluator(problem).evaluate_plan(plan)

        self.assertAlmostEqual(metrics["guard_coverage_ratio"], 0.81)
        self.assertAlmostEqual(metrics["critical_ready_ratio"], 0.81)
        self.assertAlmostEqual(metrics["risk_weighted_ready_ratio"], 0.81)

    def test_adding_useful_layer_improves_robustness_benefit(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"L1": 8, "L2": 12},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=64,
                    failure_prob=0.5,
                    recovery_budget=12,
                    resident_layers={"L1", "L2"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=64,
                    failure_prob=0.1,
                    recovery_budget=12,
                    resident_layers={"L1"},
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"L1", "L2"},
                    primary_node_id=1,
                    weight=1.0,
                )
            },
        )
        evaluator = AnalyticRobustnessEvaluator(problem)

        without_push = evaluator.evaluate_plan(LayerPlan(method="no-push"))
        with_push = evaluator.evaluate_plan(
            LayerPlan(method="push-l2", accepted_pushes={2: {"L2"}})
        )

        self.assertLess(without_push["robustness_benefit"], with_push["robustness_benefit"])
        self.assertAlmostEqual(without_push["layer_ready_ratio"], 0.0)
        self.assertAlmostEqual(with_push["layer_ready_ratio"], 1.0)

    def test_cloud_rebuild_only_baseline_has_no_layer_ready_recovery(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"L1": 9, "L2": 11},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=64,
                    failure_prob=0.3,
                    recovery_budget=0,
                    resident_layers={"L1", "L2"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=64,
                    failure_prob=0.1,
                    recovery_budget=11,
                    resident_layers={"L1"},
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"L1", "L2"},
                    primary_node_id=1,
                    weight=1.0,
                )
            },
        )

        plan = build_baseline_plan(problem, "cloud_rebuild_only")
        metrics = AnalyticRobustnessEvaluator(problem).evaluate_plan(plan)

        self.assertEqual(plan.accepted_pushes, {})
        self.assertAlmostEqual(metrics["layer_ready_ratio"], 0.0)
        self.assertAlmostEqual(metrics["cloud_assisted_recovery_ratio"], 1.0)

    def test_storage_and_push_costs_count_only_extra_layers(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"L1": 10, "L2": 20},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2, 3},
                    cache_capacity=128,
                    failure_prob=0.2,
                    recovery_budget=0,
                    resident_layers={"L1"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=128,
                    failure_prob=0.2,
                    recovery_budget=0,
                    base_cached_layers=set(),
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1},
                    cache_capacity=128,
                    failure_prob=0.2,
                    recovery_budget=0,
                    base_cached_layers=set(),
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"L1"},
                    primary_node_id=1,
                    weight=1.0,
                )
            },
        )

        plan = LayerPlan(
            method="cost-check",
            accepted_pushes={2: {"L1", "L2"}, 3: {"L2"}},
        )
        metrics = AnalyticRobustnessEvaluator(problem).evaluate_plan(plan)

        self.assertAlmostEqual(metrics["storage_cost"], 50.0)
        self.assertAlmostEqual(metrics["push_cost"], 50.0)

    def test_robust_layer_game_prioritizes_shared_critical_layers(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"shared": 10, "u1": 10, "u2": 10},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={3},
                    cache_capacity=40,
                    failure_prob=0.4,
                    recovery_budget=20,
                    resident_layers={"shared", "u1"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={3},
                    cache_capacity=40,
                    failure_prob=0.4,
                    recovery_budget=20,
                    resident_layers={"shared", "u2"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1, 2},
                    cache_capacity=10,
                    failure_prob=0.1,
                    recovery_budget=20,
                    base_cached_layers=set(),
                ),
            },
            services={
                "svc-1": AnalyticService(
                    service_id="svc-1",
                    required_layers={"shared", "u1"},
                    primary_node_id=1,
                    weight=1.0,
                ),
                "svc-2": AnalyticService(
                    service_id="svc-2",
                    required_layers={"shared", "u2"},
                    primary_node_id=2,
                    weight=0.9,
                ),
            },
            push_budget=10,
        )

        plan = RobustLayerGame(problem).solve()

        self.assertEqual(plan.accepted_pushes[3], {"shared"})

    def test_gt_ft_plus_emits_guard_assignments_for_hottest_service(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 10, "hot": 8, "cold": 8},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={3},
                    cache_capacity=40,
                    failure_prob=0.6,
                    recovery_budget=8,
                    resident_layers={"base", "hot"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={3},
                    cache_capacity=40,
                    failure_prob=0.2,
                    recovery_budget=8,
                    resident_layers={"base", "cold"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1, 2},
                    cache_capacity=18,
                    failure_prob=0.1,
                    recovery_budget=8,
                    initial_cached_layers={"base"},
                    guard_slots=1,
                ),
            },
            services={
                "svc-hot": AnalyticService(
                    service_id="svc-hot",
                    required_layers={"base", "hot"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                    criticality=0.95,
                    is_critical=True,
                ),
                "svc-cold": AnalyticService(
                    service_id="svc-cold",
                    required_layers={"base", "cold"},
                    primary_node_id=2,
                    weight=0.2,
                    popularity=0.2,
                    criticality=0.20,
                    is_critical=False,
                ),
            },
            push_budget=8,
        )

        plan = RobustLayerGame(problem, seed=5).solve()

        self.assertEqual(plan.method, "gt_ft_plus")
        self.assertEqual(plan.guard_assignments["svc-hot"], 3)
        self.assertIn("svc-hot", plan.selected_bundles)
        self.assertNotIn("svc-cold", plan.guard_assignments)

    def test_gt_ft_plus_guard_solver_selects_best_bundle_combination_under_budget(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"a": 9, "b": 5, "c": 5},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={4},
                    cache_capacity=40,
                    failure_prob=0.6,
                    recovery_budget=9,
                    resident_layers={"a"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={5},
                    cache_capacity=40,
                    failure_prob=0.4,
                    recovery_budget=5,
                    resident_layers={"b"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={6},
                    cache_capacity=40,
                    failure_prob=0.4,
                    recovery_budget=5,
                    resident_layers={"c"},
                ),
                4: AnalyticNode(
                    node_id=4,
                    neighbors={1},
                    cache_capacity=20,
                    failure_prob=0.1,
                    recovery_budget=9,
                    initial_cached_layers=set(),
                    guard_slots=1,
                ),
                5: AnalyticNode(
                    node_id=5,
                    neighbors={2},
                    cache_capacity=20,
                    failure_prob=0.1,
                    recovery_budget=5,
                    initial_cached_layers=set(),
                    guard_slots=1,
                ),
                6: AnalyticNode(
                    node_id=6,
                    neighbors={3},
                    cache_capacity=20,
                    failure_prob=0.1,
                    recovery_budget=5,
                    initial_cached_layers=set(),
                    guard_slots=1,
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"a"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                    criticality=1.0,
                    is_critical=True,
                ),
                "svc-b": AnalyticService(
                    service_id="svc-b",
                    required_layers={"b"},
                    primary_node_id=2,
                    weight=0.8,
                    popularity=0.8,
                    criticality=0.8,
                    is_critical=True,
                ),
                "svc-c": AnalyticService(
                    service_id="svc-c",
                    required_layers={"c"},
                    primary_node_id=3,
                    weight=0.8,
                    popularity=0.8,
                    criticality=0.8,
                    is_critical=True,
                ),
            },
            push_budget=10,
            guard_budget_count=2,
        )

        plan = RobustLayerGame(problem, seed=17).solve()

        self.assertNotIn("svc-a", plan.guard_assignments)
        self.assertEqual(plan.guard_assignments["svc-b"], 5)
        self.assertEqual(plan.guard_assignments["svc-c"], 6)

    def test_risk_sensitive_guard_solver_prefers_safer_backup_and_improves_score(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "app": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2, 3},
                    cache_capacity=20,
                    failure_prob=0.6,
                    recovery_budget=6,
                    resident_layers={"base", "app"},
                    correlated_risk_group="g-primary",
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=20,
                    failure_prob=0.42,
                    recovery_budget=6,
                    initial_cached_layers={"base", "app"},
                    guard_slots=1,
                    correlated_risk_group="g-primary",
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1},
                    cache_capacity=20,
                    failure_prob=0.06,
                    recovery_budget=6,
                    initial_cached_layers={"base"},
                    guard_slots=1,
                    correlated_risk_group="g-safe",
                ),
            },
            services={
                "svc-critical": AnalyticService(
                    service_id="svc-critical",
                    required_layers={"base", "app"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                    criticality=1.0,
                    is_critical=True,
                )
            },
            push_budget=6,
            guard_budget_count=1,
        )

        risk_plan = RobustLayerGame(problem, seed=23, method_name="gt_ft_plus").solve()
        no_risk_plan = RobustLayerGame(problem, seed=23, enable_risk=False, method_name="gt_ft_plus_no_risk").solve()
        evaluator = AnalyticRobustnessEvaluator(problem)
        risk_metrics = evaluator.evaluate_plan(risk_plan)
        no_risk_metrics = evaluator.evaluate_plan(no_risk_plan)

        self.assertEqual(risk_plan.guard_assignments["svc-critical"], 3)
        self.assertEqual(no_risk_plan.guard_assignments["svc-critical"], 2)
        self.assertGreater(risk_metrics["risk_weighted_ready_ratio"], no_risk_metrics["risk_weighted_ready_ratio"])
        self.assertGreater(risk_metrics["robustness_cost_score"], no_risk_metrics["robustness_cost_score"])

    def test_evaluator_applies_evictions_transfers_and_cloud_pushes(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"L1": 10, "L2": 12, "L3": 8},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=20,
                    failure_prob=0.4,
                    recovery_budget=20,
                    resident_layers={"L1"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=12,
                    failure_prob=0.1,
                    recovery_budget=20,
                    initial_cached_layers={"L3"},
                ),
            },
            services={
                "svc-a": AnalyticService(
                    service_id="svc-a",
                    required_layers={"L1", "L2"},
                    primary_node_id=1,
                    weight=1.0,
                )
            },
            cloud_push_cost_weight=3.0,
            edge_transfer_cost_weight=1.0,
            eviction_cost_weight=0.25,
        )
        plan = LayerPlan(
            method="stateful",
            evictions={2: {"L3"}},
            edge_transfers=[EdgeTransfer(layer_id="L1", source_node_id=1, target_node_id=2)],
            cloud_pushes={2: {"L2"}},
        )

        metrics = AnalyticRobustnessEvaluator(problem).evaluate_plan(plan)

        self.assertAlmostEqual(metrics["layer_ready_ratio"], 1.0)
        self.assertAlmostEqual(metrics["storage_cost"], 22.0)
        self.assertAlmostEqual(metrics["push_cost"], 36.0)
        self.assertAlmostEqual(metrics["edge_transfer_cost"], 10.0)
        self.assertAlmostEqual(metrics["cloud_pull_cost"], 36.0)
        self.assertAlmostEqual(metrics["eviction_cost"], 2.0)
        self.assertAlmostEqual(metrics["reconfiguration_cost"], 48.0)
        self.assertAlmostEqual(metrics["state_reuse_ratio"], 0.0)
        self.assertAlmostEqual(metrics["edge_reuse_ratio"], 10.0 / 22.0)
        self.assertAlmostEqual(metrics["cloud_pull_ratio"], 12.0 / 22.0)

    def test_solver_prefers_edge_transfer_over_cloud_push_when_source_exists(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 10, "need": 9},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=20,
                    failure_prob=0.5,
                    recovery_budget=9,
                    resident_layers={"base", "need"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=20,
                    failure_prob=0.1,
                    recovery_budget=9,
                    initial_cached_layers={"base"},
                ),
            },
            services={
                "svc": AnalyticService(
                    service_id="svc",
                    required_layers={"base", "need"},
                    primary_node_id=1,
                    weight=1.0,
                )
            },
            cloud_push_cost_weight=4.0,
            edge_transfer_cost_weight=1.0,
        )

        plan = RobustLayerGame(problem, seed=7).solve()

        self.assertEqual(plan.cloud_pushes, {})
        self.assertEqual(len(plan.edge_transfers), 1)
        self.assertEqual(plan.edge_transfers[0].layer_id, "need")
        self.assertEqual(plan.edge_transfers[0].source_node_id, 1)
        self.assertEqual(plan.edge_transfers[0].target_node_id, 2)

    def test_solver_can_evict_low_value_initial_cache_to_admit_useful_layer(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"old": 10, "keep": 5, "need": 10},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=30,
                    failure_prob=0.5,
                    recovery_budget=10,
                    resident_layers={"keep", "need"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=15,
                    failure_prob=0.1,
                    recovery_budget=10,
                    initial_cached_layers={"old", "keep"},
                ),
            },
            services={
                "svc": AnalyticService(
                    service_id="svc",
                    required_layers={"keep", "need"},
                    primary_node_id=1,
                    weight=1.0,
                )
            },
            cloud_push_cost_weight=4.0,
            edge_transfer_cost_weight=1.0,
        )

        plan = RobustLayerGame(problem, seed=11).solve()

        self.assertEqual(plan.evictions[2], {"old"})
        self.assertEqual({transfer.layer_id for transfer in plan.edge_transfers}, {"need"})

    def test_same_round_transferred_layer_is_not_reused_as_new_source(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 10, "need": 8},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=20,
                    failure_prob=0.4,
                    recovery_budget=8,
                    resident_layers={"base", "need"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1, 3},
                    cache_capacity=20,
                    failure_prob=0.2,
                    recovery_budget=8,
                    initial_cached_layers={"base"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={2},
                    cache_capacity=20,
                    failure_prob=0.2,
                    recovery_budget=8,
                    initial_cached_layers={"base"},
                ),
            },
            services={
                "svc-1": AnalyticService(
                    service_id="svc-1",
                    required_layers={"base", "need"},
                    primary_node_id=1,
                    weight=1.0,
                ),
                "svc-2": AnalyticService(
                    service_id="svc-2",
                    required_layers={"base", "need"},
                    primary_node_id=2,
                    weight=0.9,
                ),
            },
            cloud_push_cost_weight=10.0,
            edge_transfer_cost_weight=1.0,
        )

        plan = RobustLayerGame(problem, seed=13).solve()

        transfers_to_two = [
            t for t in plan.edge_transfers if t.target_node_id == 2 and t.layer_id == "need"
        ]
        transfers_to_three = [
            t for t in plan.edge_transfers if t.target_node_id == 3 and t.layer_id == "need"
        ]
        self.assertEqual(len(transfers_to_two), 1)
        self.assertEqual(transfers_to_two[0].source_node_id, 1)
        self.assertTrue(all(t.source_node_id != 2 for t in transfers_to_three))

    def test_retention_aware_replan_evicts_stale_initial_cache(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"old": 10, "keep": 5, "need": 9},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=30,
                    failure_prob=0.5,
                    recovery_budget=9,
                    resident_layers={"keep", "need"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=14,
                    failure_prob=0.1,
                    recovery_budget=9,
                    initial_cached_layers={"old", "keep"},
                ),
            },
            services={
                "svc": AnalyticService(
                    service_id="svc",
                    required_layers={"keep", "need"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                )
            },
            cloud_push_cost_weight=4.0,
            edge_transfer_cost_weight=1.0,
        )

        plan = build_baseline_plan(problem, "retention_aware_replan", seed=17)

        self.assertEqual(plan.evictions[2], {"old"})
        self.assertEqual(len(plan.edge_transfers), 1)
        self.assertEqual(plan.edge_transfers[0].layer_id, "need")
        self.assertEqual(plan.edge_transfers[0].source_node_id, 1)

    def test_cross_edge_pcache_prefers_lowest_cost_edge_source(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"shared": 10},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={3},
                    cache_capacity=20,
                    failure_prob=0.4,
                    recovery_budget=10,
                    resident_layers={"shared"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors=set(),
                    cache_capacity=20,
                    failure_prob=0.1,
                    recovery_budget=10,
                    initial_cached_layers={"shared"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1},
                    cache_capacity=20,
                    failure_prob=0.1,
                    recovery_budget=10,
                    initial_cached_layers=set(),
                ),
            },
            services={
                "svc": AnalyticService(
                    service_id="svc",
                    required_layers={"shared"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                )
            },
            edge_transfer_costs={(1, 3): 3.0, (2, 3): 1.0},
            cloud_push_cost_weight=5.0,
            edge_transfer_cost_weight=1.0,
        )

        plan = build_baseline_plan(problem, "cross_edge_pcache", seed=23)

        self.assertEqual(plan.cloud_pushes, {})
        self.assertEqual(len(plan.edge_transfers), 1)
        self.assertEqual(plan.edge_transfers[0].layer_id, "shared")
        self.assertEqual(plan.edge_transfers[0].source_node_id, 2)
        self.assertEqual(plan.edge_transfers[0].target_node_id, 3)

    def test_retention_aware_replan_beats_greedy_when_reorganization_is_required(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"old": 10, "keep": 4, "need": 10},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=24,
                    failure_prob=0.5,
                    recovery_budget=10,
                    resident_layers={"keep", "need"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=14,
                    failure_prob=0.1,
                    recovery_budget=0,
                    initial_cached_layers={"old", "keep"},
                ),
            },
            services={
                "svc": AnalyticService(
                    service_id="svc",
                    required_layers={"keep", "need"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                )
            },
            push_budget=10,
            cloud_push_cost_weight=4.0,
            edge_transfer_cost_weight=1.0,
        )
        evaluator = AnalyticRobustnessEvaluator(problem)

        retention_plan = build_baseline_plan(problem, "retention_aware_replan", seed=41)
        greedy_plan = build_baseline_plan(problem, "greedy_replan", seed=41)
        retention_metrics = evaluator.evaluate_plan(retention_plan)
        greedy_metrics = evaluator.evaluate_plan(greedy_plan)

        self.assertGreater(retention_metrics["layer_ready_ratio"], greedy_metrics["layer_ready_ratio"])
        self.assertGreater(retention_metrics["robustness_cost_score"], greedy_metrics["robustness_cost_score"])

    def test_cross_edge_pcache_beats_greedy_when_low_cost_remote_source_exists(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "need": 10, "noise": 10},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={3},
                    cache_capacity=30,
                    failure_prob=0.5,
                    recovery_budget=10,
                    resident_layers={"base", "need"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors=set(),
                    cache_capacity=30,
                    failure_prob=0.1,
                    recovery_budget=10,
                    initial_cached_layers={"need"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1},
                    cache_capacity=24,
                    failure_prob=0.1,
                    recovery_budget=10,
                    initial_cached_layers={"base", "noise"},
                ),
            },
            services={
                "svc": AnalyticService(
                    service_id="svc",
                    required_layers={"base", "need"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                )
            },
            edge_transfer_costs={(1, 3): 4.0, (2, 3): 1.0},
            push_budget=10,
            cloud_push_cost_weight=5.0,
            edge_transfer_cost_weight=1.0,
        )
        evaluator = AnalyticRobustnessEvaluator(problem)

        pcache_plan = build_baseline_plan(problem, "cross_edge_pcache", seed=43)
        greedy_plan = build_baseline_plan(problem, "greedy_replan", seed=43)
        pcache_metrics = evaluator.evaluate_plan(pcache_plan)
        greedy_metrics = evaluator.evaluate_plan(greedy_plan)

        self.assertLess(pcache_metrics["reconfiguration_cost"], greedy_metrics["reconfiguration_cost"])
        self.assertGreater(pcache_metrics["robustness_cost_score"], greedy_metrics["robustness_cost_score"])

    def test_retention_and_pcache_diverge_on_state_preservation_vs_cross_edge_proximity(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "shared": 5, "app": 6, "stale": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={3, 4},
                    cache_capacity=30,
                    failure_prob=0.6,
                    recovery_budget=11,
                    resident_layers={"base", "shared", "app"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors=set(),
                    cache_capacity=30,
                    failure_prob=0.1,
                    recovery_budget=11,
                    initial_cached_layers={"shared", "app"},
                ),
                3: AnalyticNode(
                    node_id=3,
                    neighbors={1},
                    cache_capacity=15,
                    failure_prob=0.1,
                    recovery_budget=11,
                    initial_cached_layers={"base", "shared", "stale"},
                ),
                4: AnalyticNode(
                    node_id=4,
                    neighbors={1},
                    cache_capacity=15,
                    failure_prob=0.1,
                    recovery_budget=11,
                    initial_cached_layers={"base"},
                ),
            },
            services={
                "svc": AnalyticService(
                    service_id="svc",
                    required_layers={"base", "shared", "app"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                    criticality=1.0,
                )
            },
            edge_transfer_costs={(2, 3): 10.0, (2, 4): 1.0, (1, 3): 8.0, (1, 4): 5.0},
            cloud_push_cost_weight=20.0,
            edge_transfer_cost_weight=1.0,
            push_budget=11,
        )

        retention_plan = build_baseline_plan(problem, "retention_aware_replan", seed=7)
        pcache_plan = build_baseline_plan(problem, "cross_edge_pcache", seed=7)

        self.assertNotEqual(retention_plan.accepted_pushes, pcache_plan.accepted_pushes)
        self.assertIn(3, retention_plan.accepted_pushes)
        self.assertIn(4, pcache_plan.accepted_pushes)

    def test_greedy_replan_picks_high_value_per_cost_layer(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"hot": 6, "cold": 12},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=32,
                    failure_prob=0.5,
                    recovery_budget=12,
                    resident_layers={"hot", "cold"},
                ),
                2: AnalyticNode(
                    node_id=2,
                    neighbors={1},
                    cache_capacity=12,
                    failure_prob=0.1,
                    recovery_budget=12,
                    initial_cached_layers=set(),
                ),
            },
            services={
                "svc-hot": AnalyticService(
                    service_id="svc-hot",
                    required_layers={"hot"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                ),
                "svc-cold": AnalyticService(
                    service_id="svc-cold",
                    required_layers={"cold"},
                    primary_node_id=1,
                    weight=0.2,
                    popularity=0.2,
                ),
            },
            cloud_push_cost_weight=4.0,
            edge_transfer_cost_weight=1.0,
            push_budget=6,
        )

        plan = build_baseline_plan(problem, "greedy_replan", seed=29)

        self.assertEqual(len(plan.edge_transfers), 1)
        self.assertEqual(plan.edge_transfers[0].layer_id, "hot")
        self.assertEqual(plan.edge_transfers[0].target_node_id, 2)


    def test_lru_replan_outperforms_random_on_partial_cache_scenario(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "hot": 6, "cold": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=32,
                    failure_prob=0.5,
                    recovery_budget=6,
                    resident_layers={"base", "hot", "cold"},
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
                "svc-hot": AnalyticService(
                    service_id="svc-hot",
                    required_layers={"base", "hot"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                ),
                "svc-cold": AnalyticService(
                    service_id="svc-cold",
                    required_layers={"base", "cold"},
                    primary_node_id=1,
                    weight=0.2,
                    popularity=0.2,
                ),
            },
            push_budget=6,
            cloud_push_cost_weight=4.0,
            edge_transfer_cost_weight=1.0,
        )
        evaluator = AnalyticRobustnessEvaluator(problem)

        lru_plan = build_baseline_plan(problem, "lru", seed=7)
        random_plan = build_baseline_plan(problem, "random", seed=7)
        lru_metrics = evaluator.evaluate_plan(lru_plan)
        random_metrics = evaluator.evaluate_plan(random_plan)

        self.assertGreater(lru_metrics["robustness_cost_score"], random_metrics["robustness_cost_score"])

    def test_greedy_replan_outperforms_random_on_partial_cache_scenario(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "hot": 6, "cold": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2},
                    cache_capacity=32,
                    failure_prob=0.5,
                    recovery_budget=6,
                    resident_layers={"base", "hot", "cold"},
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
                "svc-hot": AnalyticService(
                    service_id="svc-hot",
                    required_layers={"base", "hot"},
                    primary_node_id=1,
                    weight=1.0,
                    popularity=1.0,
                ),
                "svc-cold": AnalyticService(
                    service_id="svc-cold",
                    required_layers={"base", "cold"},
                    primary_node_id=1,
                    weight=0.2,
                    popularity=0.2,
                ),
            },
            push_budget=6,
            cloud_push_cost_weight=4.0,
            edge_transfer_cost_weight=1.0,
        )
        evaluator = AnalyticRobustnessEvaluator(problem)

        greedy_plan = build_baseline_plan(problem, "greedy_replan", seed=7)
        random_plan = build_baseline_plan(problem, "random", seed=7)
        greedy_metrics = evaluator.evaluate_plan(greedy_plan)
        random_metrics = evaluator.evaluate_plan(random_plan)

        self.assertGreater(greedy_metrics["robustness_cost_score"], random_metrics["robustness_cost_score"])

    def test_evaluate_methods_accepts_rdmo_cache(self) -> None:
        problem = RobustLayerProblem(
            layer_sizes={"base": 4, "app": 6},
            nodes={
                1: AnalyticNode(
                    node_id=1,
                    neighbors={2, 3},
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

        rows = evaluate_methods(problem, ["rdmo_cache"], seed=17)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["method"], "rdmo_cache")


if __name__ == "__main__":
    unittest.main()
