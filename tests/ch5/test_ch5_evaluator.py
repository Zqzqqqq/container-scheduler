from __future__ import annotations

import unittest
from pathlib import Path

from ch5.configs.default import DEFAULT_METHODS, Chapter5Config
from ch5.eval.evaluator import (
    build_problem_from_scene,
    build_scenarios,
    resolve_methods,
)
from foundation.scenes.builder import SceneBuilder

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = REPO_ROOT / "data"


def _build_scene(seed: int = 42):
    config = Chapter5Config(
        dataset_root=DATA_ROOT,
        seed=seed,
        num_edge_servers=12,
        num_users=120,
        num_services=10,
    )
    spec = config.to_scene_spec()
    return SceneBuilder(DATA_ROOT).build(spec)


class Chapter5EvaluatorTests(unittest.TestCase):
    def test_default_methods_include_core_algorithms(self) -> None:
        self.assertIn("dr_slg_cache", DEFAULT_METHODS)
        self.assertIn("tsic_adp", DEFAULT_METHODS)
        self.assertIn("rpm_mc", DEFAULT_METHODS)
        self.assertIn("setcover_greedy", DEFAULT_METHODS)
        self.assertIn("random", DEFAULT_METHODS)
        self.assertIn("retention_aware", DEFAULT_METHODS)
        self.assertNotIn("cloud_rebuild_only", DEFAULT_METHODS)
        self.assertNotIn("gt_ft_plus", DEFAULT_METHODS)

    def test_resolve_methods_all_returns_defaults(self) -> None:
        self.assertEqual(resolve_methods(["all"]), list(DEFAULT_METHODS))

    @unittest.skipUnless(DATA_ROOT.is_dir(), "data/ directory not found")
    def test_scene_construction_is_deterministic(self) -> None:
        scene_a = _build_scene(42)
        scene_b = _build_scene(42)
        snap_a = [(n.node_id, n.coordinate.x, n.coordinate.y) for n in scene_a.edge_nodes]
        snap_b = [(n.node_id, n.coordinate.x, n.coordinate.y) for n in scene_b.edge_nodes]
        self.assertEqual(snap_a, snap_b)

    @unittest.skipUnless(DATA_ROOT.is_dir(), "data/ directory not found")
    def test_build_problem_spreads_critical_services(self) -> None:
        scene = _build_scene(42)
        scenario = build_scenarios("full")[0]
        problem = build_problem_from_scene(scene, scenario, seed=42, guard_ratio=0.20)

        critical_primary_nodes = {
            svc.primary_node_id
            for svc in problem.services.values()
            if svc.is_critical
        }
        self.assertGreaterEqual(len(critical_primary_nodes), 2)

    @unittest.skipUnless(DATA_ROOT.is_dir(), "data/ directory not found")
    def test_build_problem_produces_valid_structure(self) -> None:
        scene = _build_scene(42)
        scenario = build_scenarios("smoke")[0]
        problem = build_problem_from_scene(scene, scenario, seed=42)

        self.assertGreater(len(problem.nodes), 0)
        self.assertGreater(len(problem.services), 0)
        self.assertGreater(len(problem.layer_sizes), 0)
        self.assertGreater(problem.push_budget, 0)
        for node in problem.nodes.values():
            self.assertGreater(node.cache_capacity, 0)
            self.assertGreater(node.recovery_budget, 0)
        for svc in problem.services.values():
            self.assertTrue(svc.required_layers)
            self.assertIn(svc.primary_node_id, problem.nodes)


if __name__ == "__main__":
    unittest.main()
