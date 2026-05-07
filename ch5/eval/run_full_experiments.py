"""Chapter 5 full experiment matrix runner.

Generates all CSV data needed for the paper:
  1. Main comparison (5 scenarios x 6 methods)
  2. Multi-seed stability (5 seeds)
  3. Convergence analysis (DR-SLG iteration trace)
  4. Epsilon sensitivity sweep
  5. Scale sensitivity (node count / service count)
  6. Pareto front (lambda sweep)
  7. Ablation study (DR-SLG variants)
  8. Distribution-shift robustness
  9. Lightweight fault-injection recovery validation

Usage::
    python -m ch5.eval.run_full_experiments
    python -m ch5.eval.run_full_experiments --experiments 1 3 7
"""

from __future__ import annotations

import argparse
import csv
import logging
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from ch5.algorithms.ambiguity import WorstCaseSearch, build_ambiguity_set
from ch5.algorithms.robust_layer_game import AnalyticRobustnessEvaluator, build_baseline_plan
from ch5.algorithms.stackelberg_cache import DRScenarioGenerator, StackelbergCacheSolver
from ch5.configs.default import (
    DEFAULT_FOLLOWER_SOLVER,
    DEFAULT_GAMMA_FRACTION,
    DEFAULT_METHODS,
    DEFAULT_WORST_CASE_MAX_EVAL,
)
from ch5.eval.evaluator import (
    build_problem_from_scene,
    build_scenarios,
    evaluate_methods,
    evaluate_methods_with_plans,
    evaluate_pareto_sweep,
    write_results,
)
from foundation.scenes.builder import SceneBuilder

LOGGER = logging.getLogger("ch5_experiments")
OUTPUT_DIR = Path("results/ch5_analytic")

METHODS = list(DEFAULT_METHODS)
SEEDS = [42, 123, 256, 789, 1024]
EPSILON_VALUES = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8]
NODE_COUNTS = [30, 50, 80, 100]
SERVICE_COUNTS = [5, 8, 10, 13]
LAMBDA_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

STD_NODES = 50
STD_USERS = 300
STD_SERVICES = 20

DR_SOLVER_KWARGS = {
    "gamma_fraction": DEFAULT_GAMMA_FRACTION,
    "follower_solver": DEFAULT_FOLLOWER_SOLVER,
    "worst_case_max_eval": DEFAULT_WORST_CASE_MAX_EVAL,
    "max_outer_iterations": 10,
}


def _find_dataset_root() -> Path:
    for p in [Path(__file__).resolve().parents[2] / "data", Path("data")]:
        if p.is_dir():
            return p
    raise FileNotFoundError("Cannot locate data/ directory")


def _build_scene(dataset_root: Path, num_servers: int = STD_NODES,
                 num_users: int = STD_USERS, num_services: int = STD_SERVICES,
                 seed: int = 42):
    from ch5.configs.default import Chapter5Config
    config = Chapter5Config(
        dataset_root=dataset_root, seed=seed,
        num_edge_servers=num_servers, num_users=num_users,
        num_services=num_services,
    )
    return SceneBuilder(dataset_root).build(config.to_scene_spec())


def _write_csv(rows: List[Dict], path: Path, fieldnames: Sequence[str] | None = None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow({k: row.get(k) for k in fieldnames})
    LOGGER.info("Wrote %d rows to %s", len(rows), path)


# ── Experiment 1: Main Comparison ─────────────────────────────────────────

def _worst_case_score(problem, evaluator, plan, epsilon=0.3):
    """Compute worst-case robustness_cost_score under a common ambiguity set."""
    ambiguity = build_ambiguity_set(problem, epsilon=epsilon, gamma_fraction=DEFAULT_GAMMA_FRACTION)
    searcher = WorstCaseSearch(problem, evaluator, ambiguity, max_eval=DEFAULT_WORST_CASE_MAX_EVAL)
    _, wc_score = searcher.find_worst_case(plan)
    return wc_score


def run_exp1_main(dataset_root: Path):
    LOGGER.info("=== Experiment 1: Main Comparison ===")
    scene = _build_scene(dataset_root)
    scenarios = build_scenarios("full")
    all_rows = []
    for sc in scenarios:
        problem = build_problem_from_scene(scene, sc, seed=42, guard_ratio=0.20)
        evaluator = AnalyticRobustnessEvaluator(problem)
        pairs = evaluate_methods_with_plans(problem, METHODS, seed=42, dr_solver_kwargs=DR_SOLVER_KWARGS)
        for plan, r in pairs:
            r["scenario"] = sc.name
            r["guard_ratio"] = 0.20
            r["wc_robustness_cost_score"] = _worst_case_score(problem, evaluator, plan)
            all_rows.append(r)
    out = OUTPUT_DIR / "exp1_main.csv"
    write_results(all_rows, out)
    return all_rows


# ── Experiment 2: Multi-Seed Stability ────────────────────────────────────

def run_exp2_multiseed(dataset_root: Path):
    LOGGER.info("=== Experiment 2: Multi-Seed Stability ===")
    scenarios = build_scenarios("full")
    all_rows = []
    for seed in SEEDS:
        scene = _build_scene(dataset_root, seed=seed)
        for sc in scenarios:
            problem = build_problem_from_scene(scene, sc, seed=seed, guard_ratio=0.20)
            evaluator = AnalyticRobustnessEvaluator(problem)
            pairs = evaluate_methods_with_plans(problem, METHODS, seed=seed, dr_solver_kwargs=DR_SOLVER_KWARGS)
            for plan, r in pairs:
                r["scenario"] = sc.name
                r["seed"] = seed
                r["guard_ratio"] = 0.20
                r["wc_robustness_cost_score"] = _worst_case_score(problem, evaluator, plan)
                all_rows.append(r)
    out = OUTPUT_DIR / "exp2_multiseed.csv"
    fields = ["seed", "scenario", "method", "robustness_cost_score", "wc_robustness_cost_score",
              "robustness", "cost", "tradeoff_score", "layer_ready_ratio",
              "guard_coverage_ratio", "critical_ready_ratio", "recoverable_ratio",
              "reconfiguration_cost", "expected_recovery_cost", "storage_cost"]
    _write_csv(all_rows, out, fields)
    return all_rows


# ── Experiment 3: Convergence Analysis ────────────────────────────────────

def run_exp3_convergence(dataset_root: Path):
    LOGGER.info("=== Experiment 3: Convergence Analysis (DR-SLG) ===")
    all_rows = []
    outer_rows = []
    for n_nodes, n_svc, label in [(30, 15, "small"), (50, 20, "standard"), (80, 25, "large")]:
        LOGGER.info("  Convergence: %s (%d nodes, %d services)", label, n_nodes, n_svc)
        scene = _build_scene(dataset_root, num_servers=n_nodes, num_services=n_svc)
        scenarios = build_scenarios("full")
        for sc in scenarios:
            problem = build_problem_from_scene(scene, sc, seed=42, guard_ratio=0.20)
            solver = StackelbergCacheSolver(
                problem, seed=42, max_iterations=50,
                fine_grained_convergence=True,
                use_dr=True, epsilon=0.3, num_scenarios=5,
                **DR_SOLVER_KWARGS,
            )
            solver.solve()
            for h in solver.convergence_history:
                row = dict(h)
                row["scenario"] = sc.name
                row["scale"] = label
                all_rows.append(row)
            for h in solver.outer_convergence_history:
                row = dict(h)
                row["scenario"] = sc.name
                row["scale"] = label
                outer_rows.append(row)

    out = OUTPUT_DIR / "exp3_convergence.csv"
    fields = ["scale", "scenario", "outer_iteration", "iteration",
              "objective", "best_objective",
              "robustness_benefit", "reconfiguration_cost", "recoverable_ratio",
              "layer_ready_ratio", "guard_coverage_ratio", "critical_ready_ratio",
              "risk_weighted_ready_ratio"]
    _write_csv(all_rows, out, fields)

    out_outer = OUTPUT_DIR / "exp3_outer_convergence.csv"
    outer_fields = ["scale", "scenario", "outer_iteration",
                    "leader_obj", "follower_obj", "leader_follower_gap",
                    "strategy_delta", "evictions_this_round",
                    "robustness_benefit", "reconfiguration_cost", "recoverable_ratio",
                    "layer_ready_ratio", "guard_coverage_ratio", "critical_ready_ratio",
                    "risk_weighted_ready_ratio"]
    _write_csv(outer_rows, out_outer, outer_fields)

    return all_rows


# ── Experiment 4: Epsilon Sensitivity ─────────────────────────────────────

def run_exp4_epsilon_sensitivity(dataset_root: Path):
    LOGGER.info("=== Experiment 4: Epsilon Sensitivity ===")
    scene = _build_scene(dataset_root)
    all_rows = []
    for sc in build_scenarios("full"):
        problem = build_problem_from_scene(scene, sc, seed=42, guard_ratio=0.20)
        evaluator = AnalyticRobustnessEvaluator(problem)
        for eps in EPSILON_VALUES:
            LOGGER.info("  Epsilon = %.2f  scenario = %s", eps, sc.name)
            solver = StackelbergCacheSolver(
                problem, seed=42, use_dr=True,
                epsilon=eps, num_scenarios=5,
                **DR_SOLVER_KWARGS,
            )
            plan = solver.solve()
            metrics = evaluator.compute_robustness_cost(plan)
            metrics["epsilon"] = eps
            metrics["method"] = "dr_slg_cache"
            metrics["scenario"] = sc.name
            metrics["wc_robustness_cost_score"] = _worst_case_score(problem, evaluator, plan)
            all_rows.append(metrics)

            for offset, method in enumerate(METHODS):
                normalized = method.strip().lower()
                if normalized == "dr_slg_cache":
                    continue
                plan = build_baseline_plan(problem, method, seed=42 + offset)
                m = evaluator.compute_robustness_cost(plan)
                m["epsilon"] = eps
                m["method"] = method
                m["scenario"] = sc.name
                m["wc_robustness_cost_score"] = _worst_case_score(problem, evaluator, plan)
                all_rows.append(m)

    out = OUTPUT_DIR / "exp4_epsilon.csv"
    fields = ["epsilon", "scenario", "method", "robustness_cost_score",
              "wc_robustness_cost_score", "robustness", "cost", "tradeoff_score",
              "layer_ready_ratio", "guard_coverage_ratio",
              "critical_ready_ratio", "recoverable_ratio"]
    _write_csv(all_rows, out, fields)
    return all_rows


# ── Experiment 5: Scale Sensitivity ───────────────────────────────────────

def run_exp5_scale(dataset_root: Path):
    LOGGER.info("=== Experiment 5: Scale Sensitivity ===")
    balanced = [s for s in build_scenarios("full") if s.name == "balanced"][0]
    all_rows = []

    for n_nodes in NODE_COUNTS:
        LOGGER.info("  Scale: %d nodes", n_nodes)
        try:
            scene = _build_scene(dataset_root, num_servers=n_nodes, num_services=STD_SERVICES)
            problem = build_problem_from_scene(scene, balanced, seed=42, guard_ratio=0.20)
            rows = evaluate_methods(problem, METHODS, seed=42, dr_solver_kwargs=DR_SOLVER_KWARGS)
            for r in rows:
                r["sweep"] = "nodes"
                r["sweep_value"] = n_nodes
                r["scenario"] = "balanced"
            all_rows.extend(rows)
        except Exception as e:
            LOGGER.warning("  Skipped %d nodes: %s", n_nodes, e)

    for n_svc in SERVICE_COUNTS:
        LOGGER.info("  Scale: %d services", n_svc)
        try:
            scene = _build_scene(dataset_root, num_servers=STD_NODES, num_services=n_svc)
            problem = build_problem_from_scene(scene, balanced, seed=42, guard_ratio=0.20)
            rows = evaluate_methods(problem, METHODS, seed=42, dr_solver_kwargs=DR_SOLVER_KWARGS)
            for r in rows:
                r["sweep"] = "services"
                r["sweep_value"] = n_svc
                r["scenario"] = "balanced"
            all_rows.extend(rows)
        except Exception as e:
            LOGGER.warning("  Skipped %d services: %s", n_svc, e)

    out = OUTPUT_DIR / "exp5_scale.csv"
    fields = ["sweep", "sweep_value", "method", "robustness_cost_score", "robustness",
              "cost", "layer_ready_ratio", "guard_coverage_ratio", "critical_ready_ratio",
              "recoverable_ratio"]
    _write_csv(all_rows, out, fields)
    return all_rows


# ── Experiment 6: Pareto Front ────────────────────────────────────────────

def run_exp6_pareto(dataset_root: Path):
    LOGGER.info("=== Experiment 6: Pareto Front (Lambda Sweep) ===")
    scene = _build_scene(dataset_root)
    balanced = [s for s in build_scenarios("full") if s.name == "balanced"][0]
    problem = build_problem_from_scene(scene, balanced, seed=42, guard_ratio=0.20)
    all_rows = evaluate_pareto_sweep(
        problem, METHODS, LAMBDA_VALUES, seed=42, dr_solver_kwargs=DR_SOLVER_KWARGS,
    )
    for r in all_rows:
        r["scenario"] = "balanced"
    out = OUTPUT_DIR / "exp6_pareto.csv"
    fields = ["lambda", "method", "robustness", "cost", "tradeoff_score",
              "robustness_cost_score", "layer_ready_ratio", "guard_coverage_ratio",
              "critical_ready_ratio", "recoverable_ratio"]
    _write_csv(all_rows, out, fields)
    return all_rows


# ── Experiment 7: Ablation Study (DR-SLG variants) ────────────────────────

ABLATION_VARIANTS = {
    "DR-SLG-Full": dict(use_dr=True, epsilon=0.3, num_scenarios=5, skip_follower=False, skip_csg=False, disable_sharing_amp=False),
    "DR-SLG-NoDRO": dict(use_dr=True, epsilon=0.0, num_scenarios=5, skip_follower=False, skip_csg=False, disable_sharing_amp=False),
    "DR-SLG-NoARR": dict(use_dr=True, epsilon=0.3, num_scenarios=5, skip_follower=False, skip_csg=False, disable_sharing_amp=False, disable_adaptive_epsilon=True),
    "DR-SLG-NoCounterProposal": dict(use_dr=True, epsilon=0.3, num_scenarios=5, skip_follower=False, skip_csg=False, disable_sharing_amp=False, disable_counter_proposal=True),
    "DR-SLG-NoFollower": dict(use_dr=True, epsilon=0.3, num_scenarios=5, skip_follower=True, skip_csg=False, disable_sharing_amp=False),
    "DR-SLG-NoSharing": dict(use_dr=True, epsilon=0.3, num_scenarios=5, skip_follower=False, skip_csg=False, disable_sharing_amp=True),
    "DR-SLG-SinglePass": dict(use_dr=True, epsilon=0.3, num_scenarios=5, skip_follower=False, skip_csg=False, disable_sharing_amp=False, max_outer_iterations=1),
    "DR-SLG-NoSelfishEdge": dict(use_dr=True, epsilon=0.3, num_scenarios=5, skip_follower=False, skip_csg=False, disable_sharing_amp=False, follower_alpha=0.0),
}


def run_exp7_ablation(dataset_root: Path):
    LOGGER.info("=== Experiment 7: Ablation Study (DR-SLG) ===")
    scene = _build_scene(dataset_root)
    scenarios = build_scenarios("full")
    all_rows = []
    for sc in scenarios:
        problem = build_problem_from_scene(scene, sc, seed=42, guard_ratio=0.20)
        evaluator = AnalyticRobustnessEvaluator(problem)
        for variant_name, flags in ABLATION_VARIANTS.items():
            merged_kwargs = {**DR_SOLVER_KWARGS, **flags}
            solver = StackelbergCacheSolver(
                problem, seed=42, **merged_kwargs,
            )
            plan = solver.solve()
            metrics = evaluator.compute_robustness_cost(plan)
            metrics["scenario"] = sc.name
            metrics["method"] = variant_name
            metrics["wc_robustness_cost_score"] = _worst_case_score(
                problem, evaluator, plan, epsilon=0.3,
            )
            all_rows.append(metrics)
    out = OUTPUT_DIR / "exp7_ablation.csv"
    fields = ["scenario", "method", "robustness_cost_score", "wc_robustness_cost_score",
              "robustness", "cost", "tradeoff_score", "layer_ready_ratio",
              "guard_coverage_ratio", "critical_ready_ratio", "recoverable_ratio",
              "reconfiguration_cost", "expected_recovery_cost"]
    _write_csv(all_rows, out, fields)
    return all_rows


# ── Experiment 8: Distribution-Shift Robustness ──────────────────────────

SHIFT_VARIANTS = {
    "DR-SLG-Full": dict(use_dr=True, epsilon=0.3, num_scenarios=5),
    "DR-SLG-NoDRO": dict(use_dr=True, epsilon=0.0, num_scenarios=5),
}

SHIFT_EPSILONS = [0.6, 0.9, 1.2]
RECOVERY_VALIDATION_TRIALS = 3000


def summarize_distribution_shift_rows(raw_rows: List[Dict]) -> List[Dict]:
    """Aggregate explicit OOD shift rows into mean/worst summaries.

    Expected raw row keys:
      - scenario
      - method
      - shift_level
      - shift_family
      - id_score
      - ood_score
    """
    grouped: Dict[Tuple[str, str, float], Dict[str, object]] = {}
    for row in raw_rows:
        scenario = str(row["scenario"])
        method = str(row["method"])
        shift_level = round(float(row["shift_level"]), 3)
        key = (scenario, method, shift_level)
        bucket = grouped.setdefault(
            key,
            {
                "scenario": scenario,
                "method": method,
                "shift_level": shift_level,
                "id_scores": [],
                "ood_scores": [],
            },
        )
        bucket["id_scores"].append(float(row["id_score"]))
        bucket["ood_scores"].append(float(row["ood_score"]))

    summary_rows: List[Dict] = []
    for scenario, method, shift_level in sorted(grouped.keys()):
        bucket = grouped[(scenario, method, shift_level)]
        id_scores = bucket["id_scores"]
        ood_scores = bucket["ood_scores"]
        id_score = sum(id_scores) / len(id_scores) if id_scores else 0.0
        ood_mean = sum(ood_scores) / len(ood_scores) if ood_scores else 0.0
        ood_worst = min(ood_scores) if ood_scores else 0.0
        if abs(id_score) > 1e-9:
            mean_deg = (ood_mean - id_score) / abs(id_score) * 100.0
            worst_deg = (ood_worst - id_score) / abs(id_score) * 100.0
        else:
            mean_deg = 0.0
            worst_deg = 0.0
        summary_rows.append(
            {
                "scenario": scenario,
                "method": method,
                "shift_level": round(shift_level, 3),
                "id_score": round(id_score, 3),
                "ood_mean_score": round(ood_mean, 3),
                "ood_worst_score": round(ood_worst, 3),
                "ood_mean_deg_pct": round(mean_deg, 1),
                "ood_worst_deg_pct": round(worst_deg, 1),
            }
        )
    return summary_rows


def run_exp8_distribution_shift(dataset_root: Path):
    """Evaluate DR-SLG-Full vs NoDRO under explicit OOD fault distributions."""
    LOGGER.info("=== Experiment 8: Distribution-Shift Robustness ===")
    scene = _build_scene(dataset_root)
    scenarios = build_scenarios("full")
    raw_rows = []

    for sc in scenarios:
        problem = build_problem_from_scene(scene, sc, seed=42, guard_ratio=0.20)
        evaluator = AnalyticRobustnessEvaluator(problem)

        plans: Dict[str, object] = {}
        id_scores: Dict[str, float] = {}

        for variant_name, flags in SHIFT_VARIANTS.items():
            merged = {**DR_SOLVER_KWARGS, **flags}
            solver = StackelbergCacheSolver(problem, seed=42, **merged)
            plan = solver.solve()
            plans[variant_name] = plan
            id_scores[variant_name] = evaluator.evaluate_plan(plan).get(
                "robustness_cost_score", 0.0
            )

        for variant_name, plan in plans.items():
            id_val = id_scores[variant_name]
            for shift_level in SHIFT_EPSILONS:
                shift_generator = DRScenarioGenerator(problem, epsilon=shift_level)
                shift_scenarios = [
                    ds for ds in shift_generator.generate()
                    if ds.name != "omega_0_nominal"
                ]
                for ds in shift_scenarios:
                    ood_score = evaluator.score_under_q(plan, ds.failure_probs)
                    degradation = (
                        (ood_score - id_val) / abs(id_val) * 100
                        if abs(id_val) > 1e-9
                        else 0.0
                    )
                    raw_rows.append(
                        {
                            "scenario": sc.name,
                            "method": variant_name,
                            "shift_level": shift_level,
                            "shift_family": ds.name,
                            "id_score": round(id_val, 3),
                            "ood_score": round(ood_score, 3),
                            "ood_deg_pct": round(degradation, 1),
                        }
                    )
                LOGGER.info(
                    "  %s / %s @ shift=%.1f: id=%.3f  ood_mean=%.3f  ood_worst=%.3f",
                    sc.name,
                    variant_name,
                    shift_level,
                    id_val,
                    np.mean(
                        [
                            float(r["ood_score"])
                            for r in raw_rows
                            if r["scenario"] == sc.name
                            and r["method"] == variant_name
                            and abs(float(r["shift_level"]) - shift_level) < 1e-9
                        ]
                    ),
                    min(
                        float(r["ood_score"])
                        for r in raw_rows
                        if r["scenario"] == sc.name
                        and r["method"] == variant_name
                        and abs(float(r["shift_level"]) - shift_level) < 1e-9
                    ),
                )

    summary_rows = summarize_distribution_shift_rows(raw_rows)

    raw_out = OUTPUT_DIR / "exp8_distribution_shift_raw.csv"
    raw_fields = [
        "scenario",
        "method",
        "shift_level",
        "shift_family",
        "id_score",
        "ood_score",
        "ood_deg_pct",
    ]
    _write_csv(raw_rows, raw_out, raw_fields)

    summary_out = OUTPUT_DIR / "exp8_distribution_shift_summary.csv"
    summary_fields = [
        "scenario",
        "method",
        "shift_level",
        "id_score",
        "ood_mean_score",
        "ood_worst_score",
        "ood_mean_deg_pct",
        "ood_worst_deg_pct",
    ]
    _write_csv(summary_rows, summary_out, summary_fields)
    return summary_rows


# ── Experiment 9: Lightweight Fault-Injection Recovery Validation ────────

def run_exp9_recovery_injection(dataset_root: Path):
    LOGGER.info("=== Experiment 9: Lightweight Fault-Injection Recovery Validation ===")
    scene = _build_scene(dataset_root)
    scenarios = build_scenarios("full")
    all_rows = []

    for sc in scenarios:
        LOGGER.info("  Recovery validation scenario: %s", sc.name)
        problem = build_problem_from_scene(scene, sc, seed=42, guard_ratio=0.20)
        evaluator = AnalyticRobustnessEvaluator(problem)
        pairs = evaluate_methods_with_plans(problem, METHODS, seed=42, dr_solver_kwargs=DR_SOLVER_KWARGS)
        for plan, metrics in pairs:
            sampled = evaluator.sample_single_node_failures(
                plan, trials=RECOVERY_VALIDATION_TRIALS, seed=42,
            )
            row = {
                "scenario": sc.name,
                "method": metrics["method"],
                "trials": RECOVERY_VALIDATION_TRIALS,
                "recoverable_ratio": metrics["recoverable_ratio"],
                "layer_ready_ratio": metrics["layer_ready_ratio"],
                "cloud_assisted_recovery_ratio": metrics["cloud_assisted_recovery_ratio"],
                "guard_coverage_ratio": metrics["guard_coverage_ratio"],
                "expected_recovery_cost": metrics["expected_recovery_cost"],
            }
            row.update(sampled)
            all_rows.append(row)
            LOGGER.info(
                "    %s: success=%.3f fast=%.3f cloud=%.3f cost=%.1fMB",
                metrics["method"],
                sampled["sampled_success_rate"],
                sampled["sampled_fast_recovery_rate"],
                sampled["sampled_cloud_assist_rate"],
                sampled["sampled_mean_recovery_cost_mb"],
            )

    out = OUTPUT_DIR / "exp9_recovery_injection.csv"
    fields = [
        "scenario", "method", "trials",
        "recoverable_ratio", "layer_ready_ratio",
        "cloud_assisted_recovery_ratio", "guard_coverage_ratio",
        "expected_recovery_cost",
        "sampled_success_rate", "sampled_fast_recovery_rate",
        "sampled_guard_recovery_rate", "sampled_cloud_assist_rate",
        "sampled_unrecoverable_rate", "sampled_critical_success_rate",
        "sampled_mean_recovery_cost_bytes", "sampled_mean_recovery_cost_mb",
        "sampled_avg_affected_services",
    ]
    _write_csv(all_rows, out, fields)
    return all_rows


# ── Main ──────────────────────────────────────────────────────────────────

EXPERIMENT_MAP = {
    1: ("Main Comparison", run_exp1_main),
    2: ("Multi-Seed Stability", run_exp2_multiseed),
    3: ("Convergence Analysis", run_exp3_convergence),
    4: ("Epsilon Sensitivity", run_exp4_epsilon_sensitivity),
    5: ("Scale Sensitivity", run_exp5_scale),
    6: ("Pareto Front", run_exp6_pareto),
    7: ("Ablation Study", run_exp7_ablation),
    8: ("Distribution-Shift Robustness", run_exp8_distribution_shift),
    9: ("Recovery Injection Validation", run_exp9_recovery_injection),
}


def main():
    parser = argparse.ArgumentParser(description="Run Ch5 full experiment matrix")
    parser.add_argument(
        "--experiments", nargs="*", type=int, default=list(EXPERIMENT_MAP.keys()),
        help="Which experiments to run (1-9). Default: all.",
    )
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    dataset_root = _find_dataset_root()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for exp_id in sorted(args.experiments):
        if exp_id not in EXPERIMENT_MAP:
            LOGGER.warning("Unknown experiment ID: %d", exp_id)
            continue
        name, func = EXPERIMENT_MAP[exp_id]
        LOGGER.info("Starting Experiment %d: %s", exp_id, name)
        exp_t0 = time.time()
        func(dataset_root)
        LOGGER.info("Experiment %d done in %.1fs", exp_id, time.time() - exp_t0)

    LOGGER.info("All experiments completed in %.1fs", time.time() - t0)
    print(f"\nAll results saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
