"""Unified experiment runner for Chapter 3 thesis.

Usage:
    python -m ch3.eval.thesis_experiments --experiment exp1   # workload comparison
    python -m ch3.eval.thesis_experiments --experiment exp2   # scale comparison
    python -m ch3.eval.thesis_experiments --experiment exp3   # ablation study
    python -m ch3.eval.thesis_experiments --experiment exp4   # training curves
    python -m ch3.eval.thesis_experiments --experiment all    # everything
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from ch3.algorithms import (
    Chapter3GNNDRLPaperPlacementAlgorithm,
    Chapter3RSDQLPaperPlacementAlgorithm,
    Chapter3TSGATDQLPlacementAlgorithm,
    build_algorithm_suite,
)
from ch3.configs import (
    Chapter3EvaluationConfig,
    Chapter3GNNDRLPaperConfig,
    Chapter3RSDQLPaperConfig,
    Chapter3TSGATDQLConfig,
)
from ch3.eval.evaluator import Chapter3PlacementEvaluator

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_SEEDS = (142, 143, 144, 145, 146)


def _find_best_checkpoint(model_dir: Path) -> Path | None:
    if not model_dir.exists():
        return None
    runs = sorted(model_dir.iterdir())
    if not runs:
        return None
    best = runs[-1] / "best.pt"
    return best if best.exists() else (runs[-1] / "last.pt" if (runs[-1] / "last.pt").exists() else None)


def _print_table(rows: list[dict], title: str = "") -> None:
    if title:
        print(f"\n  {title}")
    print(f"  {'Algo':<22s} {'Succ':>7s} {'SLA':>5s} {'Resp':>8s} {'SecObj':>7s} {'ImgCost':>9s} {'ResCost':>9s} {'RtObj':>10s}")
    print(f"  {'-'*85}")
    for r in rows:
        print(f"  {r.get('algorithm','?'):<22s} {r.get('success_rate',0):7.4f} {r.get('success_sla_feasible',0):5.2f} "
              f"{r.get('avg_response_time_ms',0):8.1f} {r.get('secondary_objective_score',0):7.4f} "
              f"{r.get('image_pull_cost',0):9.1f} {r.get('resource_cost',0):9.1f} {r.get('runtime_objective',0):10.1f}")


def _build_eval_algorithms(
    cfg: Chapter3EvaluationConfig,
    *,
    tsgatdql_path: Path | None = None,
    rsdql_path: Path | None = None,
    gnndrl_path: Path | None = None,
) -> dict[str, object]:
    suite = build_algorithm_suite(seed=cfg.seed)
    algos: dict[str, object] = {n: suite[n] for n in ("random", "greedy", "genetic", "simulated_annealing")}
    kw = dict(
        dataset_root=cfg.dataset_root, num_edge_servers=cfg.num_edge_servers,
        num_users=cfg.num_users, num_services=cfg.num_services,
        workload_profile=cfg.workload_profile, edge_connection_density=cfg.edge_connection_density,
        cache_capacity_ratio=cfg.cache_capacity_ratio, edge_host_bounds=cfg.edge_host_bounds,
        base_wired_delay_ms=cfg.base_wired_delay_ms, distance_delay_scale=cfg.distance_delay_scale,
        base_bandwidth_mbps=cfg.base_bandwidth_mbps, distance_bandwidth_scale=cfg.distance_bandwidth_scale,
    )
    if tsgatdql_path and tsgatdql_path.exists():
        algos["ts_gat_dql"] = Chapter3TSGATDQLPlacementAlgorithm(
            config=Chapter3TSGATDQLConfig(**kw), model_path=tsgatdql_path)
    if rsdql_path and rsdql_path.exists():
        algos["rsdql_paper"] = Chapter3RSDQLPaperPlacementAlgorithm(
            config=Chapter3RSDQLPaperConfig(**kw), model_path=rsdql_path)
    if gnndrl_path and gnndrl_path.exists():
        algos["gnndrl_paper"] = Chapter3GNNDRLPaperPlacementAlgorithm(
            config=Chapter3GNNDRLPaperConfig(**kw), model_path=gnndrl_path)
    return algos


def run_exp1_workload(out_dir: Path) -> dict:
    """Experiment 1: 7 algorithms x 3 workload profiles (unified standard model for TS-GAT-DQL)."""
    print(f"\n{'='*100}")
    print("  EXPERIMENT 1: Workload Comparison (light / standard / heavy)")
    print(f"{'='*100}")
    model_base = REPO_ROOT / "models" / "ch3"
    tsgatdql_pt = _find_best_checkpoint(model_base / "ts_gat_dql_standard")
    rsdql_pt = _find_best_checkpoint(model_base / "rsdql_paper")
    gnndrl_pt = _find_best_checkpoint(model_base / "gnndrl_paper")
    results = {}
    for profile in ("light", "standard", "heavy"):
        cfg = Chapter3EvaluationConfig(
            dataset_root=REPO_ROOT / "data", episodes=len(EVAL_SEEDS), algorithms=tuple(),
            scene_seeds=EVAL_SEEDS, workload_profile=profile, output_dir=out_dir / profile)
        algos = _build_eval_algorithms(cfg, tsgatdql_path=tsgatdql_pt, rsdql_path=rsdql_pt, gnndrl_path=gnndrl_pt)
        rows = Chapter3PlacementEvaluator(config=cfg).evaluate(algorithms=algos)
        results[profile] = rows
        _print_table(rows, title=f"{profile.upper()} workload")
    (out_dir / "all_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results


def run_exp2_scale(out_dir: Path) -> dict:
    """Experiment 2: 7 algorithms x 3 scene scales (all standard workload)."""
    print(f"\n{'='*100}")
    print("  EXPERIMENT 2: Scale Comparison (small / medium / large)")
    print(f"{'='*100}")
    model_base = REPO_ROOT / "models" / "ch3"
    scales = {
        "small":  {"num_edge_servers": 15, "num_users": 150, "num_services": 8},
        "medium": {"num_edge_servers": 28, "num_users": 280, "num_services": 12},
        "large":  {"num_edge_servers": 50, "num_users": 500, "num_services": 12},
    }
    results = {}
    for scale_name, scale_params in scales.items():
        tsgatdql_pt = _find_best_checkpoint(model_base / f"ts_gat_dql_{scale_name}")
        if tsgatdql_pt is None or scale_name in ("small", "medium"):
            std_pt = _find_best_checkpoint(model_base / "ts_gat_dql_standard")
            if std_pt is not None:
                tsgatdql_pt = std_pt
        rsdql_pt = _find_best_checkpoint(model_base / f"rsdql_paper_{scale_name}")
        if rsdql_pt is None:
            rsdql_pt = _find_best_checkpoint(model_base / "rsdql_paper")
        gnndrl_pt = _find_best_checkpoint(model_base / f"gnndrl_paper_{scale_name}")
        if gnndrl_pt is None:
            gnndrl_pt = _find_best_checkpoint(model_base / "gnndrl_paper")
        cfg = Chapter3EvaluationConfig(
            dataset_root=REPO_ROOT / "data", episodes=len(EVAL_SEEDS), algorithms=tuple(),
            scene_seeds=EVAL_SEEDS, workload_profile="standard", output_dir=out_dir / scale_name,
            **scale_params)
        algos = _build_eval_algorithms(cfg, tsgatdql_path=tsgatdql_pt, rsdql_path=rsdql_pt, gnndrl_path=gnndrl_pt)
        rows = Chapter3PlacementEvaluator(config=cfg).evaluate(algorithms=algos)
        results[scale_name] = rows
        _print_table(rows, title=f"{scale_name.upper()} scale ({scale_params})")
    (out_dir / "all_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results


def run_exp3_ablation(out_dir: Path) -> dict:
    """Experiment 3: Ablation study on TS-GAT-DQL components (standard workload, medium scale)."""
    print(f"\n{'='*100}")
    print("  EXPERIMENT 3: Ablation Study")
    print(f"{'='*100}")
    model_base = REPO_ROOT / "models" / "ch3"
    variants = {
        "full":       _find_best_checkpoint(model_base / "ts_gat_dql_standard"),
        "no_layer":   _find_best_checkpoint(model_base / "ablation_no_layer"),
        "no_dueling": _find_best_checkpoint(model_base / "ablation_no_dueling"),
        "no_double":  _find_best_checkpoint(model_base / "ablation_no_double"),
        "no_phase1":  _find_best_checkpoint(model_base / "ablation_fixed_count"),
        "no_unified": _find_best_checkpoint(model_base / "ablation_no_unified"),
    }
    results = {}
    for variant_name, model_path in variants.items():
        if model_path is None or not model_path.exists():
            print(f"  [SKIP] {variant_name}: no model found")
            continue
        ablation_flags = {}
        if variant_name == "no_layer":
            ablation_flags["disable_layer_features"] = True
        elif variant_name == "no_dueling":
            ablation_flags["disable_dueling"] = True
        elif variant_name == "no_double":
            ablation_flags["disable_double_dqn"] = True
        elif variant_name == "no_phase1":
            ablation_flags["fixed_instance_count_ablation"] = True
        elif variant_name == "no_unified":
            ablation_flags["disable_unified_reward"] = True
        cfg = Chapter3EvaluationConfig(
            dataset_root=REPO_ROOT / "data", episodes=len(EVAL_SEEDS), algorithms=tuple(),
            scene_seeds=EVAL_SEEDS, workload_profile="standard", output_dir=out_dir / variant_name)
        tsgatdql_config = Chapter3TSGATDQLConfig(
            dataset_root=cfg.dataset_root, num_edge_servers=cfg.num_edge_servers,
            num_users=cfg.num_users, num_services=cfg.num_services,
            workload_profile=cfg.workload_profile, edge_connection_density=cfg.edge_connection_density,
            cache_capacity_ratio=cfg.cache_capacity_ratio, edge_host_bounds=cfg.edge_host_bounds,
            base_wired_delay_ms=cfg.base_wired_delay_ms, distance_delay_scale=cfg.distance_delay_scale,
            base_bandwidth_mbps=cfg.base_bandwidth_mbps, distance_bandwidth_scale=cfg.distance_bandwidth_scale,
            **ablation_flags)
        algos = {"ts_gat_dql": Chapter3TSGATDQLPlacementAlgorithm(config=tsgatdql_config, model_path=model_path)}
        rows = Chapter3PlacementEvaluator(config=cfg).evaluate(algorithms=algos)
        results[variant_name] = rows
        _print_table(rows, title=f"Ablation: {variant_name}")
    (out_dir / "all_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    return results


def run_exp4_training_curves(out_dir: Path) -> dict:
    """Experiment 4: Collect training convergence data from model runs."""
    print(f"\n{'='*100}")
    print("  EXPERIMENT 4: Training Convergence Analysis")
    print(f"{'='*100}")
    model_base = REPO_ROOT / "models" / "ch3"
    sources = {
        "ts_gat_dql_standard": model_base / "ts_gat_dql_standard",
        "ts_gat_dql_heavy": model_base / "ts_gat_dql_heavy",
        "ts_gat_dql_light": model_base / "ts_gat_dql_light",
    }
    curves = {}
    for name, model_dir in sources.items():
        if not model_dir.exists():
            continue
        runs = sorted(model_dir.iterdir())
        if not runs:
            continue
        latest = runs[-1]
        summary_path = latest / "summary.json"
        if not summary_path.exists():
            continue
        s = json.loads(summary_path.read_text(encoding="utf-8"))
        rows = s.get("training_rows", [])
        eval_rows = s.get("eval_history_rows", [])
        curves[name] = {
            "episodes": [r["episode"] for r in rows],
            "reward": [r.get("episode_reward", 0) for r in rows],
            "instance_loss": [r.get("instance_loss", 0) for r in rows],
            "node_loss": [r.get("node_loss", 0) for r in rows],
            "success_rate": [r.get("success_rate", 0) for r in rows],
            "epsilon": [r.get("epsilon", 0) for r in rows],
            "phase1_actions": [r.get("phase1_actions", []) for r in rows],
            "runtime_objective": [r.get("runtime_objective", 0) for r in rows],
            "resource_cost": [r.get("resource_cost", 0) for r in rows],
            "eval_episodes": [r.get("episode", 0) for r in eval_rows],
            "eval_runtime_objective": [r.get("eval_runtime_objective", 0) for r in eval_rows],
            "eval_success_rate": [r.get("eval_success_rate", 0) for r in eval_rows],
        }
        print(f"  {name}: {len(rows)} training episodes, {len(eval_rows)} eval checkpoints")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "convergence_data.json").write_text(json.dumps(curves, indent=2), encoding="utf-8")
    print(f"  Saved to: {out_dir / 'convergence_data.json'}")
    return curves


def main():
    parser = argparse.ArgumentParser(description="Chapter 3 thesis experiments")
    parser.add_argument("--experiment", type=str, default="all", choices=["exp1", "exp2", "exp3", "exp4", "all"])
    args = parser.parse_args()

    base_out = REPO_ROOT / "results" / "ch3" / "thesis_experiments"
    experiments = {
        "exp1": ("exp1_workload_comparison", run_exp1_workload),
        "exp2": ("exp2_scale_comparison", run_exp2_scale),
        "exp3": ("exp3_ablation", run_exp3_ablation),
        "exp4": ("exp4_training_curves", run_exp4_training_curves),
    }
    to_run = list(experiments.keys()) if args.experiment == "all" else [args.experiment]
    for exp_id in to_run:
        dirname, func = experiments[exp_id]
        out_dir = base_out / dirname
        out_dir.mkdir(parents=True, exist_ok=True)
        func(out_dir)
    print(f"\nAll results saved under: {base_out}")


if __name__ == "__main__":
    main()
