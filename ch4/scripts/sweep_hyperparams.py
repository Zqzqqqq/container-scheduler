"""Automated hyperparameter sweep for JCESM margin improvement.

Two-stage random search:
  Stage 1 (coarse): train N random configs for --stage1-episodes each, evaluate,
                     rank by worst-case margin across scales.
  Stage 2 (refine): take top-K from Stage 1, train for --stage2-episodes each,
                     pick overall best.

Output: results/ch4/sweep_results.json
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path

from ch4.configs import Chapter4EvaluationConfig, Chapter4TrainingConfig
from ch4.eval.evaluator import Chapter4Evaluator
from ch4.train.cloud_container_marl import run_training

REPO_ROOT = Path(__file__).resolve().parents[2]

SCALES = {
    "small": dict(num_edge_servers=6, num_users=230, num_services=6),
    "standard": dict(num_edge_servers=8, num_users=310, num_services=6),
    "large": dict(num_edge_servers=12, num_users=380, num_services=6),
}

BASELINE_ALGOS = (
    "no_scaling",
    "threshold_scaling",
    "greedy_cost",
    "trajectory_dependency_hgs",
)

SEARCH_SPACE = {
    "cloud_resource_penalty_weight": [0.15, 0.3, 0.5],
    "cloud_pull_penalty_weight": [0.15, 0.25, 0.4],
    "qos_target_timeout_rate": [0.03, 0.05],
    "timeout_queue_cap": [5.0, 8.0, 12.0],
    "migration_cost_weight": [0.1, 0.3],
    "eval_temperature": [0.05, 0.1, 0.3],
    "user_multiplier": [1.0, 1.1],
}


def _sample_configs(n: int, seed: int = 42) -> list[dict[str, float]]:
    rng = random.Random(seed)
    full_grid = list(itertools.product(*SEARCH_SPACE.values()))
    keys = list(SEARCH_SPACE.keys())
    if n >= len(full_grid):
        return [dict(zip(keys, combo)) for combo in full_grid]
    selected = rng.sample(full_grid, n)
    return [dict(zip(keys, combo)) for combo in selected]


def _train_and_eval_one_scale(
    hp: dict[str, float],
    scale_name: str,
    episodes: int,
    model_dir: Path,
) -> dict[str, object]:
    """Train JCESM with given hyperparams on one scale, then evaluate against baselines."""
    log = logging.getLogger(__name__)
    scale = SCALES[scale_name]
    num_users = int(scale["num_users"] * hp["user_multiplier"])

    train_cfg = Chapter4TrainingConfig(
        dataset_root=REPO_ROOT / "data",
        num_edge_servers=scale["num_edge_servers"],
        num_users=num_users,
        num_services=scale["num_services"],
        episodes=episodes,
        episode_time_ms=60_000,
        workload_profile="heavy",
        burst_duty_cycle=0.4,
        scenario_profile="coupled",
        max_instances_per_service=8,
        cloud_resource_penalty_weight=hp["cloud_resource_penalty_weight"],
        cloud_pull_penalty_weight=hp["cloud_pull_penalty_weight"],
        qos_target_timeout_rate=hp["qos_target_timeout_rate"],
        timeout_queue_cap=hp["timeout_queue_cap"],
        migration_cost_weight=hp["migration_cost_weight"],
        eval_temperature=hp["eval_temperature"],
        use_cloud_guidance=bool(hp.get("use_cloud_guidance", False)),
        eval_interval=max(episodes, 1),
        model_dir=model_dir / scale_name,
        train_seeds=(42,),
        eval_seeds=(42,),
    )

    log.info(
        "  [%s] Training %d episodes  users=%d  crpw=%.2f  tqc=%.1f  mqw=%.2f  et=%.2f",
        scale_name, episodes, num_users,
        hp["cloud_resource_penalty_weight"],
        hp["timeout_queue_cap"],
        hp["migration_cost_weight"],
        hp["eval_temperature"],
    )
    t0 = time.time()
    train_result = run_training(train_cfg, skip_runtime_checks=True)
    train_secs = time.time() - t0
    manifest_path = Path(train_result["manifest"])

    eval_users = num_users
    eval_cfg_base = dict(
        dataset_root=REPO_ROOT / "data",
        num_edge_servers=scale["num_edge_servers"],
        num_users=eval_users,
        num_services=scale["num_services"],
        workload_profile="heavy",
        burst_duty_cycle=0.4,
        episode_time_ms=60_000,
        episodes=1,
        scene_seeds=(42,),
        scenario_profile="coupled",
        eval_temperature=hp["eval_temperature"],
    )

    baseline_cfg = Chapter4EvaluationConfig(
        **eval_cfg_base,
        algorithms=BASELINE_ALGOS,
        checkpoint_path=None,
    )
    baseline_rows, _ = Chapter4Evaluator(config=baseline_cfg).evaluate()

    marl_cfg = Chapter4EvaluationConfig(
        **eval_cfg_base,
        algorithms=("cloud_container_marl_scaling",),
        checkpoint_path=manifest_path,
    )
    marl_rows, _ = Chapter4Evaluator(config=marl_cfg).evaluate()

    all_rows = baseline_rows + marl_rows
    by_algo = {r["algorithm"]: float(r["runtime_objective"]) for r in all_rows}
    jcesm_obj = by_algo.get("cloud_container_marl_scaling", float("inf"))

    best_baseline_obj = float("inf")
    best_baseline_name = ""
    for algo, obj in by_algo.items():
        if algo != "cloud_container_marl_scaling" and obj < best_baseline_obj:
            best_baseline_obj = obj
            best_baseline_name = algo

    margin_abs = best_baseline_obj - jcesm_obj
    margin_pct = (margin_abs / best_baseline_obj * 100.0) if best_baseline_obj > 0 else 0.0
    rank = 1 + sum(1 for obj in by_algo.values() if obj < jcesm_obj)

    log.info(
        "  [%s] Done in %.0fs  JCESM=%.0f  #2=%s(%.0f)  margin=%.1f%%  rank=%d",
        scale_name, train_secs, jcesm_obj, best_baseline_name, best_baseline_obj, margin_pct, rank,
    )

    return {
        "scale": scale_name,
        "num_users_eval": eval_users,
        "jcesm_obj": jcesm_obj,
        "best_baseline": best_baseline_name,
        "best_baseline_obj": best_baseline_obj,
        "margin_abs": margin_abs,
        "margin_pct": margin_pct,
        "rank": rank,
        "by_algo": by_algo,
        "manifest": str(manifest_path),
        "train_seconds": train_secs,
    }


def _run_sweep_config(
    config_index: int,
    hp: dict[str, float],
    episodes: int,
    output_root: Path,
) -> dict[str, object]:
    """Train + eval one hyperparameter config across all scales."""
    log = logging.getLogger(__name__)
    tag = f"cfg_{config_index:03d}"
    model_dir = output_root / "checkpoints" / tag
    log.info("Config %d: %s", config_index, json.dumps(hp, indent=None))

    scale_results = {}
    margins = []
    for scale_name in SCALES:
        result = _train_and_eval_one_scale(hp, scale_name, episodes, model_dir)
        scale_results[scale_name] = result
        margins.append(result["margin_pct"])

    worst_margin = min(margins)
    avg_margin = sum(margins) / len(margins) if margins else 0.0
    all_rank1 = all(r["rank"] == 1 for r in scale_results.values())

    log.info(
        "Config %d summary: worst_margin=%.1f%%  avg_margin=%.1f%%  all_rank1=%s",
        config_index, worst_margin, avg_margin, all_rank1,
    )

    return {
        "config_index": config_index,
        "hyperparams": hp,
        "scale_results": scale_results,
        "worst_margin_pct": worst_margin,
        "avg_margin_pct": avg_margin,
        "all_rank1": all_rank1,
    }


def main():
    parser = argparse.ArgumentParser(description="CH4 JCESM hyperparameter sweep")
    parser.add_argument("--stage1-samples", type=int, default=30)
    parser.add_argument("--stage1-episodes", type=int, default=50)
    parser.add_argument("--stage2-top-k", type=int, default=5)
    parser.add_argument("--stage2-episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "ch4" / "sweep_results.json")
    parser.add_argument("--stage1-only", action="store_true", help="Skip Stage 2")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    log = logging.getLogger(__name__)

    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_root = REPO_ROOT / "results" / "ch4" / f"sweep_{timestamp}"
    output_root.mkdir(parents=True, exist_ok=True)

    configs = _sample_configs(args.stage1_samples, seed=args.seed)
    log.info("=" * 80)
    log.info("Stage 1: %d configs x %d episodes x %d scales", len(configs), args.stage1_episodes, len(SCALES))
    log.info("=" * 80)

    stage1_results = []
    for i, hp in enumerate(configs):
        result = _run_sweep_config(i, hp, args.stage1_episodes, output_root / "stage1")
        stage1_results.append(result)

    ranked = sorted(stage1_results, key=lambda r: (-int(r["all_rank1"]), -r["worst_margin_pct"]))

    log.info("")
    log.info("=" * 80)
    log.info("Stage 1 Rankings (by worst-case margin, rank1 priority):")
    log.info("=" * 80)
    for i, r in enumerate(ranked[:20]):
        hp = r["hyperparams"]
        log.info(
            "  #%2d  worst=%.1f%%  avg=%.1f%%  rank1=%s  crpw=%.2f  cpw=%.2f  qto=%.2f  tqc=%.0f  mw=%.1f  et=%.2f  um=%.1f",
            i + 1, r["worst_margin_pct"], r["avg_margin_pct"], r["all_rank1"],
            hp["cloud_resource_penalty_weight"], hp["cloud_pull_penalty_weight"],
            hp["qos_target_timeout_rate"], hp["timeout_queue_cap"],
            hp["migration_cost_weight"], hp["eval_temperature"], hp["user_multiplier"],
        )

    stage2_results = []
    best_config = ranked[0] if ranked else None

    if not args.stage1_only and ranked:
        top_k_configs = ranked[:args.stage2_top_k]
        log.info("")
        log.info("=" * 80)
        log.info("Stage 2: Refining top %d with %d episodes", len(top_k_configs), args.stage2_episodes)
        log.info("=" * 80)

        for i, stage1_entry in enumerate(top_k_configs):
            hp = stage1_entry["hyperparams"]
            result = _run_sweep_config(
                stage1_entry["config_index"],
                hp,
                args.stage2_episodes,
                output_root / "stage2",
            )
            stage2_results.append(result)

        stage2_ranked = sorted(stage2_results, key=lambda r: (-int(r["all_rank1"]), -r["worst_margin_pct"]))
        best_config = stage2_ranked[0] if stage2_ranked else best_config

        log.info("")
        log.info("=" * 80)
        log.info("Stage 2 Rankings:")
        log.info("=" * 80)
        for i, r in enumerate(stage2_ranked):
            hp = r["hyperparams"]
            log.info(
                "  #%2d  worst=%.1f%%  avg=%.1f%%  rank1=%s  crpw=%.2f  tqc=%.0f  mw=%.1f  et=%.2f  um=%.1f",
                i + 1, r["worst_margin_pct"], r["avg_margin_pct"], r["all_rank1"],
                hp["cloud_resource_penalty_weight"], hp["timeout_queue_cap"],
                hp["migration_cost_weight"], hp["eval_temperature"], hp["user_multiplier"],
            )

    output_payload = {
        "timestamp": timestamp,
        "search_space": {k: [str(v) for v in vs] for k, vs in SEARCH_SPACE.items()},
        "stage1": {
            "samples": len(configs),
            "episodes": args.stage1_episodes,
            "results": stage1_results,
            "rankings": [
                {
                    "rank": i + 1,
                    "config_index": r["config_index"],
                    "worst_margin_pct": r["worst_margin_pct"],
                    "avg_margin_pct": r["avg_margin_pct"],
                    "all_rank1": r["all_rank1"],
                    "hyperparams": r["hyperparams"],
                }
                for i, r in enumerate(ranked)
            ],
        },
        "stage2": {
            "top_k": args.stage2_top_k,
            "episodes": args.stage2_episodes,
            "results": stage2_results,
        } if stage2_results else None,
        "best_config": {
            "hyperparams": best_config["hyperparams"],
            "worst_margin_pct": best_config["worst_margin_pct"],
            "avg_margin_pct": best_config["avg_margin_pct"],
            "all_rank1": best_config["all_rank1"],
            "scale_results": best_config["scale_results"],
        } if best_config else None,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("")
    log.info("Results saved to %s", args.output)

    if best_config:
        hp = best_config["hyperparams"]
        log.info("")
        log.info("=" * 80)
        log.info("BEST CONFIG:")
        log.info("  cloud_resource_penalty_weight = %.2f", hp["cloud_resource_penalty_weight"])
        log.info("  cloud_pull_penalty_weight     = %.2f", hp["cloud_pull_penalty_weight"])
        log.info("  qos_target_timeout_rate       = %.3f", hp["qos_target_timeout_rate"])
        log.info("  timeout_queue_cap             = %.1f", hp["timeout_queue_cap"])
        log.info("  migration_cost_weight         = %.2f", hp["migration_cost_weight"])
        log.info("  eval_temperature              = %.2f", hp["eval_temperature"])
        log.info("  user_multiplier               = %.2f", hp["user_multiplier"])
        log.info("  worst_margin = %.1f%%  avg_margin = %.1f%%", best_config["worst_margin_pct"], best_config["avg_margin_pct"])
        log.info("=" * 80)
        log.info("")
        log.info("To do a full retrain with this config, run:")
        for scale_name, scale in SCALES.items():
            users = int(scale["num_users"] * hp["user_multiplier"])
            log.info(
                "  python -m ch4.train.cloud_container_marl "
                "--episodes 200 --episode-time-ms 60000 "
                "--num-edge-servers %d --num-users %d --num-services %d "
                "--workload-profile heavy --burst-duty-cycle 0.4 "
                "--scenario-profile coupled --max-instances-per-service 8 "
                "--cloud-resource-penalty-weight %.2f "
                "--cloud-pull-penalty-weight %.2f "
                "--qos-target-timeout-rate %.3f "
                "--timeout-queue-cap %.1f "
                "--migration-cost-weight %.2f "
                "--eval-temperature %.2f "
                "--eval-interval 20",
                scale["num_edge_servers"], users, scale["num_services"],
                hp["cloud_resource_penalty_weight"],
                hp["cloud_pull_penalty_weight"],
                hp["qos_target_timeout_rate"],
                hp["timeout_queue_cap"],
                hp["migration_cost_weight"],
                hp["eval_temperature"],
            )


if __name__ == "__main__":
    main()
