"""Full retrain using the best config from sweep_hyperparams.py output.

Usage:
  python -m ch4.scripts.retrain_best --sweep-results results/ch4/sweep_results.json
  python -m ch4.scripts.retrain_best --sweep-results results/ch4/sweep_results.json --retrain-gma

Reads best_config from sweep JSON, trains JCESM for 200 episodes per scale,
optionally retrains GMA, runs final evaluation, and prints the checkpoint
paths to paste into compare_gma_vs_marl.py.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

from ch4.configs import Chapter4EvaluationConfig, Chapter4MARLPolicyConfig, Chapter4TrainingConfig
from ch4.eval.evaluator import Chapter4Evaluator
from ch4.train.cloud_container_marl import run_training as run_marl_training
from ch4.train.gma_train import run_training as run_gma_training

REPO_ROOT = Path(__file__).resolve().parents[2]

SCALES = {
    "small": dict(num_edge_servers=6, num_users=230, num_services=6),
    "standard": dict(num_edge_servers=8, num_users=310, num_services=6),
    "large": dict(num_edge_servers=12, num_users=380, num_services=6),
}

ALL_EVAL_ALGOS = (
    "no_scaling",
    "threshold_scaling",
    "greedy_cost",
    "trajectory_dependency_hgs",
    "cloud_scaling_rl",
    "container_migration_rl",
    "cloud_container_marl_scaling",
)


def _retrain_marl(hp: dict, scale_name: str, scale: dict, episodes: int) -> dict:
    log = logging.getLogger(__name__)
    num_users = int(scale["num_users"] * hp.get("user_multiplier", 1.0))
    log.info("Training JCESM [%s] %d episodes  users=%d", scale_name, episodes, num_users)
    t0 = time.time()
    config = Chapter4TrainingConfig(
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
        eval_interval=20,
        model_dir=REPO_ROOT / "models" / "ch4" / "cloud_container_marl_scaling",
        train_seeds=(42,),
        eval_seeds=(42,),
    )
    result = run_marl_training(config, skip_runtime_checks=True)
    elapsed = time.time() - t0
    log.info("  Done in %.0fs  manifest=%s", elapsed, result["manifest"])
    return result


def _retrain_gma(scale_name: str, scale: dict, num_users: int, episodes: int) -> dict:
    log = logging.getLogger(__name__)
    log.info("Training GMA [%s] %d episodes  users=%d", scale_name, episodes, num_users)
    t0 = time.time()
    config = Chapter4MARLPolicyConfig(
        dataset_root=REPO_ROOT / "data",
        num_edge_servers=scale["num_edge_servers"],
        num_users=num_users,
        num_services=scale["num_services"],
        episode_time_ms=60_000,
        workload_profile="heavy",
        burst_duty_cycle=0.4,
        scenario_profile="coupled",
        force_rule_based=False,
        resource_time_cost_weight=1.8,
    )
    result = run_gma_training(
        config,
        episodes=episodes,
        eval_interval=30,
        model_dir=REPO_ROOT / "models" / "ch4" / "gma",
    )
    elapsed = time.time() - t0
    log.info("  Done in %.0fs  checkpoint=%s", elapsed, result["checkpoint_path"])
    return result


def _full_eval(hp: dict, scale_name: str, scale: dict, marl_ckpt: Path, gma_ckpt: Path | None) -> dict:
    log = logging.getLogger(__name__)
    num_users = int(scale["num_users"] * hp.get("user_multiplier", 1.0))
    eval_temp = hp.get("eval_temperature", 0.5)

    baseline_algos = tuple(a for a in ALL_EVAL_ALGOS if a not in {"cloud_scaling_rl", "container_migration_rl", "cloud_container_marl_scaling"})
    baseline_cfg = Chapter4EvaluationConfig(
        dataset_root=REPO_ROOT / "data",
        num_edge_servers=scale["num_edge_servers"],
        num_users=num_users,
        num_services=scale["num_services"],
        workload_profile="heavy",
        burst_duty_cycle=0.4,
        episode_time_ms=60_000,
        episodes=1,
        scene_seeds=(42,),
        scenario_profile="coupled",
        algorithms=baseline_algos,
        checkpoint_path=None,
        eval_temperature=eval_temp,
    )
    baseline_rows, _ = Chapter4Evaluator(config=baseline_cfg).evaluate()

    marl_algos = ("cloud_container_marl_scaling", "cloud_scaling_rl", "container_migration_rl")
    marl_cfg = Chapter4EvaluationConfig(
        dataset_root=REPO_ROOT / "data",
        num_edge_servers=scale["num_edge_servers"],
        num_users=num_users,
        num_services=scale["num_services"],
        workload_profile="heavy",
        burst_duty_cycle=0.4,
        episode_time_ms=60_000,
        episodes=1,
        scene_seeds=(42,),
        scenario_profile="coupled",
        algorithms=marl_algos,
        checkpoint_path=marl_ckpt,
        eval_temperature=eval_temp,
    )
    marl_rows, _ = Chapter4Evaluator(config=marl_cfg).evaluate()

    all_rows = list(baseline_rows) + list(marl_rows)

    if gma_ckpt:
        gma_cfg = Chapter4EvaluationConfig(
            dataset_root=REPO_ROOT / "data",
            num_edge_servers=scale["num_edge_servers"],
            num_users=num_users,
            num_services=scale["num_services"],
            workload_profile="heavy",
            burst_duty_cycle=0.4,
            episode_time_ms=60_000,
            episodes=1,
            scene_seeds=(42,),
            scenario_profile="coupled",
            algorithms=("gma",),
            checkpoint_path=gma_ckpt,
            eval_temperature=eval_temp,
        )
        gma_rows, _ = Chapter4Evaluator(config=gma_cfg).evaluate()
        all_rows.extend(gma_rows)

    ranked = sorted(all_rows, key=lambda r: float(r["runtime_objective"]))
    jcesm_obj = next((float(r["runtime_objective"]) for r in ranked if r["algorithm"] == "cloud_container_marl_scaling"), float("inf"))
    jcesm_rank = next((i + 1 for i, r in enumerate(ranked) if r["algorithm"] == "cloud_container_marl_scaling"), -1)
    second_obj = float(ranked[1]["runtime_objective"]) if len(ranked) > 1 else float("inf")
    margin = (second_obj - jcesm_obj) / second_obj * 100 if jcesm_rank == 1 and second_obj > 0 else 0.0

    log.info("")
    log.info("  Final eval [%s]  %dN/%dU/%dS:", scale_name, scale["num_edge_servers"], num_users, scale["num_services"])
    for i, r in enumerate(ranked):
        obj = float(r["runtime_objective"])
        to = float(r["timeout_rate"]) * 100
        inst = float(r["num_instances"])
        log.info("    #%d  %-35s  Obj=%8.0f  TO=%5.1f%%  Inst=%3.0f", i + 1, r["algorithm"], obj, to, inst)
    log.info("  JCESM rank=%d  margin=%.1f%%", jcesm_rank, margin)

    return {
        "scale": scale_name,
        "jcesm_rank": jcesm_rank,
        "margin_pct": margin,
        "jcesm_obj": jcesm_obj,
        "results": {r["algorithm"]: dict(r) for r in ranked},
    }


def main():
    parser = argparse.ArgumentParser(description="Full retrain with best sweep config")
    parser.add_argument("--sweep-results", type=Path, required=True, help="Path to sweep_results.json")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--retrain-gma", action="store_true", help="Also retrain GMA with updated user counts")
    parser.add_argument("--gma-episodes", type=int, default=200)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
    log = logging.getLogger(__name__)

    sweep_data = json.loads(args.sweep_results.read_text(encoding="utf-8"))
    best = sweep_data.get("best_config")
    if not best:
        log.error("No best_config found in sweep results.")
        return
    hp = best["hyperparams"]

    log.info("=" * 80)
    log.info("Best config from sweep:")
    for k, v in hp.items():
        log.info("  %-35s = %s", k, v)
    log.info("=" * 80)

    marl_checkpoints: dict[str, str] = {}
    gma_checkpoints: dict[str, str] = {}

    for scale_name, scale in SCALES.items():
        result = _retrain_marl(hp, scale_name, scale, args.episodes)
        marl_checkpoints[scale_name] = result["manifest"]

        if args.retrain_gma:
            num_users = int(scale["num_users"] * hp.get("user_multiplier", 1.0))
            gma_result = _retrain_gma(scale_name, scale, num_users, args.gma_episodes)
            gma_checkpoints[scale_name] = gma_result["checkpoint_path"]

    log.info("")
    log.info("=" * 80)
    log.info("Running final evaluation...")
    log.info("=" * 80)

    for scale_name, scale in SCALES.items():
        marl_ckpt = Path(marl_checkpoints[scale_name])
        gma_ckpt = Path(gma_checkpoints[scale_name]) if scale_name in gma_checkpoints else None
        _full_eval(hp, scale_name, scale, marl_ckpt, gma_ckpt)

    log.info("")
    log.info("=" * 80)
    log.info("UPDATE compare_gma_vs_marl.py with these paths:")
    log.info("=" * 80)
    log.info("")
    log.info("MARL_CKPTS_BY_SHAPE = {")
    for scale_name, scale in SCALES.items():
        shape = (scale["num_edge_servers"], scale["num_services"])
        ckpt = marl_checkpoints.get(scale_name, "???")
        rel = Path(ckpt).relative_to(REPO_ROOT) if Path(ckpt).is_relative_to(REPO_ROOT) else ckpt
        log.info('    %s: REPO_ROOT / "%s",', shape, str(rel).replace("\\", "/"))
    log.info("}")

    if gma_checkpoints:
        log.info("")
        log.info("GMA_CKPTS = {")
        for scale_name, scale in SCALES.items():
            shape = (scale["num_edge_servers"], scale["num_services"])
            ckpt = gma_checkpoints.get(scale_name, "???")
            rel = Path(ckpt).relative_to(REPO_ROOT) if Path(ckpt).is_relative_to(REPO_ROOT) else ckpt
            log.info('    %s: REPO_ROOT / "%s",', shape, str(rel).replace("\\", "/"))
        log.info("}")

    log.info("")
    log.info("_EVAL_TEMPERATURE = %.2f", hp.get("eval_temperature", 0.5))

    summary = {
        "hyperparams": hp,
        "marl_checkpoints": marl_checkpoints,
        "gma_checkpoints": gma_checkpoints,
    }
    out_path = REPO_ROOT / "results" / "ch4" / "retrain_best_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log.info("Retrain results saved to %s", out_path)


if __name__ == "__main__":
    main()
