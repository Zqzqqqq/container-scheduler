from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from ch3.algorithms import Chapter3TSGATDQLPlacementAlgorithm
from ch3.configs import Chapter3EvaluationConfig, Chapter3TSGATDQLConfig
from ch3.eval.evaluator import Chapter3PlacementEvaluator
from ch3.objectives import summary_is_better
from ch3.reports import generate_training_report
from ch3.train.observation import (
    best_eval_episode,
    build_artifacts,
    collect_fieldnames,
    make_eval_history_row,
    make_training_row,
    write_csv_rows,
)
from ch3.train.runtime_checks import ensure_container_scheduler_environment
from ch3.train.seeding import resolve_episode_seed, seed_everything
from foundation.scenes import SceneBuilder
from foundation.simulator import SimulationRunner

ALGORITHM_NAME = "ts_gat_dql"
TRAINING_WORKLOAD_PROFILES = ("light", "standard", "heavy")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train TS-GAT-DQL for Chapter 3")
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    parser.add_argument("--episodes", type=int, default=600)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46, 47, 48, 49])
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[142, 143, 144, 145, 146])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-edge-servers", type=int, default=28)
    parser.add_argument("--num-users", type=int, default=280)
    parser.add_argument("--num-services", type=int, default=12)
    parser.add_argument("--workload-profile", type=str, default="heavy")
    parser.add_argument("--edge-connection-density", type=float, default=0.04)
    parser.add_argument("--cache-capacity-ratio", type=float, default=0.10)
    parser.add_argument("--base-wired-delay-ms", type=float, default=4.0)
    parser.add_argument("--distance-delay-scale", type=float, default=80.0)
    parser.add_argument("--base-bandwidth-mbps", type=float, default=90.0)
    parser.add_argument("--distance-bandwidth-scale", type=float, default=140.0)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[2] / "models" / "ch3" / "ts_gat_dql")
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--warmup-episodes", type=int, default=48)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--target-update-interval", type=int, default=5)
    parser.add_argument("--fixed-instance-count-ablation", action="store_true")
    parser.add_argument("--disable-layer-features", action="store_true")
    parser.add_argument("--disable-collaborative-prewarm", action="store_true")
    parser.add_argument("--disable-unified-reward", action="store_true")
    parser.add_argument("--disable-dueling", action="store_true")
    parser.add_argument("--disable-double-dqn", action="store_true")
    parser.add_argument("--phase1-distill-weight", type=float, default=0.5)
    parser.add_argument("--latency-reference-ratio", type=float, default=1.0)
    return parser


def run_training(config: Chapter3TSGATDQLConfig, *, skip_runtime_checks: bool = False) -> dict[str, object]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger("ch3.train.tsgatdql")
    env_info = {"env_name": "smoke", "python": "test"} if skip_runtime_checks else ensure_container_scheduler_environment()
    run_dir = config.model_dir / datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    algorithm = Chapter3TSGATDQLPlacementAlgorithm(config=config)
    builder = SceneBuilder(config.dataset_root)
    training_rows: list[dict[str, object]] = []
    eval_history_rows: list[dict[str, object]] = []
    best_checkpoint: Path | None = None
    best_checkpoint_path = run_dir / "best.pt"
    last_checkpoint_path = run_dir / "last.pt"
    last_eval_summary: dict[str, object] | None = None
    seed_episode_counts: dict[int, int] = {seed: 0 for seed in config.train_seeds}

    for episode_index in range(config.episodes):
        scene_seed = resolve_episode_seed(config.train_seeds, episode_index)
        seed_episode_counts[scene_seed] = seed_episode_counts.get(scene_seed, 0) + 1
        seed_everything(scene_seed)
        if config.workload_profile == "mixed":
            workload_profile = TRAINING_WORKLOAD_PROFILES[episode_index % len(TRAINING_WORKLOAD_PROFILES)]
        else:
            workload_profile = config.workload_profile
        scene = builder.build(config.to_scene_spec(seed=scene_seed, workload_profile=workload_profile))
        algorithm.prepare_episode(scene_seed=scene_seed, training=True, episode_index=episode_index)
        SimulationRunner().run(scene, algorithm, post_episode_hook=algorithm)
        episode_summary = dict(algorithm.last_training_summary) if algorithm.last_training_summary else None
        eval_ran = False

        if (episode_index + 1) % config.eval_interval == 0:
            eval_ran = True
            eval_summary = _evaluate_algorithm(config=config, algorithm=algorithm, run_dir=run_dir)
            previous_best = algorithm.best_eval_summary
            algorithm.record_eval_summary(eval_summary)
            last_eval_summary = dict(eval_summary)
            eval_history_rows.append(
                make_eval_history_row(
                    episode=episode_index + 1,
                    eval_seeds=config.eval_seeds,
                    eval_summary=eval_summary,
                )
            )
            if summary_is_better(eval_summary, previous_best):
                best_checkpoint = algorithm.save_checkpoint(best_checkpoint_path)

        if episode_summary:
            training_rows.append(
                make_training_row(
                    episode_summary,
                    episode=episode_index + 1,
                    algorithm=ALGORITHM_NAME,
                    eval_summary=last_eval_summary,
                    eval_ran=eval_ran,
                )
            )
            logger.info(
                "episode %s/%s train_seed=%s workload=%s seed_count=%s warmup_active=%s phase1_buffer=%s phase2_buffer=%s reward=%.4f runtime_objective=%.4f phase1_instances=%s phase1_heuristics=%s phase1_actions=%s phase1_image_delta=%.4f phase1_resource_delta=%.4f",
                episode_index + 1,
                config.episodes,
                scene_seed,
                workload_profile,
                seed_episode_counts[scene_seed],
                episode_summary["warmup_active"],
                episode_summary["phase1_buffer_size"],
                episode_summary["phase2_buffer_size"],
                episode_summary["episode_reward"],
                episode_summary["runtime_objective"],
                episode_summary.get("phase1_instance_counts", []),
                episode_summary.get("phase1_heuristic_demands", []),
                episode_summary.get("phase1_actions", []),
                episode_summary["phase1_avg_image_delta"],
                episode_summary["phase1_avg_resource_delta"],
            )

    last_checkpoint = algorithm.save_checkpoint(last_checkpoint_path)
    metrics_path = write_csv_rows(run_dir / "metrics.csv", training_rows)
    system_metrics_path = write_csv_rows(
        run_dir / "system_metrics.csv",
        training_rows,
        fieldnames=[
            "episode",
            "algorithm",
            "scene_seed",
            "scene_fingerprint",
            "episode_reward",
            "runtime_objective",
            "success_rate",
            "avg_response_time_ms",
            "image_pull_cost",
            "resource_cost",
            "load_std",
            "latency_reference_ms",
            "latency_ratio",
            "instance_loss",
            "node_loss",
            "epsilon",
            "phase1_buffer_size",
            "phase2_buffer_size",
            "eval_ran",
        ],
    )
    eval_history_path = write_csv_rows(run_dir / "eval_history.csv", eval_history_rows)
    report_artifacts = generate_training_report(run_dir)
    artifacts = build_artifacts(
        metrics_path=metrics_path,
        system_metrics_path=system_metrics_path,
        eval_history_path=eval_history_path,
        report_artifacts=report_artifacts,
    )
    summary = {
        "algorithm": ALGORITHM_NAME,
        "environment": env_info,
        "best_checkpoint": str(best_checkpoint) if best_checkpoint is not None else None,
        "last_checkpoint": str(last_checkpoint),
        "best_runtime_objective": algorithm.best_eval_runtime_objective,
        "episodes": config.episodes,
        "warmup_episodes": config.warmup_episodes,
        "gamma": config.gamma,
        "target_update_interval": config.target_update_interval,
        "fixed_instance_count_ablation": config.fixed_instance_count_ablation,
        "phase1_distill_weight": config.phase1_distill_weight,
        "latency_reference_ratio": config.latency_reference_ratio,
        "train_seeds": list(config.train_seeds),
        "eval_seeds": list(config.eval_seeds),
        "seed_episode_counts": {str(seed): count for seed, count in seed_episode_counts.items()},
        "training_rows": training_rows,
        "eval_history_rows": eval_history_rows,
        "artifacts": artifacts,
        "best_eval_summary": algorithm.best_eval_summary,
        "last_eval_summary": last_eval_summary,
        "best_eval_episode": best_eval_episode(eval_history_rows),
        "observation_columns": collect_fieldnames(training_rows),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "summary": summary,
        "artifacts": artifacts,
    }

def _evaluate_algorithm(*, config: Chapter3TSGATDQLConfig, algorithm: Chapter3TSGATDQLPlacementAlgorithm, run_dir: Path) -> dict[str, object]:
    eval_config = Chapter3EvaluationConfig(
        dataset_root=config.dataset_root,
        seed=config.seed,
        num_edge_servers=config.num_edge_servers,
        num_users=config.num_users,
        num_services=config.num_services,
        workload_profile=config.workload_profile,
        arrival_pattern=config.arrival_pattern,
        mobility_enabled=config.mobility_enabled,
        dynamic_user_activity_enabled=config.dynamic_user_activity_enabled,
        episodes=len(config.eval_seeds),
        algorithms=(ALGORITHM_NAME,),
        output_dir=run_dir / "eval",
        output_formats=("json", "csv"),
        scene_seeds=config.eval_seeds,
        edge_connection_density=config.edge_connection_density,
        cache_capacity_ratio=config.cache_capacity_ratio,
        edge_host_bounds=config.edge_host_bounds,
        edge_frequency_bounds_ghz=config.edge_frequency_bounds_ghz,
        base_wired_delay_ms=config.base_wired_delay_ms,
        distance_delay_scale=config.distance_delay_scale,
        base_bandwidth_mbps=config.base_bandwidth_mbps,
        distance_bandwidth_scale=config.distance_bandwidth_scale,
    )
    return Chapter3PlacementEvaluator(config=eval_config).evaluate(algorithms={ALGORITHM_NAME: algorithm})[0]


def main() -> None:
    args = build_parser().parse_args()
    config = Chapter3TSGATDQLConfig(
        dataset_root=args.dataset_root,
        seed=args.seed,
        num_edge_servers=args.num_edge_servers,
        num_users=args.num_users,
        num_services=args.num_services,
        workload_profile=args.workload_profile,
        edge_connection_density=args.edge_connection_density,
        cache_capacity_ratio=args.cache_capacity_ratio,
        base_wired_delay_ms=args.base_wired_delay_ms,
        distance_delay_scale=args.distance_delay_scale,
        base_bandwidth_mbps=args.base_bandwidth_mbps,
        distance_bandwidth_scale=args.distance_bandwidth_scale,
        episodes=args.episodes,
        train_seeds=tuple(args.train_seeds),
        eval_seeds=tuple(args.eval_seeds),
        eval_interval=args.eval_interval,
        warmup_episodes=args.warmup_episodes,
        gamma=args.gamma,
        target_update_interval=args.target_update_interval,
        fixed_instance_count_ablation=args.fixed_instance_count_ablation,
        disable_layer_features=args.disable_layer_features,
        disable_collaborative_prewarm=args.disable_collaborative_prewarm,
        disable_unified_reward=args.disable_unified_reward,
        disable_dueling=args.disable_dueling,
        disable_double_dqn=args.disable_double_dqn,
        phase1_distill_weight=args.phase1_distill_weight,
        latency_reference_ratio=args.latency_reference_ratio,
        model_dir=args.model_dir,
    )
    payload = run_training(config)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
