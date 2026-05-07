from __future__ import annotations

import argparse
import csv
import json
import logging
from datetime import datetime
from pathlib import Path

from ch4.algorithms import Chapter4RuntimeController, CloudContainerMARLPolicy, RoundRobinPlacementHook
from ch4.configs import Chapter4EvaluationConfig, Chapter4TrainingConfig
from ch4.diagnostics import prefixed_keys
from ch4.eval.evaluator import Chapter4Evaluator
from ch4.reports import generate_training_report
from ch4.train.runtime_checks import ensure_container_scheduler_environment
from ch4.train.seeding import build_training_episode_seeds, resolve_episode_seed, seed_everything
from foundation.scenes import SceneBuilder
from foundation.simulator import SimulationRunner


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Cloud-Container MARL for Chapter 4")
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--episode-time-ms", type=int, default=60_000)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-edge-servers", type=int, default=50)
    parser.add_argument("--num-users", type=int, default=300)
    parser.add_argument("--num-services", type=int, default=12)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[2] / "models" / "ch4" / "cloud_container_marl_scaling")
    parser.add_argument("--eval-interval", type=int, default=20)
    parser.add_argument("--response-time-target-ms", type=float, default=250.0)
    parser.add_argument("--response-time-weight", type=float, default=0.15)
    parser.add_argument("--resource-time-cost-weight", type=float, default=1.0)
    parser.add_argument("--pull-cost-weight", type=float, default=1.0)
    parser.add_argument("--migration-cost-weight", type=float, default=1.0)
    parser.add_argument("--cloud-resource-penalty-weight", type=float, default=1.0)
    parser.add_argument("--cloud-pull-penalty-weight", type=float, default=0.8)
    parser.add_argument("--cloud-action-penalty-weight", type=float, default=0.05)
    parser.add_argument("--container-locality-gain-weight", type=float, default=0.5)
    parser.add_argument("--container-migration-penalty-weight", type=float, default=0.5)
    parser.add_argument("--container-action-penalty-weight", type=float, default=0.05)
    parser.add_argument("--scenario-profile", type=str, default="coupled", choices=["coupled", "time_dominant", "space_dominant"])
    parser.add_argument("--lyapunov-v", type=float, default=2.0)
    parser.add_argument("--qos-target-timeout-rate", type=float, default=0.08)
    parser.add_argument("--max-instances-per-service", type=int, default=8)
    parser.add_argument("--burst-duty-cycle", type=float, default=0.2)
    parser.add_argument("--hotspot-pull-strength", type=float, default=0.85)
    parser.add_argument("--workload-profile", type=str, default="standard", choices=["light", "standard", "heavy"])
    parser.add_argument("--timeout-queue-cap", type=float, default=5.0)
    parser.add_argument("--response-queue-cap", type=float, default=3.0)
    parser.add_argument("--cost-queue-cap", type=float, default=3.0)
    parser.add_argument("--eval-temperature", type=float, default=0.5)
    parser.add_argument("--use-cloud-guidance", action="store_true", default=False)
    parser.add_argument("--entropy-start", type=float, default=0.03)
    parser.add_argument("--entropy-end", type=float, default=0.003)
    parser.add_argument("--container-entropy-start", type=float, default=0.0)
    parser.add_argument("--container-entropy-end", type=float, default=0.0)
    parser.add_argument("--container-entropy-floor", type=float, default=0.0)
    parser.add_argument("--early-stop-patience", type=int, default=0, help="Stop training if eval doesn't improve for N evals (0=disabled)")
    parser.add_argument("--resume-from", type=Path, default=None, help="Manifest .pt path from a previous run to resume training from")
    parser.add_argument("--training-schedule", type=str, default="joint", choices=["joint", "central_only", "container_only", "staged", "alternating"])
    parser.add_argument("--staged-central-episodes", type=int, default=0)
    parser.add_argument("--alternating-block-episodes", type=int, default=0)
    return parser


def run_training(config: Chapter4TrainingConfig, *, skip_runtime_checks: bool = False) -> dict[str, object]:
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    log = logging.getLogger(__name__)
    env_info = (
        {"env_name": "smoke", "python": "test"}
        if skip_runtime_checks
        else ensure_container_scheduler_environment()
    )
    profile_tag = str(getattr(config, "scenario_profile", "coupled"))
    run_dir = Path(config.model_dir) / f"{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}_{profile_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    builder = SceneBuilder(config.dataset_root)
    policy = CloudContainerMARLPolicy(config=config)
    resume_path = getattr(config, "resume_from", None)
    if resume_path and Path(resume_path).exists():
        policy.load_model(Path(resume_path))
        log.info("Resumed model weights from %s", resume_path)
    training_rows: list[dict[str, object]] = []
    eval_history_rows: list[dict[str, object]] = []
    best_summary = None
    last_eval_summary = None
    early_stop_patience = int(getattr(config, "early_stop_patience", 0))
    evals_without_improvement = 0
    episode_train_seeds = build_training_episode_seeds(
        config.train_seeds,
        int(config.episodes),
        fallback_seed=int(getattr(config, "seed", 42)),
    )

    curriculum_profiles = tuple(getattr(config, "curriculum_profiles", ("coupled",)))

    for episode_index in range(int(config.episodes)):
        scene_seed = int(episode_train_seeds[episode_index])
        seed_everything(scene_seed)
        episode_profile = curriculum_profiles[episode_index % len(curriculum_profiles)] if len(curriculum_profiles) > 1 else curriculum_profiles[0]
        episode_config = config
        if episode_profile != config.scenario_profile:
            from dataclasses import replace
            episode_config = replace(config, scenario_profile=episode_profile)
        train_central, train_container = _resolve_training_phase(config, episode_index)
        from dataclasses import replace
        episode_config = replace(
            episode_config,
            train_central_agent=train_central,
            train_container_agent=train_container,
        )
        scene = builder.build(episode_config.to_scene_spec(seed=scene_seed))
        controller = Chapter4RuntimeController(config=episode_config, policy=policy, training_enabled=True)
        metrics = SimulationRunner().run(
            scene,
            RoundRobinPlacementHook(),
            runtime_control_hook=controller,
            post_episode_hook=controller,
        )
        row = metrics.to_dict()
        row["episode"] = episode_index + 1
        row["scene_seed"] = scene_seed
        row.update(controller.training_diagnostics())
        if hasattr(policy, "training_diagnostics"):
            row.update(policy.training_diagnostics(reset=True))
        row["checkpoint_evaluated"] = 0.0
        log.info(
            "EP %3d/%d  seed=%d  reward=%.2f  timeout=%.3f  cost=%.1f  instances=%s  up=%s  down=%s",
            episode_index + 1,
            int(config.episodes),
            scene_seed,
            float(row.get("team_reward_mean", 0.0) or 0.0),
            float(row.get("timeout_rate", 0.0) or 0.0),
            float(row.get("total_operating_cost", 0.0) or 0.0),
            row.get("num_instances", "?"),
            row.get("scale_up_count", "?"),
            row.get("scale_down_count", "?"),
        )

        if (episode_index + 1) % int(config.eval_interval) == 0:
            summary_rows = _evaluate_policy(config, policy, run_dir, episode_index + 1)
            last_eval_summary = summary_rows[0]
            eval_history_row = {
                "episode": episode_index + 1,
                "scene_seed_batch": ",".join(str(seed) for seed in config.eval_seeds),
            }
            eval_history_row.update(prefixed_keys(last_eval_summary, "eval_"))
            eval_history_rows.append(eval_history_row)
            log.info(
                "  EVAL@%d  timeout=%.3f  cost=%.1f  instances=%s  success=%.3f",
                episode_index + 1,
                float(last_eval_summary.get("timeout_rate", 0.0) or 0.0),
                float(last_eval_summary.get("total_operating_cost", 0.0) or 0.0),
                last_eval_summary.get("num_instances", "?"),
                float(last_eval_summary.get("success_rate", 0.0) or 0.0),
            )
            row["checkpoint_evaluated"] = 1.0
            if _is_better_eval_summary(last_eval_summary, best_summary):
                best_summary = dict(last_eval_summary)
                evals_without_improvement = 0
            else:
                evals_without_improvement += 1
            if early_stop_patience > 0 and evals_without_improvement >= early_stop_patience:
                log.info("Early stopping at EP %d: no improvement for %d evals", episode_index + 1, early_stop_patience)
                training_rows.append(row)
                break
        training_rows.append(row)

    manifest_path = policy.save_model(run_dir)
    metrics_path = _write_csv_rows(run_dir / "metrics.csv", training_rows)
    eval_history_path = _write_csv_rows(run_dir / "eval_history.csv", eval_history_rows)
    training_action_totals = {
        "scale_up_count": float(sum(float(row.get("scale_up_count", 0.0) or 0.0) for row in training_rows)),
        "scale_down_count": float(sum(float(row.get("scale_down_count", 0.0) or 0.0) for row in training_rows)),
        "migration_count": float(sum(float(row.get("migration_count", 0.0) or 0.0) for row in training_rows)),
    }
    report_artifacts = generate_training_report(run_dir)
    artifacts = {
        "metrics_csv": str(metrics_path),
        "eval_history_csv": str(eval_history_path),
        "training_curves_png": str(report_artifacts["training_curves_png"]),
        "eval_curves_png": str(report_artifacts["eval_curves_png"]),
        "report_md": str(report_artifacts["report_md"]),
        "report_html": str(report_artifacts["report_html"]),
    }
    summary = {
        "episodes": int(config.episodes),
        "train_seeds": list(config.train_seeds),
        "resolved_train_seeds": list(episode_train_seeds),
        "eval_seeds": list(config.eval_seeds),
        "environment": env_info,
        "manifest": str(manifest_path),
        "artifacts": artifacts,
        "best_eval_summary": best_summary,
        "best_eval_episode": _best_eval_episode(eval_history_rows),
        "last_eval_summary": last_eval_summary,
        "best_training_episode": _best_training_episode(training_rows),
        "training_action_totals": training_action_totals,
        "observation_columns": _collect_fieldnames(training_rows),
        "reward_tuning": {
            "response_time_target_ms": float(config.response_time_target_ms),
            "response_time_weight": float(config.response_time_weight),
            "resource_time_cost_weight": float(config.resource_time_cost_weight),
            "pull_cost_weight": float(config.pull_cost_weight),
            "migration_cost_weight": float(config.migration_cost_weight),
            "cloud_resource_penalty_weight": float(config.cloud_resource_penalty_weight),
            "cloud_pull_penalty_weight": float(config.cloud_pull_penalty_weight),
            "cloud_action_penalty_weight": float(config.cloud_action_penalty_weight),
            "container_locality_gain_weight": float(config.container_locality_gain_weight),
            "container_migration_penalty_weight": float(config.container_migration_penalty_weight),
            "container_action_penalty_weight": float(config.container_action_penalty_weight),
        },
        "cadence_tuning": {
            "runtime_control_interval_ms": int(config.runtime_control_interval_ms),
            "container_decision_interval_ms": int(config.container_decision_interval_ms),
            "central_decision_interval_ms": int(config.central_decision_interval_ms),
        },
        "training_schedule": {
            "mode": str(getattr(config, "training_schedule", "joint")),
            "staged_central_episodes": int(getattr(config, "staged_central_episodes", 0)),
            "alternating_block_episodes": int(getattr(config, "alternating_block_episodes", 0)),
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "summary": summary,
        "manifest": str(manifest_path),
        "artifacts": artifacts,
    }


def main() -> None:
    args = build_parser().parse_args()
    config = Chapter4TrainingConfig(
        dataset_root=args.dataset_root,
        seed=args.seed,
        num_edge_servers=args.num_edge_servers,
        num_users=args.num_users,
        num_services=args.num_services,
        episodes=args.episodes,
        episode_time_ms=args.episode_time_ms,
        train_seeds=tuple(args.train_seeds),
        eval_seeds=tuple(args.eval_seeds),
        eval_interval=args.eval_interval,
        model_dir=args.model_dir,
        scenario_profile=str(getattr(args, "scenario_profile", "coupled")),
        response_time_target_ms=float(getattr(args, "response_time_target_ms", 250.0)),
        response_time_weight=float(getattr(args, "response_time_weight", 0.05)),
        resource_time_cost_weight=float(getattr(args, "resource_time_cost_weight", 1.0)),
        pull_cost_weight=float(getattr(args, "pull_cost_weight", 1.0)),
        migration_cost_weight=float(getattr(args, "migration_cost_weight", 1.0)),
        cloud_resource_penalty_weight=float(getattr(args, "cloud_resource_penalty_weight", 0.5)),
        cloud_pull_penalty_weight=float(getattr(args, "cloud_pull_penalty_weight", 0.25)),
        cloud_action_penalty_weight=float(getattr(args, "cloud_action_penalty_weight", 0.05)),
        container_locality_gain_weight=float(getattr(args, "container_locality_gain_weight", 0.25)),
        container_migration_penalty_weight=float(getattr(args, "container_migration_penalty_weight", 0.5)),
        container_action_penalty_weight=float(getattr(args, "container_action_penalty_weight", 0.05)),
        lyapunov_v=float(getattr(args, "lyapunov_v", 2.0)),
        qos_target_timeout_rate=float(getattr(args, "qos_target_timeout_rate", 0.08)),
        max_instances_per_service=int(getattr(args, "max_instances_per_service", 8)),
        burst_duty_cycle=float(getattr(args, "burst_duty_cycle", 0.2)),
        hotspot_pull_strength=float(getattr(args, "hotspot_pull_strength", 0.85)),
        workload_profile=str(getattr(args, "workload_profile", "standard")),
        timeout_queue_cap=float(getattr(args, "timeout_queue_cap", 5.0)),
        response_queue_cap=float(getattr(args, "response_queue_cap", 3.0)),
        cost_queue_cap=float(getattr(args, "cost_queue_cap", 3.0)),
        eval_temperature=float(getattr(args, "eval_temperature", 0.5)),
        use_cloud_guidance=bool(getattr(args, "use_cloud_guidance", False)),
        entropy_start=float(getattr(args, "entropy_start", 0.03)),
        entropy_end=float(getattr(args, "entropy_end", 0.003)),
        container_entropy_start=float(getattr(args, "container_entropy_start", 0.0)),
        container_entropy_end=float(getattr(args, "container_entropy_end", 0.0)),
        container_entropy_floor=float(getattr(args, "container_entropy_floor", 0.0)),
        early_stop_patience=int(getattr(args, "early_stop_patience", 0)),
        resume_from=getattr(args, "resume_from", None),
        training_schedule=str(getattr(args, "training_schedule", "joint")),
        staged_central_episodes=int(getattr(args, "staged_central_episodes", 0)),
        alternating_block_episodes=int(getattr(args, "alternating_block_episodes", 0)),
    )
    payload = run_training(config)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _evaluate_policy(config: Chapter4TrainingConfig, policy: CloudContainerMARLPolicy, run_dir: Path, episode_index: int) -> list[dict[str, object]]:
    checkpoint_root = run_dir / "eval_snapshots" / f"episode_{int(episode_index):04d}"
    checkpoint_path = policy.save_model(checkpoint_root)
    eval_config = Chapter4EvaluationConfig(
        dataset_root=config.dataset_root,
        seed=config.seed,
        num_edge_servers=config.num_edge_servers,
        num_users=config.num_users,
        num_services=config.num_services,
        workload_profile=config.workload_profile,
        arrival_pattern=config.arrival_pattern,
        mobility_enabled=config.mobility_enabled,
        dynamic_user_activity_enabled=config.dynamic_user_activity_enabled,
        episode_time_ms=config.episode_time_ms,
        edge_connection_density=config.edge_connection_density,
        scenario_profile=config.scenario_profile,
        initial_placement=config.initial_placement,
        runtime_control_interval_ms=config.runtime_control_interval_ms,
        burst_period_ms=config.burst_period_ms,
        burst_duty_cycle=config.burst_duty_cycle,
        hotspot_group_count=config.hotspot_group_count,
        hotspot_rotation_period_ms=config.hotspot_rotation_period_ms,
        hotspot_pull_strength=config.hotspot_pull_strength,
        response_time_target_ms=config.response_time_target_ms,
        response_time_weight=config.response_time_weight,
        resource_time_cost_weight=config.resource_time_cost_weight,
        pull_cost_weight=config.pull_cost_weight,
        migration_cost_weight=config.migration_cost_weight,
        cloud_resource_penalty_weight=config.cloud_resource_penalty_weight,
        cloud_pull_penalty_weight=config.cloud_pull_penalty_weight,
        cloud_action_penalty_weight=config.cloud_action_penalty_weight,
        container_locality_gain_weight=config.container_locality_gain_weight,
        container_migration_penalty_weight=config.container_migration_penalty_weight,
        container_action_penalty_weight=config.container_action_penalty_weight,
        reward_clip=float(getattr(config, "reward_clip", 20.0)),
        eval_temperature=float(getattr(config, "eval_temperature", 0.5)),
        episodes=len(config.eval_seeds),
        algorithms=("cloud_container_marl_scaling",),
        output_dir=run_dir / "eval",
        output_formats=("json", "csv"),
        scene_seeds=config.eval_seeds,
        checkpoint_path=checkpoint_path,
    )
    summary_rows, _written = Chapter4Evaluator(config=eval_config).evaluate()
    return summary_rows


def _resolve_training_phase(config: Chapter4TrainingConfig, episode_index: int) -> tuple[bool, bool]:
    schedule = str(getattr(config, "training_schedule", "joint")).lower()
    if schedule == "central_only":
        return True, False
    if schedule == "container_only":
        return False, True
    if schedule == "staged":
        return (True, False) if episode_index < int(getattr(config, "staged_central_episodes", 0)) else (True, True)
    if schedule == "alternating":
        block = max(int(getattr(config, "alternating_block_episodes", 0)), 1)
        phase = (episode_index // block) % 2
        return (True, False) if phase == 0 else (False, True)
    return True, True


def _write_csv_rows(path: Path, rows: list[dict[str, object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = _collect_fieldnames(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(rows)
    return path


def _collect_fieldnames(rows: list[dict[str, object]]) -> list[str]:
    fieldnames: list[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    return fieldnames


def _best_training_episode(rows: list[dict[str, object]]) -> int | None:
    if not rows:
        return None
    best_row = max(
        rows,
        key=lambda row: (
            float(row.get("team_reward_mean", float("-inf")) if row.get("team_reward_mean") not in (None, "") else float("-inf")),
            float(row.get("success_rate", 0.0) or 0.0),
            -float(row.get("timeout_rate", float("inf")) if row.get("timeout_rate") not in (None, "") else float("inf")),
        ),
    )
    return int(best_row.get("episode", 0) or 0)


def _best_eval_episode(rows: list[dict[str, object]]) -> int | None:
    if not rows:
        return None
    best_row = min(
        rows,
        key=lambda row: (
            float(row.get("eval_runtime_objective", float("inf")) if row.get("eval_runtime_objective") not in (None, "") else float("inf")),
            -float(row.get("eval_qos_feasible", 0.0) or 0.0),
            float(row.get("eval_total_operating_cost", float("inf")) if row.get("eval_total_operating_cost") not in (None, "") else float("inf")),
        ),
    )
    return int(best_row.get("episode", 0) or 0)


def _is_better_eval_summary(candidate: dict[str, object] | None, incumbent: dict[str, object] | None) -> bool:
    if candidate is None:
        return False
    if incumbent is None:
        return True
    candidate_obj = float(candidate.get("runtime_objective", float("inf")) or float("inf"))
    incumbent_obj = float(incumbent.get("runtime_objective", float("inf")) or float("inf"))
    if candidate_obj != incumbent_obj:
        return candidate_obj < incumbent_obj
    candidate_qos = float(candidate.get("qos_feasible", 0.0) or 0.0)
    incumbent_qos = float(incumbent.get("qos_feasible", 0.0) or 0.0)
    if candidate_qos != incumbent_qos:
        return candidate_qos > incumbent_qos
    candidate_cost = float(candidate.get("total_operating_cost", float("inf")) or float("inf"))
    incumbent_cost = float(incumbent.get("total_operating_cost", float("inf")) or float("inf"))
    return candidate_cost < incumbent_cost


if __name__ == "__main__":
    main()
