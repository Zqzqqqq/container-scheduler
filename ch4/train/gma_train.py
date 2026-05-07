"""Train GMA (Graph Multi-agent Autoscaling) policy for Chapter 4 comparison."""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

from ch4.algorithms import Chapter4RuntimeController, RoundRobinPlacementHook
from ch4.algorithms.gma import GMAPolicy
from ch4.configs import Chapter4EvaluationConfig, Chapter4MARLPolicyConfig
from ch4.eval.evaluator import Chapter4Evaluator
from ch4.train.seeding import build_training_episode_seeds, seed_everything
from foundation.scenes import SceneBuilder
from foundation.simulator import SimulationRunner


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train GMA for Chapter 4")
    p.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--episode-time-ms", type=int, default=60_000)
    p.add_argument("--train-seeds", nargs="+", type=int, default=[42])
    p.add_argument("--eval-interval", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-edge-servers", type=int, default=6)
    p.add_argument("--num-users", type=int, default=200)
    p.add_argument("--num-services", type=int, default=6)
    p.add_argument("--workload-profile", type=str, default="heavy", choices=["light", "standard", "heavy"])
    p.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[2] / "models" / "ch4" / "gma")
    p.add_argument("--scenario-profile", type=str, default="coupled")
    p.add_argument("--burst-duty-cycle", type=float, default=0.2)
    p.add_argument("--hotspot-pull-strength", type=float, default=0.85)
    return p


def run_training(config: Chapter4MARLPolicyConfig, episodes: int, eval_interval: int, model_dir: Path) -> dict:
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    log = logging.getLogger(__name__)
    profile_tag = str(getattr(config, "scenario_profile", "coupled"))
    run_dir = model_dir / f"{datetime.now().strftime('%Y-%m-%d-%H-%M-%S')}_{profile_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    policy = GMAPolicy(config=config)
    builder = SceneBuilder(config.dataset_root)
    episode_train_seeds = build_training_episode_seeds(
        (int(config.seed),),
        episodes,
        fallback_seed=int(config.seed),
    )
    training_rows = []
    best_obj = float("inf")
    best_ep = 0
    checkpoint_path = run_dir / "gma_latest.pt"

    for ep in range(episodes):
        scene_seed = int(episode_train_seeds[ep])
        seed_everything(scene_seed)
        scene = builder.build(config.to_scene_spec(seed=scene_seed))
        controller = Chapter4RuntimeController(config=config, policy=policy, training_enabled=True)
        metrics = SimulationRunner().run(
            scene,
            RoundRobinPlacementHook(),
            runtime_control_hook=controller,
            post_episode_hook=controller,
        )
        row = metrics.to_dict()
        row["episode"] = ep + 1
        row["scene_seed"] = scene_seed
        training_rows.append(row)
        obj = float(row.get("avg_response_time_ms", 0) or 0) + 400.0 * float(row.get("timeout_rate", 0) or 0) * 100.0 + float(row.get("image_pull_cost", 0) or 0) + float(row.get("resource_time_cost", 0) or 0)
        policy.save_model(checkpoint_path)
        if obj < best_obj:
            best_obj = obj
            best_ep = ep + 1
            best_path = run_dir / "gma_best.pt"
            policy.save_model(best_path)
        log.info(
            "EP %3d/%d  seed=%d  reward=%.2f  timeout=%.3f  obj=%.1f  instances=%s",
            ep + 1,
            episodes,
            scene_seed,
            float(row.get("team_reward_mean", 0) or 0),
            float(row.get("timeout_rate", 0) or 0),
            obj,
            row.get("num_instances", "-"),
        )
        if eval_interval > 0 and (ep + 1) % eval_interval == 0:
            eval_config = Chapter4EvaluationConfig(
                dataset_root=config.dataset_root,
                seed=config.seed,
                num_edge_servers=config.num_edge_servers,
                num_users=config.num_users,
                num_services=config.num_services,
                workload_profile=config.workload_profile,
                episode_time_ms=config.episode_time_ms,
                edge_connection_density=config.edge_connection_density,
                scenario_profile=config.scenario_profile,
                episodes=3,
                algorithms=("gma",),
                scene_seeds=(42, 123, 456),
                checkpoint_path=checkpoint_path,
            )
            summary, _ = Chapter4Evaluator(config=eval_config).evaluate()
            if summary:
                s = summary[0]
                eval_obj = float(s.get("runtime_objective", 1e9) or 1e9)
                log.info("  -> Eval (gma) runtime_objective=%.1f  timeout_rate=%.2f", eval_obj, float(s.get("timeout_rate", 0) or 0) * 100)

    (run_dir / "training_metrics.json").write_text(json.dumps([r for r in training_rows], indent=2), encoding="utf-8")
    summary = {
        "run_dir": str(run_dir),
        "checkpoint_path": str(checkpoint_path),
        "best_episode": best_ep,
        "best_runtime_obj": best_obj,
        "episodes": episodes,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    args = build_parser().parse_args()
    # Slightly higher cost weight so GMA reward penalizes over-provisioning (align with runtime objective)
    config = Chapter4MARLPolicyConfig(
        dataset_root=args.dataset_root,
        seed=args.seed,
        num_edge_servers=args.num_edge_servers,
        num_users=args.num_users,
        num_services=args.num_services,
        episode_time_ms=args.episode_time_ms,
        scenario_profile=args.scenario_profile,
        workload_profile=args.workload_profile,
        burst_duty_cycle=args.burst_duty_cycle,
        hotspot_pull_strength=args.hotspot_pull_strength,
        force_rule_based=False,
        resource_time_cost_weight=1.8,
    )
    summary = run_training(
        config,
        episodes=args.episodes,
        eval_interval=args.eval_interval,
        model_dir=args.model_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
