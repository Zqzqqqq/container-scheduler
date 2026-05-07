"""Quick evaluation: run all algorithms for a given scale with checkpoint."""
from __future__ import annotations

import argparse
from pathlib import Path

from ch4.configs import Chapter4EvaluationConfig
from ch4.eval.evaluator import Chapter4Evaluator

REPO_ROOT = Path(__file__).resolve().parents[2]

ALL_ALGOS = (
    "no_scaling",
    "threshold_scaling",
    "threshold_scaling_with_migration",
    "greedy_cost",
    "trajectory_dependency_hgs",
    "cloud_scaling_rl",
    "container_migration_rl",
    "cloud_container_marl_scaling",
)

DISPLAY = {
    "no_scaling": "Static",
    "threshold_scaling": "Threshold Scaling",
    "threshold_scaling_with_migration": "Threshold+Migration",
    "greedy_cost": "Greedy Cost",
    "trajectory_dependency_hgs": "HGS",
    "cloud_scaling_rl": "JCESM Scaling-only",
    "container_migration_rl": "JCESM Migration-only",
    "cloud_container_marl_scaling": "JCESM (ours)",
    "gma": "GMA",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--users", type=int, required=True)
    parser.add_argument("--services", type=int, required=True)
    parser.add_argument("--workload", type=str, default="heavy")
    parser.add_argument("--bdc", type=float, default=0.4)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--gma-checkpoint", type=Path, default=None)
    parser.add_argument("--include-gma", action="store_true")
    parser.add_argument("--eval-temperature", type=float, default=0.5)
    parser.add_argument("--scene-seed", type=int, default=42)
    args = parser.parse_args()

    algos = list(ALL_ALGOS)
    if args.include_gma:
        algos.append("gma")

    needs_ckpt = {"cloud_container_marl_scaling", "cloud_scaling_rl", "container_migration_rl"}
    no_ckpt_algos = tuple(a for a in algos if a not in needs_ckpt and a != "gma")
    ckpt_algos = tuple(a for a in algos if a in needs_ckpt)
    gma_algos = ("gma",) if args.include_gma else ()

    all_rows = []

    eval_temp = float(args.eval_temperature)

    if no_ckpt_algos:
        cfg = Chapter4EvaluationConfig(
            dataset_root=REPO_ROOT / "data",
            num_edge_servers=args.nodes, num_users=args.users, num_services=args.services,
            workload_profile=args.workload, burst_duty_cycle=args.bdc,
            episode_time_ms=60_000, episodes=1, scene_seeds=(args.scene_seed,),
            scenario_profile="coupled", algorithms=no_ckpt_algos, checkpoint_path=None,
            eval_temperature=eval_temp,
        )
        rows, _ = Chapter4Evaluator(config=cfg).evaluate()
        all_rows.extend(rows)

    if ckpt_algos:
        for algo in ckpt_algos:
            cfg = Chapter4EvaluationConfig(
                dataset_root=REPO_ROOT / "data",
                num_edge_servers=args.nodes, num_users=args.users, num_services=args.services,
                workload_profile=args.workload, burst_duty_cycle=args.bdc,
                episode_time_ms=60_000, episodes=1, scene_seeds=(args.scene_seed,),
                scenario_profile="coupled", algorithms=(algo,),
                checkpoint_path=args.checkpoint,
                eval_temperature=eval_temp,
            )
            rows, _ = Chapter4Evaluator(config=cfg).evaluate()
            all_rows.extend(rows)

    if gma_algos:
        cfg = Chapter4EvaluationConfig(
            dataset_root=REPO_ROOT / "data",
            num_edge_servers=args.nodes, num_users=args.users, num_services=args.services,
            workload_profile=args.workload, burst_duty_cycle=args.bdc,
            episode_time_ms=60_000, episodes=1, scene_seeds=(args.scene_seed,),
            scenario_profile="coupled", algorithms=gma_algos,
            checkpoint_path=args.gma_checkpoint,
            eval_temperature=eval_temp,
        )
        rows, _ = Chapter4Evaluator(config=cfg).evaluate()
        all_rows.extend(rows)

    ranked = sorted(all_rows, key=lambda r: float(r["runtime_objective"]))
    print(f"\n{'='*120}")
    print(f"  {args.nodes}N/{args.users}U/{args.services}S  workload={args.workload}  bdc={args.bdc}")
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"{'='*120}")
    header = f"  {'#':<3} {'Algorithm':<30} {'Obj':>10} {'TO%':>7} {'AvgRT':>8} {'RTC':>10} {'Pull':>8} {'Inst':>5} {'Up':>4} {'Dn':>4} {'Mig':>4}"
    print(header)
    print("-" * len(header))
    for i, r in enumerate(ranked):
        name = DISPLAY.get(r["algorithm"], r["algorithm"])
        obj = float(r["runtime_objective"])
        to = float(r["timeout_rate"]) * 100
        rt = float(r["avg_response_time_ms"])
        rtc = float(r["resource_time_cost"])
        pull = float(r["image_pull_cost"])
        inst = float(r["num_instances"])
        up = float(r["scale_up_count"])
        dn = float(r["scale_down_count"])
        mig = float(r.get("migration_count", 0))
        print(f"  {i+1:<3} {name:<30} {obj:>10.0f} {to:>6.1f}% {rt:>8.0f} {rtc:>10.0f} {pull:>8.0f} {inst:>5.0f} {up:>4.0f} {dn:>4.0f} {mig:>4.0f}")


if __name__ == "__main__":
    main()
