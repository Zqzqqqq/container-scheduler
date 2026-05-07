"""Sweep num_users and burst_duty_cycle for a given scale to find sweet spot.

Sweet spot criteria:
  - threshold_scaling_with_migration should beat threshold_scaling (migration adds value)
  - threshold_scaling should beat no_scaling significantly (scaling adds value)
  - Neither alone is as good as combining both
  - no_scaling TO% > 15% (enough pressure)
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ch4.configs import Chapter4EvaluationConfig
from ch4.eval.evaluator import Chapter4Evaluator

REPO_ROOT = Path(__file__).resolve().parents[2]

QUICK_ALGOS = (
    "no_scaling",
    "threshold_scaling",
    "threshold_scaling_with_migration",
    "greedy_cost",
    "trajectory_dependency_hgs",
)


def run_one(*, num_edge_servers, num_users, num_services, bdc, workload="heavy"):
    cfg = Chapter4EvaluationConfig(
        dataset_root=REPO_ROOT / "data",
        num_edge_servers=num_edge_servers,
        num_users=num_users,
        num_services=num_services,
        workload_profile=workload,
        burst_duty_cycle=bdc,
        episode_time_ms=60_000,
        episodes=1,
        scene_seeds=(42,),
        scenario_profile="coupled",
        algorithms=QUICK_ALGOS,
        checkpoint_path=None,
    )
    rows, _ = Chapter4Evaluator(config=cfg).evaluate()
    by_algo = {r["algorithm"]: r for r in rows}
    return by_algo


def print_summary(label, by_algo):
    ranked = sorted(by_algo.values(), key=lambda r: float(r.get("runtime_objective", 1e9)))
    print(f"\n=== {label} ===")
    for i, r in enumerate(ranked):
        a = r["algorithm"]
        obj = float(r["runtime_objective"])
        to = float(r["timeout_rate"]) * 100
        inst = float(r["num_instances"])
        mig = float(r.get("migration_count", 0))
        up = float(r.get("scale_up_count", 0))
        dn = float(r.get("scale_down_count", 0))
        print(f"  #{i+1} {a:<40} Obj={obj:>8.0f}  TO={to:>5.1f}%  Inst={inst:>3.0f}  Up={up:>3.0f} Dn={dn:>3.0f} Mig={mig:>3.0f}")

    ns = float(by_algo.get("no_scaling", {}).get("timeout_rate", 0)) * 100
    ts = float(by_algo.get("threshold_scaling", {}).get("runtime_objective", 1e9))
    tm = float(by_algo.get("threshold_scaling_with_migration", {}).get("runtime_objective", 1e9))
    hgs = float(by_algo.get("trajectory_dependency_hgs", {}).get("runtime_objective", 1e9))
    ns_obj = float(by_algo.get("no_scaling", {}).get("runtime_objective", 1e9))
    scaling_gain = ns_obj - ts
    migration_gain = ts - tm
    hgs_to = float(by_algo.get("trajectory_dependency_hgs", {}).get("timeout_rate", 0)) * 100
    ts_to = float(by_algo.get("threshold_scaling", {}).get("timeout_rate", 0)) * 100
    print(f"  [Analysis] no_scaling TO%={ns:.1f}%  scaling_gain={scaling_gain:.0f}  "
          f"migration_gain={migration_gain:.0f}  HGS_TO%={hgs_to:.1f}%  TS_TO%={ts_to:.1f}%")
    good = ns > 15 and scaling_gain > 500 and hgs_to > 3
    print(f"  [Sweet?] {'YES' if good else 'NO'} (need: ns_TO>15%, scaling_gain>500, hgs_TO>3%)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=10)
    parser.add_argument("--services", type=int, default=8)
    parser.add_argument("--users", type=int, nargs="+", default=[350, 400, 450, 500])
    parser.add_argument("--bdc", type=float, nargs="+", default=[0.3, 0.4, 0.5])
    args = parser.parse_args()

    for users in args.users:
        for bdc in args.bdc:
            label = f"{args.nodes}N/{users}U/{args.services}S heavy bdc={bdc}"
            by_algo = run_one(
                num_edge_servers=args.nodes,
                num_users=users,
                num_services=args.services,
                bdc=bdc,
            )
            print_summary(label, by_algo)


if __name__ == "__main__":
    main()
