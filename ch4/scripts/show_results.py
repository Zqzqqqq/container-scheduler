"""Quick script to display training results in a readable table."""
from __future__ import annotations

import csv
import sys
from pathlib import Path


def main():
    if len(sys.argv) > 1:
        metrics_path = Path(sys.argv[1])
    else:
        model_root = Path(__file__).resolve().parents[2] / "models" / "ch4" / "cloud_container_marl_scaling"
        runs = sorted(model_root.iterdir(), reverse=True) if model_root.exists() else []
        if not runs:
            print("No training runs found.")
            return
        metrics_path = runs[0] / "metrics.csv"

    if not metrics_path.exists():
        print(f"File not found: {metrics_path}")
        return

    rows = list(csv.DictReader(metrics_path.open(encoding="utf-8")))
    if not rows:
        print("No data rows found.")
        return

    header = (
        f"{'Ep':>3} | {'Succ%':>6} | {'TO%':>6} | {'AvgRT':>8} | "
        f"{'TotCost':>9} | {'PullCst':>9} | {'ResCst':>9} | {'MigCst':>9} | "
        f"{'SU':>3} | {'SD':>3} | {'Mig':>4} | {'TeamRwd':>9} | {'LayerBon':>9}"
    )
    sep = "-" * len(header)

    print("=" * len(header))
    print(f"TRAINING RESULTS - {len(rows)} episodes")
    print(f"Source: {metrics_path}")
    print("=" * len(header))
    print(header)
    print(sep)

    for r in rows:
        ep = int(r["episode"])
        sr = float(r["success_rate"]) * 100
        tr = float(r["timeout_rate"]) * 100
        rt = float(r["avg_response_time_ms"])
        tc = float(r["total_operating_cost"])
        pc = float(r["image_pull_cost"])
        rc = float(r["resource_time_cost"])
        mc = float(r["migration_cost_total"])
        su = int(float(r["scale_up_count"]))
        sd = int(float(r["scale_down_count"]))
        mg = int(float(r["migration_count"]))
        rw = float(r.get("team_reward_mean") or 0)
        lb = float(r.get("layer_bonus_mean") or 0)
        print(
            f"{ep:>3} | {sr:>5.1f}% | {tr:>5.1f}% | {rt:>8.1f} | "
            f"{tc:>9.1f} | {pc:>9.1f} | {rc:>9.1f} | {mc:>9.1f} | "
            f"{su:>3} | {sd:>3} | {mg:>4} | {rw:>9.2f} | {lb:>9.4f}"
        )

    print(sep)
    last = rows[-1]
    print(f"\nFinal episode summary:")
    print(f"  QoS feasible: {float(last.get('qos_feasible', 0)):.0f}")
    print(f"  Deployment quality mean: {float(last.get('deployment_quality_mean', 0)):.3f}")
    print(f"  Lyapunov queue mean: {float(last.get('lyapunov_queue_mean', 0)):.3f}")
    print(f"  Response virtual queue mean: {float(last.get('response_virtual_queue_mean', 0)):.3f}")

    has_central = last.get("central_actor_loss_mean")
    has_container = last.get("container_actor_loss_mean")
    if has_central:
        print(f"\n  Central agent - actor_loss: {float(has_central):.4f}, "
              f"critic_loss: {float(last.get('central_critic_loss_mean', 0)):.1f}, "
              f"entropy: {float(last.get('central_entropy_mean', 0)):.3f}")
    if has_container:
        print(f"  Container agent - actor_loss: {float(has_container):.4f}, "
              f"critic_loss: {float(last.get('container_critic_loss_mean', 0)):.1f}, "
              f"entropy: {float(last.get('container_entropy_mean', 0)):.3f}")


if __name__ == "__main__":
    main()
