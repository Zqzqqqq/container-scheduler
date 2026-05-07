"""Display algorithm comparison results in a formatted table."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def main():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        path = Path("results/ch4/comparison/chapter4_summary.json")

    if not path.exists():
        print(f"File not found: {path}")
        return

    data = json.loads(path.read_text(encoding="utf-8"))

    name_map = {
        "no_scaling": "No Scaling",
        "threshold_scaling": "Threshold",
        "threshold_scaling_with_migration": "Threshold+Mig",
        "greedy_cost": "Greedy Cost",
        "cloud_container_marl_scaling": "MARL (Ours)",
        "cloud_scaling_rl": "Cloud RL Only",
        "container_migration_rl": "Migration RL Only",
    }

    sep = "=" * 140
    line = "-" * 140
    print(sep)
    print("ALGORITHM COMPARISON - Chapter 4 Evaluation")
    print(sep)
    print(
        f"{'Algorithm':>18} | {'Succ%':>7} | {'TO%':>6} | {'AvgRT':>8} | "
        f"{'TotalCost':>10} | {'PullCst':>8} | {'ResCost':>10} | {'MigCst':>8} | "
        f"{'QoS':>3} | {'SU':>4} | {'SD':>4} | {'Mig':>4} | {'DeplQ':>6}"
    )
    print(line)

    for r in data:
        n = name_map.get(r["algorithm"], r["algorithm"])
        sr = float(r["success_rate"]) * 100
        tr = float(r["timeout_rate"]) * 100
        rt = float(r["avg_response_time_ms"])
        tc = float(r["total_operating_cost"])
        pc = float(r["image_pull_cost"])
        rc = float(r["resource_time_cost"])
        mc = float(r["migration_cost_total"])
        qf = int(float(r["qos_feasible"]))
        su = int(float(r["scale_up_count"]))
        sd = int(float(r["scale_down_count"]))
        mg = int(float(r["migration_count"]))
        dq = float(r["deployment_quality_mean"])
        print(
            f"{n:>18} | {sr:>6.1f}% | {tr:>5.1f}% | {rt:>8.1f} | "
            f"{tc:>10.1f} | {pc:>8.1f} | {rc:>10.1f} | {mc:>8.1f} | "
            f"{'Y' if qf else 'N':>3} | {su:>4} | {sd:>4} | {mg:>4} | {dq:>6.3f}"
        )

    print(line)

    marl = next((r for r in data if r["algorithm"] == "cloud_container_marl_scaling"), None)
    thresh = next((r for r in data if r["algorithm"] == "threshold_scaling"), None)
    thresh_mig = next((r for r in data if r["algorithm"] == "threshold_scaling_with_migration"), None)
    greedy = next((r for r in data if r["algorithm"] == "greedy_cost"), None)

    if marl and thresh:
        marl_cost = float(marl["total_operating_cost"])
        thresh_cost = float(thresh["total_operating_cost"])
        cost_diff = (marl_cost - thresh_cost) / thresh_cost * 100
        marl_pull = float(marl["image_pull_cost"])
        thresh_pull = float(thresh["image_pull_cost"])
        pull_diff = (marl_pull - thresh_pull) / thresh_pull * 100

        print()
        print("KEY FINDINGS:")
        print(f"  MARL vs Threshold total cost: {marl_cost:,.0f} vs {thresh_cost:,.0f} ({cost_diff:+.1f}%)")
        print(f"  MARL vs Threshold pull cost:  {marl_pull:,.0f} vs {thresh_pull:,.0f} ({pull_diff:+.1f}%)")
        print(f"  MARL vs Threshold avg RT:     {float(marl['avg_response_time_ms']):.0f}ms vs {float(thresh['avg_response_time_ms']):.0f}ms")

    if marl and thresh_mig:
        marl_cost = float(marl["total_operating_cost"])
        tm_cost = float(thresh_mig["total_operating_cost"])
        cost_diff = (marl_cost - tm_cost) / tm_cost * 100
        print(f"  MARL vs Thresh+Mig total cost: {marl_cost:,.0f} vs {tm_cost:,.0f} ({cost_diff:+.1f}%)")

    if marl and greedy:
        marl_cost = float(marl["total_operating_cost"])
        g_cost = float(greedy["total_operating_cost"])
        cost_diff = (marl_cost - g_cost) / g_cost * 100
        print(f"  MARL vs Greedy total cost:    {marl_cost:,.0f} vs {g_cost:,.0f} ({cost_diff:+.1f}%)")

    if marl:
        print(f"\n  MARL active migrations: {int(float(marl['migration_count']))}")
        print(f"  MARL image pull cost: {float(marl['image_pull_cost']):,.0f} (layer-aware placement)")


if __name__ == "__main__":
    main()
