from __future__ import annotations

import csv
from pathlib import Path


def test_generate_training_report_with_minimal_metrics(tmp_path):
    from ch4.reports.training_report import generate_training_report

    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.csv"
    with metrics_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "episode",
                "success_rate",
                "timeout_rate",
                "avg_response_time_ms",
                "total_operating_cost",
                "qos_feasible",
                "lyapunov_queue_mean",
                "deployment_quality_mean",
                "scale_up_count",
                "scale_down_count",
                "migration_count",
                "team_reward_mean",
                "cloud_reward_mean",
                "container_reward_mean",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "episode": 1,
                "success_rate": 1.0,
                "timeout_rate": 0.0,
                "avg_response_time_ms": 25.0,
                "total_operating_cost": 100.0,
                "qos_feasible": 1.0,
                "lyapunov_queue_mean": 0.0,
                "deployment_quality_mean": 0.5,
                "scale_up_count": 1.0,
                "scale_down_count": 0.0,
                "migration_count": 0.0,
                "team_reward_mean": 1.0,
                "cloud_reward_mean": 0.8,
                "container_reward_mean": 1.2,
            }
        )

    written = generate_training_report(run_dir)

    assert written["training_curves_png"].exists()
    assert written["eval_curves_png"].exists()
    assert written["report_md"].exists()
    assert written["report_html"].exists()

