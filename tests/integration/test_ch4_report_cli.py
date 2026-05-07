from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


def test_ch4_report_cli_rebuilds_report_from_run_dir(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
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
                "avg_response_time_ms": 40.0,
                "total_operating_cost": 150.0,
                "qos_feasible": 1.0,
                "lyapunov_queue_mean": 0.0,
                "deployment_quality_mean": 0.55,
                "scale_up_count": 2.0,
                "scale_down_count": 0.0,
                "migration_count": 1.0,
                "team_reward_mean": 1.0,
                "cloud_reward_mean": 0.9,
                "container_reward_mean": 1.1,
            }
        )

    with (run_dir / "eval_history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("episode", "scene_seed_batch", "eval_success_rate", "eval_timeout_rate", "eval_avg_response_time_ms"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "episode": 1,
                "scene_seed_batch": "142",
                "eval_success_rate": 1.0,
                "eval_timeout_rate": 0.0,
                "eval_avg_response_time_ms": 35.0,
            }
        )

    completed = subprocess.run(
        [sys.executable, "-m", "ch4.reports.cli", "--run-dir", str(run_dir)],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(completed.stdout)

    assert Path(payload["written"]["training_curves_png"]).exists()
    assert Path(payload["written"]["eval_curves_png"]).exists()
    assert Path(payload["written"]["report_html"]).exists()
    assert Path(payload["written"]["report_md"]).exists()
