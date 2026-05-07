from __future__ import annotations

import csv
from pathlib import Path


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_generate_training_report_writes_expected_artifacts(tmp_path):
    from ch3.reports.training_report import generate_training_report

    metrics_rows = [
        {
            "episode": 1,
            "algorithm": "ts_gat_dql",
            "episode_reward": -6.0,
            "instance_loss": 1.2,
            "node_loss": 0.8,
            "success_rate": 0.70,
            "avg_response_time_ms": 160.0,
            "runtime_objective": 42.0,
            "secondary_objective_score": 1.25,
            "image_pull_cost": 14.0,
            "resource_cost": 8.0,
            "epsilon": 0.90,
            "phase1_buffer_size": 4,
            "phase2_buffer_size": 6,
        },
        {
            "episode": 2,
            "algorithm": "ts_gat_dql",
            "episode_reward": -4.0,
            "instance_loss": 0.9,
            "node_loss": 0.6,
            "success_rate": 0.82,
            "avg_response_time_ms": 130.0,
            "runtime_objective": 33.0,
            "secondary_objective_score": 0.95,
            "image_pull_cost": 10.0,
            "resource_cost": 7.0,
            "epsilon": 0.75,
            "phase1_buffer_size": 8,
            "phase2_buffer_size": 10,
        },
    ]
    eval_rows = [
        {
            "episode": 1,
            "scene_seed_batch": "142,143",
            "eval_success_sla_feasible": 0.0,
            "eval_success_rate": 0.81,
            "eval_latency_violation_rate": 0.30,
            "eval_avg_response_time_ms": 145.0,
            "eval_runtime_objective": 36.0,
            "eval_secondary_objective_score": 1.10,
            "eval_image_pull_cost": 13.0,
            "eval_resource_cost": 7.5,
        },
        {
            "episode": 2,
            "scene_seed_batch": "142,143",
            "eval_success_sla_feasible": 1.0,
            "eval_success_rate": 0.98,
            "eval_latency_violation_rate": 0.02,
            "eval_avg_response_time_ms": 92.0,
            "eval_runtime_objective": 21.0,
            "eval_secondary_objective_score": 0.72,
            "eval_image_pull_cost": 8.0,
            "eval_resource_cost": 6.0,
        },
    ]
    _write_csv(tmp_path / "metrics.csv", metrics_rows)
    _write_csv(tmp_path / "eval_history.csv", eval_rows)

    written = generate_training_report(tmp_path)

    assert written["training_curves_png"].exists()
    assert written["eval_curves_png"].exists()
    assert written["report_md"].exists()
    assert written["report_html"].exists()
    assert written["report_index_json"].exists()
    report_md = written["report_md"].read_text(encoding="utf-8")
    assert "Best eval episode" in report_md
    assert "reward" in report_md.lower()


def test_generate_training_report_handles_missing_algorithm_specific_columns(tmp_path):
    from ch3.reports.training_report import generate_training_report

    _write_csv(
        tmp_path / "metrics.csv",
        [
            {
                "episode": 1,
                "algorithm": "gnndrl_paper",
                "avg_reward": 1.4,
                "actor_loss": 0.8,
                "critic_loss": 0.5,
                "success_ratio": 0.65,
                "runtime_objective": 28.0,
                "resource_utilization": 0.55,
                "unbalance_degree": 0.20,
                "epsilon": 0.95,
            }
        ],
    )
    _write_csv(
        tmp_path / "eval_history.csv",
        [
            {
                "episode": 1,
                "scene_seed_batch": "142",
                "eval_success_sla_feasible": 0.0,
                "eval_success_rate": 0.60,
                "eval_runtime_objective": 30.0,
            }
        ],
    )

    written = generate_training_report(tmp_path)

    assert written["training_curves_png"].exists()
    assert written["eval_curves_png"].exists()


def test_generate_training_report_mentions_missing_eval_history(tmp_path):
    from ch3.reports.training_report import generate_training_report

    _write_csv(
        tmp_path / "metrics.csv",
        [
            {
                "episode": 1,
                "algorithm": "rsdql_paper",
                "episode_reward": 2.0,
                "loss": 0.4,
                "success_rate": 0.75,
                "avg_response_time_ms": 110.0,
                "runtime_objective": 24.0,
                "image_pull_cost": 9.0,
                "resource_cost": 5.0,
                "epsilon": 0.80,
            }
        ],
    )
    _write_csv(tmp_path / "eval_history.csv", [])

    written = generate_training_report(tmp_path)

    report_md = written["report_md"].read_text(encoding="utf-8")
    assert "No evaluation history was recorded" in report_md
