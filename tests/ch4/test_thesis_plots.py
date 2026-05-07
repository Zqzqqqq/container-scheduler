from __future__ import annotations

import csv
from pathlib import Path


def _write_summary(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_generate_thesis_figures_writes_expected_outputs(tmp_path: Path):
    from ch4.reports.thesis_plots import generate_thesis_figures

    summary_rows = [
        {
            "algorithm": "cloud_container_marl_scaling",
            "success_rate": 0.98,
            "avg_response_time_ms": 560.0,
            "timeout_rate": 0.02,
            "qos_feasible": 1.0,
            "num_instances": 37.4,
            "estimated_reconfiguration_cost": 1287.9,
            "total_operating_cost": 16731.3,
            "scale_up_count": 25.4,
            "scale_down_count": 0.0,
            "migration_count": 45.8,
        },
        {
            "algorithm": "threshold_scaling_with_migration",
            "success_rate": 0.97,
            "avg_response_time_ms": 1023.4,
            "timeout_rate": 0.03,
            "qos_feasible": 1.0,
            "num_instances": 16.6,
            "estimated_reconfiguration_cost": 999.9,
            "total_operating_cost": 11555.3,
            "scale_up_count": 48.0,
            "scale_down_count": 43.4,
            "migration_count": 37.8,
        },
        {
            "algorithm": "threshold_scaling",
            "success_rate": 0.97,
            "avg_response_time_ms": 1030.8,
            "timeout_rate": 0.03,
            "qos_feasible": 1.0,
            "num_instances": 17.0,
            "estimated_reconfiguration_cost": 324.9,
            "total_operating_cost": 10554.2,
            "scale_up_count": 48.0,
            "scale_down_count": 43.0,
            "migration_count": 0.0,
        },
        {
            "algorithm": "greedy_cost",
            "success_rate": 0.96,
            "avg_response_time_ms": 1182.8,
            "timeout_rate": 0.03,
            "qos_feasible": 1.0,
            "num_instances": 15.2,
            "estimated_reconfiguration_cost": 617.3,
            "total_operating_cost": 10034.9,
            "scale_up_count": 34.8,
            "scale_down_count": 31.6,
            "migration_count": 0.0,
        },
        {
            "algorithm": "no_scaling",
            "success_rate": 0.68,
            "avg_response_time_ms": 2217.1,
            "timeout_rate": 0.32,
            "qos_feasible": 0.0,
            "num_instances": 12.0,
            "estimated_reconfiguration_cost": 0.0,
            "total_operating_cost": 6562.6,
            "scale_up_count": 0.0,
            "scale_down_count": 0.0,
            "migration_count": 0.0,
        },
    ]
    small_rows = [{**row, "avg_response_time_ms": float(row["avg_response_time_ms"]) * 0.8, "num_instances": float(row["num_instances"]) * 0.8} for row in summary_rows]
    large_rows = [{**row, "avg_response_time_ms": float(row["avg_response_time_ms"]) * 1.2, "num_instances": float(row["num_instances"]) * 1.2} for row in summary_rows]

    standard_csv = tmp_path / "standard" / "chapter4_summary.csv"
    small_csv = tmp_path / "small" / "chapter4_summary.csv"
    large_csv = tmp_path / "large" / "chapter4_summary.csv"
    _write_summary(standard_csv, summary_rows)
    _write_summary(small_csv, small_rows)
    _write_summary(large_csv, large_rows)

    outputs = generate_thesis_figures(
        standard_summary_csv=standard_csv,
        scale_summary_csvs={
            "small": small_csv,
            "standard": standard_csv,
            "large": large_csv,
        },
        output_dir=tmp_path / "images",
    )

    assert set(outputs) == {
        "ch4_01_standard_qos.png",
        "ch4_02_standard_cost.png",
        "ch4_03_scalability.png",
        "ch4_04_actions_breakdown.png",
    }
    for output_path in outputs.values():
        assert output_path.exists()
