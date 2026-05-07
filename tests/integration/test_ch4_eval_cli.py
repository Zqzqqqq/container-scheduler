import csv
import json
import subprocess
import sys
from pathlib import Path


def test_ch4_eval_cli_emits_json_and_csv_summary(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        "-m",
        "ch4.eval.cli",
        "--episodes",
        "1",
        "--algorithms",
        "no_scaling",
        "threshold_scaling",
        "cloud_container_marl_scaling",
        "--num-edge-servers",
        "8",
        "--num-users",
        "12",
        "--num-services",
        "4",
        "--output-dir",
        str(tmp_path),
    ]

    completed = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True, check=True)
    payload = json.loads(completed.stdout)

    assert len(payload["summary"]) == 3
    json_path = tmp_path / "chapter4_summary.json"
    csv_path = tmp_path / "chapter4_summary.csv"
    assert json_path.exists()
    assert csv_path.exists()

    rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert {row["algorithm"] for row in rows} == {"no_scaling", "threshold_scaling", "cloud_container_marl_scaling"}
    assert set(rows[0].keys()) == {
        "algorithm",
        "episodes",
        "success_rate",
        "timeout_rate",
        "avg_response_time_ms",
        "num_instances",
        "image_pull_cost",
        "resource_cost",
        "resource_time_cost",
        "migration_cost_total",
        "total_operating_cost",
        "resource_footprint_final",
        "qos_feasible",
        "lyapunov_queue_mean",
        "lyapunov_queue_max",
        "temporal_pressure_mean",
        "spatial_imbalance_mean",
        "deployment_quality_mean",
        "scale_up_count",
        "scale_down_count",
        "migration_count",
        "estimated_reconfiguration_cost",
    }

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert {row["algorithm"] for row in parsed} == {"no_scaling", "threshold_scaling", "cloud_container_marl_scaling"}


def test_ch4_eval_cli_passes_reward_tuning_overrides(monkeypatch, tmp_path):
    from ch4.eval import cli as eval_cli
    from pathlib import Path
    from types import SimpleNamespace

    captured = {}

    class _StubEvaluator:
        def __init__(self, *, config):
            captured["config"] = config

        def evaluate(self):
            return ([], {})

    monkeypatch.setattr(eval_cli, "Chapter4Evaluator", _StubEvaluator)
    monkeypatch.setattr(
        eval_cli,
        "build_parser",
        lambda: SimpleNamespace(
            parse_args=lambda: SimpleNamespace(
                dataset_root=Path("data"),
                episodes=1,
                algorithms=["cloud_container_marl_scaling"],
                seed=42,
                num_edge_servers=8,
                num_users=12,
                num_services=4,
                output_dir=tmp_path,
                checkpoint_path=None,
                response_time_target_ms=150.0,
                response_time_weight=2.0,
                resource_time_cost_weight=0.01,
                pull_cost_weight=0.02,
                migration_cost_weight=0.05,
                cloud_resource_penalty_weight=0.2,
                cloud_pull_penalty_weight=0.1,
                cloud_action_penalty_weight=0.05,
                container_locality_gain_weight=0.8,
                container_migration_penalty_weight=0.2,
                container_action_penalty_weight=0.03,
            )
        ),
    )

    eval_cli.main()

    assert captured["config"].response_time_target_ms == 150.0
    assert captured["config"].response_time_weight == 2.0
    assert captured["config"].resource_time_cost_weight == 0.01
    assert captured["config"].pull_cost_weight == 0.02
    assert captured["config"].migration_cost_weight == 0.05
    assert captured["config"].cloud_resource_penalty_weight == 0.2
    assert captured["config"].cloud_pull_penalty_weight == 0.1
    assert captured["config"].cloud_action_penalty_weight == 0.05
    assert captured["config"].container_locality_gain_weight == 0.8
    assert captured["config"].container_migration_penalty_weight == 0.2
    assert captured["config"].container_action_penalty_weight == 0.03
