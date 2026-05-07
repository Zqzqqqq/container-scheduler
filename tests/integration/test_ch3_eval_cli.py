import csv
import json
import subprocess
import sys
from pathlib import Path


def test_ch3_eval_cli_emits_json_and_csv_summary(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        "-m",
        "ch3.eval.cli",
        "--episodes",
        "1",
        "--algorithms",
        "random",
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
    assert payload["summary"]

    json_path = tmp_path / "chapter3_summary.json"
    csv_path = tmp_path / "chapter3_summary.csv"
    assert json_path.exists()
    assert csv_path.exists()

    rows = json.loads(json_path.read_text(encoding="utf-8"))
    assert rows[0]["algorithm"] == "random"
    assert set(rows[0].keys()) == {
        "algorithm",
        "episodes",
        "success_sla_feasible",
        "success_gap",
        "latency_gap",
        "latency_violation_rate",
        "normalized_latency",
        "secondary_objective_score",
        "normalized_image_cost",
        "normalized_resource_cost",
        "runtime_objective",
        "runtime_objective_std",
        "success_rate",
        "success_rate_std",
        "avg_response_time_ms",
        "avg_response_time_ms_std",
        "image_pull_cost",
        "image_pull_cost_std",
        "resource_cost",
        "resource_cost_std",
    }

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        parsed = list(csv.DictReader(handle))
    assert parsed[0]["algorithm"] == "random"


def test_ch3_eval_cli_supports_rsdql_paper(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        "-m",
        "ch3.eval.cli",
        "--episodes",
        "1",
        "--algorithms",
        "rsdql_paper",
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

    assert payload["summary"][0]["algorithm"] == "rsdql_paper"


def test_ch3_eval_cli_supports_gnndrl_paper(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        "-m",
        "ch3.eval.cli",
        "--episodes",
        "1",
        "--algorithms",
        "gnndrl_paper",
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

    assert payload["summary"][0]["algorithm"] == "gnndrl_paper"
