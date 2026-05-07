import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


ENV_PYTHON = Path.home() / ".conda" / "envs" / "container-scheduler" / "python.exe"


@pytest.mark.skipif(not ENV_PYTHON.exists(), reason="container-scheduler env is unavailable")
def test_tsgatdql_training_and_evaluation_smoke(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    model_dir = tmp_path / "models"
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    train_cmd = [
        str(ENV_PYTHON),
        "-m",
        "ch3.train.tsgatdql",
        "--episodes",
        "2",
        "--warmup-episodes",
        "3",
        "--train-seeds",
        "42",
        "43",
        "--eval-seeds",
        "142",
        "--num-edge-servers",
        "8",
        "--num-users",
        "12",
        "--num-services",
        "4",
        "--model-dir",
        str(model_dir),
    ]
    trained = subprocess.run(train_cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    payload = json.loads(trained.stdout)
    checkpoint = Path(payload["best_checkpoint"])
    assert checkpoint.exists()
    assert payload["warmup_episodes"] == 3
    assert payload["seed_episode_counts"] == {"42": 1, "43": 1}
    assert payload["training_rows"][0]["warmup_active"] is True
    assert payload["training_rows"][1]["warmup_active"] is True
    assert "phase1_heuristic_demands" in payload["training_rows"][0]
    assert "phase1_actions" in payload["training_rows"][0]
    assert "phase1_avg_image_delta" in payload["training_rows"][0]
    assert "phase1_avg_resource_delta" in payload["training_rows"][0]
    assert "episode 1/2 train_seed=42 seed_count=1 warmup_active=True" in trained.stderr
    assert "episode 2/2 train_seed=43 seed_count=1 warmup_active=True" in trained.stderr

    eval_cmd = [
        str(ENV_PYTHON),
        "-m",
        "ch3.eval.cli",
        "--algorithms",
        "ts_gat_dql",
        "--model-path",
        str(checkpoint),
        "--scene-seeds",
        "142",
        "143",
        "--num-edge-servers",
        "8",
        "--num-users",
        "12",
        "--num-services",
        "4",
        "--output-dir",
        str(tmp_path / "eval"),
    ]
    evaluated = subprocess.run(eval_cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    eval_payload = json.loads(evaluated.stdout)

    assert eval_payload["summary"][0]["algorithm"] == "ts_gat_dql"
    assert "success_sla_feasible" in eval_payload["summary"][0]
    assert "secondary_objective_score" in eval_payload["summary"][0]
    assert "runtime_objective_std" in eval_payload["summary"][0]


@pytest.mark.skipif(not ENV_PYTHON.exists(), reason="container-scheduler env is unavailable")
def test_rsdql_paper_training_and_evaluation_smoke(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    model_dir = tmp_path / "models"
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    train_cmd = [
        str(ENV_PYTHON),
        "-m",
        "ch3.train.rsdql_paper",
        "--episodes",
        "2",
        "--warmup-episodes",
        "3",
        "--train-seeds",
        "42",
        "43",
        "--eval-seeds",
        "142",
        "--num-edge-servers",
        "8",
        "--num-users",
        "12",
        "--num-services",
        "4",
        "--model-dir",
        str(model_dir),
    ]
    trained = subprocess.run(train_cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    payload = json.loads(trained.stdout)
    checkpoint = Path(payload["best_checkpoint"])
    assert checkpoint.exists()
    assert payload["warmup_episodes"] == 3
    assert payload["seed_episode_counts"] == {"42": 1, "43": 1}
    assert "episode 1/2 train_seed=42 seed_count=1 warmup_active=True" in trained.stderr
    assert "episode 2/2 train_seed=43 seed_count=1 warmup_active=True" in trained.stderr

    eval_cmd = [
        str(ENV_PYTHON),
        "-m",
        "ch3.eval.cli",
        "--algorithms",
        "rsdql_paper",
        "--model-path",
        str(checkpoint),
        "--scene-seeds",
        "142",
        "143",
        "--num-edge-servers",
        "8",
        "--num-users",
        "12",
        "--num-services",
        "4",
        "--output-dir",
        str(tmp_path / "eval"),
    ]
    evaluated = subprocess.run(eval_cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    eval_payload = json.loads(evaluated.stdout)

    assert eval_payload["summary"][0]["algorithm"] == "rsdql_paper"
    assert "runtime_objective_std" in eval_payload["summary"][0]


@pytest.mark.skipif(not ENV_PYTHON.exists(), reason="container-scheduler env is unavailable")
def test_gnndrl_paper_training_and_evaluation_smoke(tmp_path):
    repo_root = Path(__file__).resolve().parents[2]
    model_dir = tmp_path / "models"
    env = dict(os.environ)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"

    train_cmd = [
        str(ENV_PYTHON),
        "-m",
        "ch3.train.gnndrl_paper",
        "--episodes",
        "2",
        "--warmup-episodes",
        "1",
        "--train-seeds",
        "42",
        "43",
        "--eval-seeds",
        "142",
        "--num-edge-servers",
        "8",
        "--num-users",
        "12",
        "--num-services",
        "4",
        "--episode-horizon",
        "5",
        "--arrival-rate-lambda",
        "1",
        "--num-workers",
        "2",
        "--model-dir",
        str(model_dir),
    ]
    trained = subprocess.run(train_cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    payload = json.loads(trained.stdout)
    checkpoint = Path(payload["best_checkpoint"])
    assert checkpoint.exists()
    assert payload["warmup_episodes"] == 1
    assert payload["num_workers"] == 2
    assert "episode 1/2 worker=0" in trained.stderr

    eval_cmd = [
        str(ENV_PYTHON),
        "-m",
        "ch3.eval.cli",
        "--algorithms",
        "gnndrl_paper",
        "--model-path",
        str(checkpoint),
        "--scene-seeds",
        "142",
        "143",
        "--num-edge-servers",
        "8",
        "--num-users",
        "12",
        "--num-services",
        "4",
        "--output-dir",
        str(tmp_path / "eval"),
    ]
    evaluated = subprocess.run(eval_cmd, cwd=repo_root, env=env, capture_output=True, text=True, check=True)
    eval_payload = json.loads(evaluated.stdout)

    assert eval_payload["summary"][0]["algorithm"] == "gnndrl_paper"
    assert "runtime_objective_std" in eval_payload["summary"][0]
