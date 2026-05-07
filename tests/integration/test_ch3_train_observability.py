from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def _make_eval_summary(episode: int) -> dict[str, float | int | str]:
    return {
        "algorithm": "stub",
        "episodes": 1,
        "success_sla_feasible": 1.0 if episode >= 2 else 0.0,
        "success_gap": 0.0,
        "latency_gap": 0.0,
        "latency_violation_rate": 0.0 if episode >= 2 else 0.2,
        "normalized_latency": 0.9,
        "secondary_objective_score": 0.6 if episode >= 2 else 0.8,
        "normalized_image_cost": 0.3,
        "normalized_resource_cost": 0.2,
        "runtime_objective": 18.0 if episode >= 2 else 24.0,
        "success_rate": 0.99 if episode >= 2 else 0.91,
        "avg_response_time_ms": 88.0 if episode >= 2 else 112.0,
        "image_pull_cost": 7.0,
        "resource_cost": 5.0,
    }


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


class _StubEvaluator:
    call_count = 0

    def __init__(self, *, config):
        self.config = config

    def evaluate(self, algorithms=None):
        _ = algorithms
        type(self).call_count += 1
        return [_make_eval_summary(type(self).call_count)]


class _StubRunner:
    def run(self, scene, algorithm, post_episode_hook=None):
        _ = scene
        _ = post_episode_hook
        episode = algorithm.current_episode_index + 1
        algorithm.last_training_summary = algorithm.build_training_summary(episode)
        return SimpleNamespace(success_rate=0.9, avg_response_time_ms=100.0)


class _StubCheckpointingAlgorithm:
    name = "stub"

    def __init__(self, config):
        self.config = config
        self.current_episode_index = 0
        self.current_scene_seed = 0
        self.last_training_summary = None
        self.last_eval_summary = None
        self.best_eval_summary = None
        self.best_eval_runtime_objective = float("inf")
        self.epsilon = 0.9

    def prepare_episode(self, *, scene_seed: int, training: bool, episode_index: int = 0) -> None:
        _ = training
        self.current_scene_seed = scene_seed
        self.current_episode_index = episode_index

    def record_eval_summary(self, summary):
        self.last_eval_summary = dict(summary)
        if self.best_eval_summary is None or float(summary["runtime_objective"]) < float(self.best_eval_summary["runtime_objective"]):
            self.best_eval_summary = dict(summary)
            self.best_eval_runtime_objective = float(summary["runtime_objective"])

    def save_checkpoint(self, path, **kwargs):
        _ = kwargs
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_text("{}", encoding="utf-8")
        return checkpoint_path


class _StubTSGATDQLAlgorithm(_StubCheckpointingAlgorithm):
    name = "ts_gat_dql"

    def build_training_summary(self, episode: int) -> dict[str, object]:
        return {
            "scene_seed": self.current_scene_seed,
            "scene_fingerprint": f"scene-{episode}",
            "episode_reward": -6.0 + episode,
            "success_sla_feasible": 1.0 if episode >= 2 else 0.0,
            "secondary_objective_score": 1.2 - 0.1 * episode,
            "runtime_objective": 35.0 - episode,
            "success_rate": 0.80 + 0.05 * episode,
            "avg_response_time_ms": 130.0 - 5.0 * episode,
            "image_pull_cost": 14.0 - episode,
            "resource_cost": 8.0 - 0.5 * episode,
            "load_std": 0.2,
            "instance_loss": 1.0 - 0.1 * episode,
            "node_loss": 0.8 - 0.1 * episode,
            "epsilon": self.epsilon,
            "warmup_active": False,
            "phase1_buffer_size": 5 + episode,
            "phase2_buffer_size": 8 + episode,
            "phase1_heuristic_demands": [2, 1],
            "phase1_actions": [1, 2],
            "phase1_avg_image_delta": -0.4,
            "phase1_avg_resource_delta": -0.2,
        }


class _StubRSDQLAlgorithm(_StubCheckpointingAlgorithm):
    name = "rsdql_paper"

    def build_training_summary(self, episode: int) -> dict[str, object]:
        return {
            "scene_seed": self.current_scene_seed,
            "scene_fingerprint": f"scene-{episode}",
            "episode_reward": 4.0 + episode,
            "joint_cost": 10.0 - episode,
            "communication_cost": 3.0,
            "usage_variance": 0.4,
            "runtime_objective": 27.0 - episode,
            "success_rate": 0.84 + 0.03 * episode,
            "avg_response_time_ms": 118.0 - 4.0 * episode,
            "image_pull_cost": 9.0 - episode,
            "resource_cost": 5.0 - 0.2 * episode,
            "epsilon": self.epsilon,
            "loss": 0.6 - 0.1 * episode,
            "warmup_active": False,
            "buffer_size": 12 + episode,
        }


class _StubBenchmarkAdapter:
    def build_training_benchmark(self, scene, benchmark_seed: int):
        _ = scene
        _ = benchmark_seed
        return SimpleNamespace(arrivals=())


class _StubGNNDRLAlgorithm(_StubCheckpointingAlgorithm):
    name = "gnndrl_paper"

    def __init__(self, config):
        super().__init__(config)
        self.adapter = _StubBenchmarkAdapter()

    def _ensure_networks(self, *, num_nodes: int):
        _ = num_nodes


class _StubOptimizer:
    def state_dict(self):
        return {"optimizer": "stub"}


def _patch_common(monkeypatch, training_module, algorithm_type):
    monkeypatch.setattr(training_module, "Chapter3PlacementEvaluator", _StubEvaluator)
    monkeypatch.setattr(training_module, "SimulationRunner", lambda: _StubRunner(), raising=False)
    monkeypatch.setattr(training_module, algorithm_type, getattr(training_module, algorithm_type), raising=False)


@pytest.mark.parametrize(
    ("module_name", "config_name", "algorithm_attr", "algorithm_cls"),
    [
        ("ch3.train.tsgatdql", "Chapter3TSGATDQLConfig", "Chapter3TSGATDQLPlacementAlgorithm", _StubTSGATDQLAlgorithm),
        ("ch3.train.rsdql_paper", "Chapter3RSDQLPaperConfig", "Chapter3RSDQLPaperPlacementAlgorithm", _StubRSDQLAlgorithm),
        ("ch3.train.gnndrl_paper", "Chapter3GNNDRLPaperConfig", "Chapter3GNNDRLPaperPlacementAlgorithm", _StubGNNDRLAlgorithm),
    ],
)
def test_run_training_writes_observation_artifacts(monkeypatch, tmp_path, module_name, config_name, algorithm_attr, algorithm_cls):
    training_module = importlib.import_module(module_name)
    config_module = importlib.import_module("ch3.configs")
    config_cls = getattr(config_module, config_name)
    repo_root = Path(__file__).resolve().parents[2]

    monkeypatch.setattr(training_module, "Chapter3PlacementEvaluator", _StubEvaluator)
    monkeypatch.setattr(training_module, algorithm_attr, algorithm_cls)

    if module_name != "ch3.train.gnndrl_paper":
        monkeypatch.setattr(training_module, "SimulationRunner", lambda: _StubRunner())
    else:
        monkeypatch.setattr(training_module, "_create_optimizer", lambda master, config: _StubOptimizer())
        monkeypatch.setattr(training_module, "_clone_worker", lambda **kwargs: object())
        monkeypatch.setattr(
            training_module,
            "_run_worker_round",
            lambda **kwargs: {
                "num_services": 3,
                "success_ratio": 0.78,
                "avg_reward": 1.6,
                "resource_utilization": 0.55,
                "unbalance_degree": 0.22,
                "actor_loss": 0.7,
                "critic_loss": 0.4,
            },
        )

    config = config_cls(
        dataset_root=repo_root / "data",
        num_edge_servers=4,
        num_users=12,
        num_services=4,
        episodes=2,
        train_seeds=(42, 43),
        eval_seeds=(142,),
        eval_interval=1,
        warmup_episodes=0,
        model_dir=tmp_path / "models",
    )

    payload = training_module.run_training(config, skip_runtime_checks=True)

    metrics_rows = _read_csv_rows(Path(payload["artifacts"]["metrics_csv"]))
    eval_rows = _read_csv_rows(Path(payload["artifacts"]["eval_history_csv"]))
    summary_json = json.loads((Path(payload["run_dir"]) / "summary.json").read_text(encoding="utf-8"))

    assert len(metrics_rows) == 2
    assert "episode" in metrics_rows[0]
    assert "algorithm" in metrics_rows[0]
    assert "eval_runtime_objective" in metrics_rows[0]
    assert len(eval_rows) == 2
    assert "episode" in eval_rows[0]
    assert "eval_runtime_objective" in eval_rows[0]
    assert Path(payload["artifacts"]["training_curves_png"]).exists()
    assert Path(payload["artifacts"]["eval_curves_png"]).exists()
    assert Path(payload["artifacts"]["report_md"]).exists()
    assert Path(payload["artifacts"]["report_html"]).exists()
    assert "artifacts" in summary_json
    assert "best_eval_summary" in summary_json
    assert "observation_columns" in summary_json
