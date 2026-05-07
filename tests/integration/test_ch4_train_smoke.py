import csv
from pathlib import Path

from ch4.train.smoke import run_smoke


def test_ch4_train_smoke_writes_manifest_and_summary():
    payload = run_smoke()

    assert "summary" in payload
    assert "manifest" in payload
    assert "artifacts" in payload
    assert payload["summary"]["episodes"] == 1
    assert Path(payload["artifacts"]["metrics_csv"]).exists()
    assert Path(payload["artifacts"]["eval_history_csv"]).exists()
    assert Path(payload["artifacts"]["report_md"]).exists()
    assert Path(payload["artifacts"]["report_html"]).exists()
    assert Path(payload["artifacts"]["training_curves_png"]).exists()
    assert Path(payload["artifacts"]["eval_curves_png"]).exists()


def test_run_training_resets_policy_each_episode(monkeypatch, tmp_path):
    from ch4.configs import Chapter4TrainingConfig
    from ch4.train import cloud_container_marl as training_module
    from pathlib import Path

    class _StubPolicy:
        def __init__(self, config):
            self.config = config
            self.reset_calls = 0

        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def reset(self):
            self.reset_calls += 1

        def save_model(self, run_root):
            manifest = tmp_path / "stub_manifest.pt"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("{}", encoding="utf-8")
            return manifest

    created = {}

    def _factory(config):
        policy = _StubPolicy(config)
        created["policy"] = policy
        return policy

    monkeypatch.setattr(training_module, "CloudContainerMARLPolicy", _factory)

    payload = training_module.run_training(
        Chapter4TrainingConfig(
            dataset_root=Path(__file__).resolve().parents[2] / "data",
            num_edge_servers=4,
            num_users=12,
            num_services=4,
            episodes=2,
            train_seeds=(42, 43),
            eval_seeds=(142,),
            eval_interval=10,
            model_dir=tmp_path / "models",
        ),
        skip_runtime_checks=True,
    )

    assert payload["summary"]["episodes"] == 2
    assert created["policy"].reset_calls == 2


def test_run_training_expands_train_seed_sequence_without_repeating(monkeypatch, tmp_path):
    from ch4.configs import Chapter4TrainingConfig
    from ch4.train import cloud_container_marl as training_module

    class _StubPolicy:
        def __init__(self, config):
            self.config = config

        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def reset(self):
            return None

        def save_model(self, run_root):
            manifest = tmp_path / "stub_manifest.pt"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("{}", encoding="utf-8")
            return manifest

    monkeypatch.setattr(training_module, "CloudContainerMARLPolicy", _StubPolicy)

    payload = training_module.run_training(
        Chapter4TrainingConfig(
            dataset_root=Path(__file__).resolve().parents[2] / "data",
            num_edge_servers=4,
            num_users=12,
            num_services=4,
            episodes=5,
            train_seeds=(42, 43),
            eval_seeds=(142,),
            eval_interval=10,
            model_dir=tmp_path / "models",
        ),
        skip_runtime_checks=True,
    )

    metrics_path = Path(payload["artifacts"]["metrics_csv"])
    with metrics_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [int(row["scene_seed"]) for row in rows] == [42, 43, 44, 45, 46]


def test_run_training_tracks_best_eval_summary(monkeypatch, tmp_path):
    from ch4.configs import Chapter4TrainingConfig
    from ch4.train import cloud_container_marl as training_module
    from pathlib import Path

    class _StubPolicy:
        def __init__(self, config):
            self.config = config

        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def reset(self):
            return None

        def save_model(self, run_root):
            manifest = tmp_path / "stub_manifest.pt"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("{}", encoding="utf-8")
            return manifest

    class _StubEvaluator:
        def __init__(self, *, config):
            self.config = config

        def evaluate(self, policies=None):
            _ = policies
            call_index = int(self.config.scene_seeds[0])
            if call_index == 142:
                return (
                    [
                        {
                            "algorithm": "cloud_container_marl_scaling",
                            "qos_feasible": False,
                            "timeout_rate": 0.2,
                            "success_rate": 0.8,
                            "total_operating_cost": 5.0,
                            "avg_response_time_ms": 100.0,
                        }
                    ],
                    {},
                )
            return (
                [
                    {
                        "algorithm": "cloud_container_marl_scaling",
                        "qos_feasible": True,
                        "timeout_rate": 0.01,
                        "success_rate": 0.99,
                        "total_operating_cost": 20.0,
                        "avg_response_time_ms": 200.0,
                    }
                ],
                {},
            )

    eval_seed_batches = [(142,), (143,)]
    created = {"count": 0}

    def _factory(config):
        created["count"] += 1
        return _StubPolicy(config)

    original_eval_config = training_module.Chapter4EvaluationConfig

    def _eval_config_factory(**kwargs):
        index = _eval_config_factory.calls
        _eval_config_factory.calls += 1
        kwargs["scene_seeds"] = eval_seed_batches[index]
        return original_eval_config(**kwargs)

    _eval_config_factory.calls = 0
    monkeypatch.setattr(training_module, "CloudContainerMARLPolicy", _factory)
    monkeypatch.setattr(training_module, "Chapter4Evaluator", _StubEvaluator)
    monkeypatch.setattr(training_module, "Chapter4EvaluationConfig", _eval_config_factory)

    payload = training_module.run_training(
        Chapter4TrainingConfig(
            dataset_root=Path(__file__).resolve().parents[2] / "data",
            num_edge_servers=4,
            num_users=12,
            num_services=4,
            episodes=4,
            train_seeds=(42, 43),
            eval_seeds=(142,),
            eval_interval=2,
            model_dir=tmp_path / "models",
        ),
        skip_runtime_checks=True,
    )

    assert payload["summary"]["best_eval_summary"]["avg_response_time_ms"] == 200.0


def test_run_training_uses_checkpoint_copy_for_eval(monkeypatch, tmp_path):
    from ch4.configs import Chapter4TrainingConfig
    from ch4.train import cloud_container_marl as training_module

    captured = {}

    class _StubPolicy:
        def __init__(self, config):
            self.config = config
            self.eval_mode_calls = 0

        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def set_eval_mode(self, enabled=True):
            _ = enabled
            self.eval_mode_calls += 1

        def reset(self):
            return None

        def save_model(self, run_root):
            manifest = Path(run_root) / "stub_manifest.pt"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("{}", encoding="utf-8")
            return manifest

    class _StubEvaluator:
        def __init__(self, *, config):
            captured["checkpoint_path"] = config.checkpoint_path

        def evaluate(self):
            return (
                [
                    {
                        "algorithm": "cloud_container_marl_scaling",
                        "episodes": 1,
                        "success_rate": 1.0,
                        "timeout_rate": 0.0,
                        "avg_response_time_ms": 50.0,
                        "num_instances": 4.0,
                        "image_pull_cost": 10.0,
                        "resource_cost": 10.0,
                        "resource_time_cost": 20.0,
                        "migration_cost_total": 1.0,
                        "total_operating_cost": 31.0,
                        "resource_footprint_final": 4.0,
                        "qos_feasible": 1.0,
                        "lyapunov_queue_mean": 0.0,
                        "lyapunov_queue_max": 0.0,
                        "temporal_pressure_mean": 0.1,
                        "spatial_imbalance_mean": 0.2,
                        "deployment_quality_mean": 0.3,
                        "scale_up_count": 1.0,
                        "scale_down_count": 0.0,
                        "migration_count": 0.0,
                        "estimated_reconfiguration_cost": 0.5,
                    }
                ],
                {},
            )

    created = {}

    def _factory(config):
        created["policy"] = _StubPolicy(config)
        return created["policy"]

    monkeypatch.setattr(training_module, "CloudContainerMARLPolicy", _factory)
    monkeypatch.setattr(training_module, "Chapter4Evaluator", _StubEvaluator)

    training_module.run_training(
        Chapter4TrainingConfig(
            dataset_root=Path(__file__).resolve().parents[2] / "data",
            num_edge_servers=4,
            num_users=12,
            num_services=4,
            episodes=1,
            train_seeds=(42,),
            eval_seeds=(142,),
            eval_interval=1,
            model_dir=tmp_path / "models",
        ),
        skip_runtime_checks=True,
    )

    assert captured["checkpoint_path"] is not None
    assert Path(captured["checkpoint_path"]).exists()
    assert created["policy"].eval_mode_calls == 0


def test_train_cli_passes_episode_time_ms(monkeypatch):
    from ch4.train import cloud_container_marl as training_module
    from pathlib import Path
    from types import SimpleNamespace

    captured = {}

    def _fake_run_training(config, *, skip_runtime_checks=False):
        captured["config"] = config
        captured["skip_runtime_checks"] = skip_runtime_checks
        return {"summary": {"episodes": config.episodes}, "manifest": "fake.pt"}

    monkeypatch.setattr(training_module, "run_training", _fake_run_training)
    monkeypatch.setattr(
        training_module,
        "build_parser",
        lambda: SimpleNamespace(
            parse_args=lambda: SimpleNamespace(
                dataset_root=Path("data"),
                seed=42,
                num_edge_servers=4,
                num_users=120,
                num_services=4,
                episodes=1000,
                episode_time_ms=600000,
                train_seeds=[42, 43, 44, 45, 46, 47, 48, 49, 50, 51],
                eval_seeds=[142, 143, 144],
                eval_interval=50,
                model_dir=Path("models/ch4/cloud_container_marl_scaling"),
            )
        ),
    )

    training_module.main()

    assert captured["config"].episode_time_ms == 600000


def test_train_cli_passes_reward_tuning_overrides(monkeypatch):
    from ch4.train import cloud_container_marl as training_module
    from pathlib import Path
    from types import SimpleNamespace

    captured = {}

    def _fake_run_training(config, *, skip_runtime_checks=False):
        captured["config"] = config
        captured["skip_runtime_checks"] = skip_runtime_checks
        return {"summary": {"episodes": config.episodes}, "manifest": "fake.pt"}

    monkeypatch.setattr(training_module, "run_training", _fake_run_training)
    monkeypatch.setattr(
        training_module,
        "build_parser",
        lambda: SimpleNamespace(
            parse_args=lambda: SimpleNamespace(
                dataset_root=Path("data"),
                seed=42,
                num_edge_servers=4,
                num_users=120,
                num_services=4,
                episodes=12,
                episode_time_ms=30000,
                train_seeds=[42, 43, 44, 45, 46],
                eval_seeds=[142],
                eval_interval=6,
                model_dir=Path("models/ch4/cloud_container_marl_scaling"),
                response_time_target_ms=150.0,
                response_time_weight=2.0,
                resource_time_cost_weight=0.01,
                pull_cost_weight=0.02,
                migration_cost_weight=0.05,
            )
        ),
    )

    training_module.main()

    assert captured["config"].response_time_target_ms == 150.0
    assert captured["config"].response_time_weight == 2.0
    assert captured["config"].resource_time_cost_weight == 0.01
    assert captured["config"].pull_cost_weight == 0.02
    assert captured["config"].migration_cost_weight == 0.05


def test_train_cli_passes_split_reward_tuning_overrides(monkeypatch):
    from ch4.train import cloud_container_marl as training_module
    from pathlib import Path
    from types import SimpleNamespace

    captured = {}

    def _fake_run_training(config, *, skip_runtime_checks=False):
        captured["config"] = config
        return {"summary": {"episodes": config.episodes}, "manifest": "fake.pt"}

    monkeypatch.setattr(training_module, "run_training", _fake_run_training)
    monkeypatch.setattr(
        training_module,
        "build_parser",
        lambda: SimpleNamespace(
            parse_args=lambda: SimpleNamespace(
                dataset_root=Path("data"),
                seed=42,
                num_edge_servers=4,
                num_users=120,
                num_services=4,
                episodes=12,
                episode_time_ms=30000,
                train_seeds=[42, 43, 44, 45, 46],
                eval_seeds=[142],
                eval_interval=6,
                model_dir=Path("models/ch4/cloud_container_marl_scaling"),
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

    training_module.main()

    assert captured["config"].cloud_resource_penalty_weight == 0.2
    assert captured["config"].cloud_pull_penalty_weight == 0.1
    assert captured["config"].cloud_action_penalty_weight == 0.05
    assert captured["config"].container_locality_gain_weight == 0.8
    assert captured["config"].container_migration_penalty_weight == 0.2
    assert captured["config"].container_action_penalty_weight == 0.03


def test_run_training_summary_persists_reward_tuning(monkeypatch, tmp_path):
    from ch4.configs import Chapter4TrainingConfig
    from ch4.train import cloud_container_marl as training_module
    from pathlib import Path
    import json

    class _StubPolicy:
        def __init__(self, config):
            self.config = config

        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def reset(self):
            return None

        def save_model(self, run_root):
            manifest = Path(run_root) / "stub_manifest.pt"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("{}", encoding="utf-8")
            return manifest

    monkeypatch.setattr(training_module, "CloudContainerMARLPolicy", _StubPolicy)

    payload = training_module.run_training(
        Chapter4TrainingConfig(
            dataset_root=Path(__file__).resolve().parents[2] / "data",
            num_edge_servers=4,
            num_users=12,
            num_services=4,
            episodes=1,
            train_seeds=(42,),
            eval_seeds=(142,),
            eval_interval=10,
            model_dir=tmp_path / "models",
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
        ),
        skip_runtime_checks=True,
    )

    summary_path = Path(payload["run_dir"]) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["reward_tuning"] == {
        "response_time_target_ms": 150.0,
        "response_time_weight": 2.0,
        "resource_time_cost_weight": 0.01,
        "pull_cost_weight": 0.02,
        "migration_cost_weight": 0.05,
        "cloud_resource_penalty_weight": 0.2,
        "cloud_pull_penalty_weight": 0.1,
        "cloud_action_penalty_weight": 0.05,
        "container_locality_gain_weight": 0.8,
        "container_migration_penalty_weight": 0.2,
        "container_action_penalty_weight": 0.03,
    }


def test_run_training_summary_persists_cadence_tuning(monkeypatch, tmp_path):
    from ch4.configs import Chapter4TrainingConfig
    from ch4.train import cloud_container_marl as training_module
    from pathlib import Path
    import json

    class _StubPolicy:
        def __init__(self, config):
            self.config = config

        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def reset(self):
            return None

        def save_model(self, run_root):
            manifest = Path(run_root) / "stub_manifest.pt"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("{}", encoding="utf-8")
            return manifest

    monkeypatch.setattr(training_module, "CloudContainerMARLPolicy", _StubPolicy)

    payload = training_module.run_training(
        Chapter4TrainingConfig(
            dataset_root=Path(__file__).resolve().parents[2] / "data",
            num_edge_servers=4,
            num_users=12,
            num_services=4,
            episodes=1,
            train_seeds=(42,),
            eval_seeds=(142,),
            eval_interval=10,
            model_dir=tmp_path / "models",
        ),
        skip_runtime_checks=True,
    )

    summary_path = Path(payload["run_dir"]) / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    assert summary["cadence_tuning"] == {
        "runtime_control_interval_ms": 2000,
        "container_decision_interval_ms": 2000,
        "central_decision_interval_ms": 3000,
    }


def test_run_training_writes_observation_tables_and_artifacts(monkeypatch, tmp_path):
    import csv
    import json
    from pathlib import Path

    from ch4.configs import Chapter4TrainingConfig
    from ch4.train import cloud_container_marl as training_module

    class _StubPolicy:
        def __init__(self, config):
            self.config = config

        def decide(self, state, context):
            _ = state
            _ = context
            return ()

        def update(self, state, actions, reward, next_state, done, context=None):
            _ = state
            _ = actions
            _ = reward
            _ = next_state
            _ = done
            _ = context

        def reset(self):
            return None

        def training_diagnostics(self, reset=False):
            _ = reset
            return {
                "central_update_count": 1,
                "central_actor_loss_last": 0.5,
                "central_critic_loss_last": 0.25,
                "container_update_count": 1,
                "container_actor_loss_last": 0.75,
                "container_critic_loss_last": 0.33,
                "team_reward_count": 1,
                "team_reward_mean": 1.0,
                "cloud_reward_mean": 0.8,
                "container_reward_mean": 1.2,
            }

        def save_model(self, run_root):
            manifest = Path(run_root) / "stub_manifest.pt"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text("{}", encoding="utf-8")
            return manifest

    class _StubEvaluator:
        def __init__(self, *, config):
            self.config = config

        def evaluate(self, policies=None):
            _ = policies
            return (
                [
                    {
                        "algorithm": "cloud_container_marl_scaling",
                        "episodes": 1,
                        "success_rate": 1.0,
                        "timeout_rate": 0.0,
                        "avg_response_time_ms": 50.0,
                        "num_instances": 4.0,
                        "image_pull_cost": 10.0,
                        "resource_cost": 10.0,
                        "resource_time_cost": 20.0,
                        "migration_cost_total": 1.0,
                        "total_operating_cost": 31.0,
                        "resource_footprint_final": 4.0,
                        "qos_feasible": 1.0,
                        "lyapunov_queue_mean": 0.0,
                        "lyapunov_queue_max": 0.0,
                        "temporal_pressure_mean": 0.1,
                        "spatial_imbalance_mean": 0.2,
                        "deployment_quality_mean": 0.3,
                        "scale_up_count": 1.0,
                        "scale_down_count": 0.0,
                        "migration_count": 0.0,
                        "estimated_reconfiguration_cost": 0.5,
                    }
                ],
                {},
            )

    monkeypatch.setattr(training_module, "CloudContainerMARLPolicy", _StubPolicy)
    monkeypatch.setattr(training_module, "Chapter4Evaluator", _StubEvaluator)

    payload = training_module.run_training(
        Chapter4TrainingConfig(
            dataset_root=Path(__file__).resolve().parents[2] / "data",
            num_edge_servers=4,
            num_users=12,
            num_services=4,
            episodes=2,
            train_seeds=(42, 43),
            eval_seeds=(142,),
            eval_interval=1,
            model_dir=tmp_path / "models",
            force_rule_based=True,
        ),
        skip_runtime_checks=True,
    )

    run_dir = Path(payload["run_dir"])
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    with (run_dir / "metrics.csv").open("r", encoding="utf-8", newline="") as handle:
        metrics_rows = list(csv.DictReader(handle))
    with (run_dir / "eval_history.csv").open("r", encoding="utf-8", newline="") as handle:
        eval_rows = list(csv.DictReader(handle))

    assert metrics_rows
    assert "team_reward_mean" in metrics_rows[0]
    assert "central_actor_loss_last" in metrics_rows[0]
    assert "eval_success_rate" not in metrics_rows[0]
    assert len(eval_rows) == 2
    assert "eval_success_rate" in eval_rows[0]
    assert summary["artifacts"]["metrics_csv"].endswith("metrics.csv")
    assert summary["artifacts"]["eval_history_csv"].endswith("eval_history.csv")
    assert summary["artifacts"]["report_md"].endswith("training_report.md")
    assert summary["artifacts"]["report_html"].endswith("training_report.html")
    assert summary["artifacts"]["training_curves_png"].endswith("training_curves.png")
    assert summary["artifacts"]["eval_curves_png"].endswith("eval_curves.png")
    assert summary["best_training_episode"] is not None
