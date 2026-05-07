from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    module_path = (
        Path(__file__).resolve().parents[2]
        / "papers"
        / "final_output"
        / "03_chapter3_deployment"
        / "plot_ch3_thesis_set.py"
    )
    spec = importlib.util.spec_from_file_location("plot_ch3_thesis_set", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ch3_thesis_plot_script_loads_repo_relative_summary():
    module = _load_module()

    summary = module.load_summary()

    assert not summary.empty
    assert {"scenario", "algorithm", "avg_response_time_mean", "deployment_cost_mean"}.issubset(summary.columns)


def test_ch3_thesis_plot_script_loads_latest_training_metrics():
    module = _load_module()

    training = module.load_training()

    assert not training.empty
    assert {"reward", "phase1_loss", "phase2_loss", "total_loss"}.issubset(training.columns)
