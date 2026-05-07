from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pandas as pd


def _load_module():
    module_path = (
        Path(__file__).resolve().parents[2]
        / "papers"
        / "final_output"
        / "05_chapter5_fault_tolerance"
        / "plot_ch5_thesis_set.py"
    )
    spec = importlib.util.spec_from_file_location("plot_ch5_thesis_set", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ch5_thesis_plot_script_generates_main_metric_figures():
    module = _load_module()
    saved = []
    module.set_style()

    with patch.object(module, "save", side_effect=lambda fig, name: saved.append(name)):
        module.plot_main_metrics()

    assert "ch5_01_main_composite_score.png" in saved
    assert "ch5_07_main_recoverable.png" in saved


def test_ch5_thesis_plot_script_generates_distribution_shift_figure_from_summary_csv():
    module = _load_module()
    module.DATA_DIR = Path(".")
    module.set_style()
    saved = []
    expected_csv = module.DATA_DIR / "exp8_distribution_shift_summary.csv"
    df = pd.DataFrame(
        [
            {
                "scenario": "balanced",
                "method": "DR-SLG-Full",
                "shift_level": 0.6,
                "id_score": 0.40,
                "ood_mean_score": 0.30,
                "ood_worst_score": 0.24,
                "ood_mean_deg_pct": -25.0,
                "ood_worst_deg_pct": -40.0,
            },
            {
                "scenario": "balanced",
                "method": "DR-SLG-NoDRO",
                "shift_level": 0.6,
                "id_score": 0.42,
                "ood_mean_score": 0.27,
                "ood_worst_score": 0.18,
                "ood_mean_deg_pct": -35.7,
                "ood_worst_deg_pct": -57.1,
            },
            {
                "scenario": "high_risk",
                "method": "DR-SLG-Full",
                "shift_level": 0.6,
                "id_score": 0.44,
                "ood_mean_score": 0.34,
                "ood_worst_score": 0.27,
                "ood_mean_deg_pct": -22.7,
                "ood_worst_deg_pct": -38.6,
            },
            {
                "scenario": "high_risk",
                "method": "DR-SLG-NoDRO",
                "shift_level": 0.6,
                "id_score": 0.45,
                "ood_mean_score": 0.29,
                "ood_worst_score": 0.21,
                "ood_mean_deg_pct": -35.6,
                "ood_worst_deg_pct": -53.3,
            },
        ]
    )

    original_exists = Path.exists

    def _patched_exists(path: Path) -> bool:
        if path == expected_csv:
            return True
        return original_exists(path)

    with (
        patch.object(module.pd, "read_csv", return_value=df) as read_csv,
        patch.object(module, "save", side_effect=lambda fig, name: saved.append(name)),
        patch("pathlib.Path.exists", new=_patched_exists),
    ):
        module.plot_distribution_shift()

    read_csv.assert_called_once_with(expected_csv)
    assert "ch5_17_distribution_shift.png" in saved
