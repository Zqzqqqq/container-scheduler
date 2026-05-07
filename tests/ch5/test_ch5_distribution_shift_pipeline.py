from __future__ import annotations

from ch5.eval import run_full_experiments as exp


def test_distribution_shift_summary_reports_mean_and_worst_scores() -> None:
    raw_rows = [
        {
            "scenario": "balanced",
            "method": "DR-SLG-Full",
            "shift_level": 0.6,
            "shift_family": "omega_1_vul_ind",
            "id_score": 0.40,
            "ood_score": 0.32,
        },
        {
            "scenario": "balanced",
            "method": "DR-SLG-Full",
            "shift_level": 0.6,
            "shift_family": "omega_2_vul_corr",
            "id_score": 0.40,
            "ood_score": 0.28,
        },
        {
            "scenario": "balanced",
            "method": "DR-SLG-Full",
            "shift_level": 0.6,
            "shift_family": "omega_3_diff_ind",
            "id_score": 0.40,
            "ood_score": 0.24,
        },
        {
            "scenario": "balanced",
            "method": "DR-SLG-Full",
            "shift_level": 0.6,
            "shift_family": "omega_4_vul_diff_corr",
            "id_score": 0.40,
            "ood_score": 0.20,
        },
    ]

    summary = exp.summarize_distribution_shift_rows(raw_rows)

    assert summary == [
        {
            "scenario": "balanced",
            "method": "DR-SLG-Full",
            "shift_level": 0.6,
            "id_score": 0.4,
            "ood_mean_score": 0.26,
            "ood_worst_score": 0.2,
            "ood_mean_deg_pct": -35.0,
            "ood_worst_deg_pct": -50.0,
        }
    ]

