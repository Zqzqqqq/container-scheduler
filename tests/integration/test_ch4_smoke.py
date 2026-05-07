from ch4.eval.smoke import run_smoke


def test_ch4_smoke_runs_phase1_baselines():
    result = run_smoke()

    assert "summary" in result
    algorithms = {row["algorithm"] for row in result["summary"]}
    assert {"no_scaling", "threshold_scaling"}.issubset(algorithms)
    assert all("temporal_pressure_mean" in row for row in result["summary"])
    threshold_row = next(row for row in result["summary"] if row["algorithm"] == "threshold_scaling")
    assert threshold_row["scale_up_count"] > 0
    assert threshold_row["scale_down_count"] > 0
    assert threshold_row["migration_count"] == 0
