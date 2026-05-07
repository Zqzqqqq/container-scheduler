from ch3.train.smoke import run_smoke


def test_ch3_smoke_runs_through_foundation():
    result = run_smoke()
    assert "scene_fingerprint" in result
    assert "metrics" in result
    assert "chapter_score" in result
    assert result["metrics"]["num_instances"] > 0
    assert "qos_first_score" in result["chapter_score"]
