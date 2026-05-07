from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_module():
    module_path = (
        Path(__file__).resolve().parents[2]
        / "papers"
        / "final_output"
        / "04_chapter4_migration"
        / "plot_ch4_thesis_set.py"
    )
    spec = importlib.util.spec_from_file_location("plot_ch4_thesis_set", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ch4_wrapper_uses_explicit_scale_inputs(monkeypatch, tmp_path: Path):
    standard = tmp_path / "standard.csv"
    small = tmp_path / "small.csv"
    large = tmp_path / "large.csv"
    for path in (standard, small, large):
        path.write_text("algorithm,success_rate\ncloud_container_marl_scaling,1.0\n", encoding="utf-8")

    monkeypatch.setenv("CH4_STANDARD_SUMMARY", str(standard))
    monkeypatch.setenv("CH4_SMALL_SUMMARY", str(small))
    monkeypatch.setenv("CH4_LARGE_SUMMARY", str(large))

    module = _load_module()
    resolved = module._resolve_scale_inputs()

    assert resolved["standard"] == standard
    assert resolved["small"] == small
    assert resolved["large"] == large
