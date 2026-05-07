from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def test_apply_thesis_style_sets_simsun_and_save_defaults():
    from foundation.plotting.style import apply_thesis_style

    apply_thesis_style(base_font_size=10)

    assert plt.rcParams["font.serif"][0] == "SimSun"
    assert plt.rcParams["savefig.dpi"] == 300
    assert plt.rcParams["savefig.bbox"] == "tight"
    assert plt.rcParams["axes.unicode_minus"] is False


def test_get_figure_size_uses_single_column_default():
    from foundation.plotting.helpers import get_figure_size

    width, height = get_figure_size("single", "standard")

    assert width == 3.5
    assert height == 2.6


def test_ema_smooth_preserves_first_value_and_ignores_missing_points():
    from foundation.plotting.helpers import ema_smooth

    smoothed = ema_smooth([1.0, None, 3.0, 5.0], alpha=0.5)

    assert smoothed == [1.0, 1.0, 2.0, 3.5]


def test_build_line_style_map_assigns_distinct_marker_and_linestyle():
    from foundation.plotting.encodings import build_line_style_map

    style_map = build_line_style_map(["算法A", "算法B", "算法C", "算法D"])

    pairs = {
        (item.marker, item.linestyle)
        for item in style_map.values()
    }
    assert len(style_map) == 4
    assert len(pairs) == 4


def test_save_figure_creates_parent_directory(tmp_path: Path):
    from foundation.plotting.helpers import save_figure
    from foundation.plotting.style import apply_thesis_style

    apply_thesis_style()
    figure, axis = plt.subplots()
    axis.plot([1, 2, 3], [3, 2, 1])

    output_path = tmp_path / "nested" / "demo.png"
    save_figure(figure, output_path)

    assert output_path.exists()


def test_plot_raw_with_ema_uses_marker_and_linestyle():
    from foundation.plotting.helpers import plot_raw_with_ema

    figure, axis = plt.subplots()
    plot_raw_with_ema(
        axis,
        [1, 2, 3, 4],
        [1.0, 2.0, 1.5, 3.0],
        label="EMA",
        color="#1F4E79",
        marker="s",
        linestyle="--",
        markevery=1,
    )

    assert len(axis.lines) == 2
    assert axis.lines[1].get_marker() == "s"
    assert axis.lines[1].get_linestyle() == "--"
