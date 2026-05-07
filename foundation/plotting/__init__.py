"""Shared thesis plotting helpers for all research chapters."""

from foundation.plotting.encodings import (
    BarEncoding,
    LineEncoding,
    build_bar_style_map,
    build_line_style_map,
)
from foundation.plotting.helpers import (
    ema_smooth,
    get_figure_size,
    plot_raw_with_ema,
    save_figure,
)
from foundation.plotting.style import apply_thesis_style, finish_axes

__all__ = [
    "BarEncoding",
    "LineEncoding",
    "apply_thesis_style",
    "build_bar_style_map",
    "build_line_style_map",
    "ema_smooth",
    "finish_axes",
    "get_figure_size",
    "plot_raw_with_ema",
    "save_figure",
]
