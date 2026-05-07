from __future__ import annotations

from dataclasses import dataclass
from itertools import cycle


@dataclass(frozen=True)
class LineEncoding:
    color: str
    marker: str
    linestyle: object
    linewidth: float = 2.0
    markersize: float = 5.8
    markeredgecolor: str = "black"
    markeredgewidth: float = 0.6


@dataclass(frozen=True)
class BarEncoding:
    facecolor: str
    hatch: str
    edgecolor: str = "black"
    linewidth: float = 0.8
    alpha: float = 0.95


_MUTED_COLORS = (
    "#1F4E79",
    "#C55A11",
    "#2F7D32",
    "#7A3E9D",
    "#6E6E6E",
    "#9C9C9C",
)
_MARKERS = ("o", "s", "^", "D", "P", "X", "v", "<", ">")
_LINESTYLES = ("-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (1, 1)))
_HATCHES = ("", "///", "\\\\\\", "xx", "||", "..", "++", "--")


def build_line_style_map(names: list[str] | tuple[str, ...]) -> dict[str, LineEncoding]:
    color_cycle = cycle(_MUTED_COLORS)
    marker_cycle = cycle(_MARKERS)
    linestyle_cycle = cycle(_LINESTYLES)
    style_map: dict[str, LineEncoding] = {}
    for name in names:
        style_map[name] = LineEncoding(
            color=next(color_cycle),
            marker=next(marker_cycle),
            linestyle=next(linestyle_cycle),
        )
    return style_map


def build_bar_style_map(names: list[str] | tuple[str, ...]) -> dict[str, BarEncoding]:
    color_cycle = cycle(_MUTED_COLORS)
    hatch_cycle = cycle(_HATCHES)
    style_map: dict[str, BarEncoding] = {}
    for name in names:
        style_map[name] = BarEncoding(
            facecolor=next(color_cycle),
            hatch=next(hatch_cycle),
        )
    return style_map
