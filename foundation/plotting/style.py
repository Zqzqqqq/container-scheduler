from __future__ import annotations

from matplotlib import pyplot as plt


def apply_thesis_style(*, base_font_size: float = 10.0) -> None:
    """Apply a thesis-friendly Matplotlib style with Chinese serif fonts."""
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["SimSun", "STSong", "Noto Serif SC", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "font.size": base_font_size,
            "axes.labelsize": base_font_size + 1,
            "axes.titlesize": base_font_size + 2,
            "xtick.labelsize": base_font_size,
            "ytick.labelsize": base_font_size,
            "legend.fontsize": base_font_size - 0.5,
            "axes.edgecolor": "#303030",
            "axes.linewidth": 0.8,
            "grid.color": "#D6D6D6",
            "grid.linestyle": "--",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
        }
    )


def finish_axes(axis, *, grid_axis: str | None = "y") -> None:
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    if grid_axis:
        axis.grid(axis=grid_axis, zorder=0)
