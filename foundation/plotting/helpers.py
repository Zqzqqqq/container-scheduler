from __future__ import annotations

from pathlib import Path


_FIGURE_SIZES = {
    ("single", "standard"): (3.5, 2.6),
    ("single", "tall"): (3.5, 3.0),
    ("single", "square"): (3.5, 3.5),
    ("double", "standard"): (7.0, 4.0),
    ("double", "tall"): (7.0, 4.8),
    ("double", "square"): (7.0, 7.0),
}


def get_figure_size(layout: str = "single", variant: str = "standard") -> tuple[float, float]:
    key = (layout, variant)
    if key not in _FIGURE_SIZES:
        raise ValueError(f"Unsupported figure preset: {layout}/{variant}")
    return _FIGURE_SIZES[key]


def ema_smooth(values: list[float | None], *, alpha: float = 0.2) -> list[float | None]:
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1].")
    smoothed: list[float | None] = []
    last_value: float | None = None
    for value in values:
        if value is None:
            smoothed.append(last_value)
            continue
        if last_value is None:
            last_value = float(value)
        else:
            last_value = alpha * float(value) + (1.0 - alpha) * last_value
        smoothed.append(last_value)
    return smoothed


def plot_raw_with_ema(
    axis,
    x_values: list[float],
    y_values: list[float | None],
    *,
    label: str,
    color: str,
    marker: str = "o",
    linestyle: object = "-",
    markevery: int = 8,
    alpha: float = 0.2,
    raw_label: str | None = None,
) -> list[float | None]:
    raw_points = [float(value) if value is not None else None for value in y_values]
    axis.plot(
        x_values,
        raw_points,
        color="#B3B3B3",
        linewidth=0.9,
        alpha=0.6,
        label=raw_label,
        zorder=1,
    )
    smoothed = ema_smooth(raw_points, alpha=alpha)
    axis.plot(
        x_values,
        smoothed,
        color=color,
        linewidth=2.0,
        marker=marker,
        linestyle=linestyle,
        markersize=4.0,
        markevery=markevery,
        label=label,
        zorder=3,
    )
    return smoothed


def save_figure(figure, output_path: Path | str) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path)
    try:
        from PIL import Image as _PILImage
        _PILImage.MAX_IMAGE_PIXELS = None
        tiff_path = path.with_suffix(".tiff")
        img = _PILImage.open(path).convert("RGB")
        dpi = img.info.get("dpi", (400, 400))
        img.save(tiff_path, format="TIFF", dpi=dpi)
        img.close()
    except Exception:
        pass
    return path
