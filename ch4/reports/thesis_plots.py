from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from foundation.plotting import (
    apply_thesis_style,
    build_bar_style_map,
    build_line_style_map,
    finish_axes,
    get_figure_size,
    save_figure,
)

ALGORITHM_ORDER = [
    "cloud_container_marl_scaling",
    "threshold_scaling_with_migration",
    "greedy_cost",
    "threshold_scaling",
    "no_scaling",
]
ALGORITHM_LABELS = {
    "cloud_container_marl_scaling": "MARL-PPO",
    "threshold_scaling_with_migration": "HiDRA-like",
    "greedy_cost": "DAMRO-like",
    "threshold_scaling": "Threshold",
    "no_scaling": "No-Scaling",
}
SCALE_ORDER = ["small", "standard", "large"]
SCALE_LABELS = {
    "small": "小规模",
    "standard": "标准规模",
    "large": "大规模",
}


def _load_summary(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path).copy()
    df["algorithm"] = pd.Categorical(df["algorithm"], categories=ALGORITHM_ORDER, ordered=True)
    return df.sort_values("algorithm")


def _ordered_labels(df: pd.DataFrame) -> list[str]:
    return [ALGORITHM_LABELS.get(str(algo), str(algo)) for algo in df["algorithm"]]


def _draw_metric_bars(axis, df: pd.DataFrame, metric: str, ylabel: str, title: str) -> None:
    styles = build_bar_style_map(ALGORITHM_ORDER)
    x_positions = np.arange(len(df))
    values = df[metric].astype(float).to_numpy()
    for index, (_, row) in enumerate(df.iterrows()):
        style = styles[str(row["algorithm"])]
        axis.bar(
            x_positions[index],
            values[index],
            color=style.facecolor,
            hatch=style.hatch,
            edgecolor=style.edgecolor,
            linewidth=style.linewidth,
            alpha=style.alpha,
            width=0.68,
            zorder=3,
        )
    axis.set_xticks(x_positions)
    axis.set_xticklabels(_ordered_labels(df), rotation=15, ha="right")
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    finish_axes(axis)


def _plot_standard_qos(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.2))
    flat_axes = axes.flatten()
    specs = [
        ("success_rate", "成功率", "标准规模：成功率对比"),
        ("avg_response_time_ms", "平均响应时间 (ms)", "标准规模：平均响应时间对比"),
        ("timeout_rate", "超时率", "标准规模：超时率对比"),
        ("qos_feasible", "SLA 可行率", "标准规模：SLA 可行率对比"),
    ]
    for axis, (metric, ylabel, title) in zip(flat_axes, specs):
        _draw_metric_bars(axis, df, metric, ylabel, title)
    fig.tight_layout()
    return save_figure(fig, output_dir / "ch4_01_standard_qos.png")


def _plot_standard_cost(df: pd.DataFrame, output_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8))
    specs = [
        ("num_instances", "平均实例数", "标准规模：资源占用"),
        ("total_operating_cost", "总运行成本", "标准规模：总运行成本"),
        ("estimated_reconfiguration_cost", "重配置成本", "标准规模：重配置成本"),
    ]
    for axis, (metric, ylabel, title) in zip(axes, specs):
        _draw_metric_bars(axis, df, metric, ylabel, title)
    fig.tight_layout()
    return save_figure(fig, output_dir / "ch4_02_standard_cost.png")


def _plot_scalability(scale_frames: dict[str, pd.DataFrame], output_dir: Path) -> Path:
    styles = build_line_style_map(ALGORITHM_ORDER)
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.9))
    x_positions = np.arange(len(SCALE_ORDER))
    metric_specs = [
        ("avg_response_time_ms", "平均响应时间 (ms)", "规模扩展：时延变化"),
        ("success_rate", "成功率", "规模扩展：成功率变化"),
        ("num_instances", "平均实例数", "规模扩展：实例数变化"),
    ]
    for axis, (metric, ylabel, title) in zip(axes, metric_specs):
        for algorithm in ALGORITHM_ORDER:
            style = styles[algorithm]
            y_values = []
            for scale in SCALE_ORDER:
                frame = scale_frames[scale]
                row = frame[frame["algorithm"] == algorithm]
                y_values.append(float(row[metric].iloc[0]) if len(row) else np.nan)
            axis.plot(
                x_positions,
                y_values,
                color=style.color,
                marker=style.marker,
                linestyle=style.linestyle,
                linewidth=style.linewidth,
                markersize=style.markersize,
                markeredgecolor=style.markeredgecolor,
                markeredgewidth=style.markeredgewidth,
                label=ALGORITHM_LABELS.get(algorithm, algorithm),
            )
        axis.set_xticks(x_positions)
        axis.set_xticklabels([SCALE_LABELS[scale] for scale in SCALE_ORDER])
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        finish_axes(axis)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=3, frameon=False)
    fig.tight_layout()
    return save_figure(fig, output_dir / "ch4_03_scalability.png")


def _plot_actions_breakdown(df: pd.DataFrame, output_dir: Path) -> Path:
    styles = build_bar_style_map(ALGORITHM_ORDER)
    fig, ax = plt.subplots(figsize=get_figure_size("double", "standard"))
    x_positions = np.arange(len(df))
    bottom = np.zeros(len(df))
    action_metrics = [
        ("scale_up_count", "扩容次数"),
        ("scale_down_count", "缩容次数"),
        ("migration_count", "迁移次数"),
    ]
    hatches = ["", "///", "\\\\\\"]
    fills = ["#A6BDD7", "#D8B98B", "#B7C9AE"]

    for index, (metric, label) in enumerate(action_metrics):
        values = df[metric].astype(float).to_numpy()
        ax.bar(
            x_positions,
            values,
            bottom=bottom,
            color=fills[index],
            hatch=hatches[index],
            edgecolor="black",
            linewidth=0.8,
            width=0.68,
            label=label,
            zorder=3,
        )
        bottom += values

    for index, (_, row) in enumerate(df.iterrows()):
        total_actions = float(row["scale_up_count"]) + float(row["scale_down_count"]) + float(row["migration_count"])
        ax.text(index, total_actions, f"{total_actions:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(_ordered_labels(df), rotation=15, ha="right")
    ax.set_ylabel("平均动作次数")
    ax.set_title("标准规模：控制动作构成对比")
    finish_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, frameon=False)
    fig.tight_layout()
    return save_figure(fig, output_dir / "ch4_04_actions_breakdown.png")


def generate_thesis_figures(
    *,
    standard_summary_csv: Path | str,
    scale_summary_csvs: dict[str, Path | str],
    output_dir: Path | str,
) -> dict[str, Path]:
    apply_thesis_style(base_font_size=10)
    output_root = Path(output_dir)
    standard_df = _load_summary(standard_summary_csv)
    scale_frames = {scale: _load_summary(path) for scale, path in scale_summary_csvs.items()}

    written = {
        "ch4_01_standard_qos.png": _plot_standard_qos(standard_df, output_root),
        "ch4_02_standard_cost.png": _plot_standard_cost(standard_df, output_root),
        "ch4_03_scalability.png": _plot_scalability(scale_frames, output_root),
        "ch4_04_actions_breakdown.png": _plot_actions_breakdown(standard_df, output_root),
    }
    plt.close("all")
    return written
