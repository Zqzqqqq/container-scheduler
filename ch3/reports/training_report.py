from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from ch3.objectives import summary_is_better
from foundation.plotting import apply_thesis_style, ema_smooth, finish_axes, save_figure


METRIC_LABELS = {
    "episode_reward": "回合奖励",
    "avg_reward": "平均奖励",
    "loss": "损失",
    "instance_loss": "实例层损失",
    "node_loss": "节点层损失",
    "actor_loss": "策略损失",
    "critic_loss": "价值损失",
    "success_rate": "成功率",
    "success_ratio": "成功率",
    "avg_response_time_ms": "平均响应时间",
    "runtime_objective": "运行期目标值",
    "secondary_objective_score": "次目标得分",
    "image_pull_cost": "镜像拉取成本",
    "resource_cost": "资源成本",
    "epsilon": "探索率",
    "buffer_size": "经验池大小",
    "phase1_buffer_size": "阶段一经验池",
    "phase2_buffer_size": "阶段二经验池",
    "resource_utilization": "资源利用率",
    "unbalance_degree": "不均衡度",
    "eval_success_sla_feasible": "评估 SLA 可行率",
    "eval_success_rate": "评估成功率",
    "eval_latency_violation_rate": "评估时延违约率",
    "eval_avg_response_time_ms": "评估平均响应时间",
    "eval_runtime_objective": "评估运行期目标值",
    "eval_secondary_objective_score": "评估次目标得分",
    "eval_image_pull_cost": "评估镜像拉取成本",
    "eval_resource_cost": "评估资源成本",
    "eval_normalized_latency": "评估归一化时延",
    "eval_normalized_image_cost": "评估归一化镜像成本",
    "eval_normalized_resource_cost": "评估归一化资源成本",
}
LINESTYLES = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)), (0, (1, 1))]
MARKERS = ["o", "s", "^", "D", "P", "X"]


def generate_training_report(run_dir: Path | str) -> dict[str, Path]:
    root = Path(run_dir)
    metrics_rows = _read_csv_rows(root / "metrics.csv")
    eval_rows = _read_csv_rows(root / "eval_history.csv")
    report_dir = root / "report"
    report_dir.mkdir(parents=True, exist_ok=True)

    training_curves_path = report_dir / "training_curves.png"
    eval_curves_path = report_dir / "eval_curves.png"
    report_md_path = report_dir / "training_report.md"
    report_html_path = report_dir / "training_report.html"

    _plot_training_curves(metrics_rows, training_curves_path)
    _plot_eval_curves(eval_rows, eval_curves_path)

    payload = _build_report_payload(metrics_rows, eval_rows, training_curves_path.name, eval_curves_path.name)
    report_md_path.write_text(_render_markdown_report(payload), encoding="utf-8")
    report_html_path.write_text(_render_html_report(payload), encoding="utf-8")

    written = {
        "training_curves_png": training_curves_path,
        "eval_curves_png": eval_curves_path,
        "report_md": report_md_path,
        "report_html": report_html_path,
    }
    report_index_path = report_dir / "report_index.json"
    report_index_path.write_text(
        json.dumps({name: str(path) for name, path in written.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    written["report_index_json"] = report_index_path
    return written


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size <= 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _plot_training_curves(rows: list[dict[str, str]], output_path: Path) -> None:
    apply_thesis_style(base_font_size=9.5)
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    episodes = [_episode_number(row) for row in rows]
    reward_metric = _first_metric(rows, ("episode_reward", "avg_reward"))
    reward_metrics = (reward_metric,) if reward_metric else tuple()
    _plot_panel(axes[0], episodes, rows, reward_metrics, title="训练奖励变化", x_label="训练轮次", trailing_mean_for=reward_metric)
    _plot_panel(
        axes[1],
        episodes,
        rows,
        tuple(
            metric
            for metric in ("loss", "instance_loss", "node_loss", "actor_loss", "critic_loss")
            if _has_metric(rows, metric)
        ),
        title="训练损失变化",
        x_label="训练轮次",
    )
    _plot_panel(
        axes[2],
        episodes,
        rows,
        tuple(
            metric
            for metric in ("success_rate", "success_ratio", "avg_response_time_ms", "runtime_objective", "secondary_objective_score")
            if _has_metric(rows, metric)
        ),
        title="训练性能指标",
        x_label="训练轮次",
    )
    _plot_panel(
        axes[3],
        episodes,
        rows,
        tuple(
            metric
            for metric in (
                "image_pull_cost",
                "resource_cost",
                "epsilon",
                "buffer_size",
                "phase1_buffer_size",
                "phase2_buffer_size",
                "resource_utilization",
                "unbalance_degree",
            )
            if _has_metric(rows, metric)
        ),
        title="成本、探索与状态",
        x_label="训练轮次",
    )
    figure.tight_layout()
    save_figure(figure, output_path)
    plt.close(figure)


def _plot_eval_curves(rows: list[dict[str, str]], output_path: Path) -> None:
    apply_thesis_style(base_font_size=9.5)
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    episodes = [_episode_number(row) for row in rows]
    _plot_panel(
        axes[0],
        episodes,
        rows,
        tuple(
            metric
            for metric in ("eval_success_sla_feasible", "eval_success_rate", "eval_latency_violation_rate")
            if _has_metric(rows, metric)
        ),
        title="评估成功率与违约率",
        x_label="评估轮次",
    )
    _plot_panel(
        axes[1],
        episodes,
        rows,
        tuple(metric for metric in ("eval_avg_response_time_ms", "eval_runtime_objective") if _has_metric(rows, metric)),
        title="评估时延与目标值",
        x_label="评估轮次",
    )
    _plot_panel(
        axes[2],
        episodes,
        rows,
        tuple(
            metric
            for metric in ("eval_secondary_objective_score", "eval_image_pull_cost", "eval_resource_cost")
            if _has_metric(rows, metric)
        ),
        title="评估成本与次目标",
        x_label="评估轮次",
    )
    _plot_panel(
        axes[3],
        episodes,
        rows,
        tuple(
            metric
            for metric in ("eval_normalized_latency", "eval_normalized_image_cost", "eval_normalized_resource_cost")
            if _has_metric(rows, metric)
        ),
        title="评估归一化指标",
        x_label="评估轮次",
    )
    figure.tight_layout()
    save_figure(figure, output_path)
    plt.close(figure)


def _plot_panel(
    axis,
    episodes: list[float],
    rows: list[dict[str, str]],
    metric_names: tuple[str, ...],
    *,
    title: str,
    x_label: str,
    trailing_mean_for: str | None = None,
) -> None:
    axis.set_title(title)
    axis.set_xlabel(x_label)
    has_series = False
    for index, metric_name in enumerate(metric_names):
        values = [_as_float(row.get(metric_name)) for row in rows]
        if not any(value is not None for value in values):
            continue
        axis.plot(
            episodes,
            values,
            color="#B8B8B8",
            linewidth=0.8,
            alpha=0.55,
            zorder=1,
        )
        smoothed = ema_smooth(values, alpha=0.18)
        axis.plot(
            episodes,
            smoothed,
            linewidth=1.9,
            linestyle=LINESTYLES[index % len(LINESTYLES)],
            marker=MARKERS[index % len(MARKERS)],
            markersize=3.6,
            markevery=max(1, len(episodes) // 12) if episodes else 1,
            label=METRIC_LABELS.get(metric_name, metric_name),
            zorder=3,
        )
        has_series = True
        if trailing_mean_for == metric_name:
            axis.plot(episodes, _rolling_mean(values, window=5), linestyle=":", linewidth=1.1, color="#444444", label="滑动均值", zorder=2)
    if has_series:
        axis.legend(fontsize=8)
        finish_axes(axis)
        return
    axis.text(0.5, 0.5, "暂无数据", transform=axis.transAxes, ha="center", va="center")
    axis.set_xticks([])
    axis.set_yticks([])


def _rolling_mean(values: list[float | None], *, window: int) -> list[float | None]:
    smoothed: list[float | None] = []
    for index in range(len(values)):
        samples = [value for value in values[max(0, index - window + 1): index + 1] if value is not None]
        smoothed.append((sum(samples) / len(samples)) if samples else None)
    return smoothed


def _build_report_payload(
    metrics_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
    training_curves_name: str,
    eval_curves_name: str,
) -> dict[str, object]:
    last_training = metrics_rows[-1] if metrics_rows else None
    best_eval_row = _pick_best_eval_row(eval_rows)
    last_eval_row = eval_rows[-1] if eval_rows else None
    return {
        "episodes": len(metrics_rows),
        "eval_points": len(eval_rows),
        "training_curves_name": training_curves_name,
        "eval_curves_name": eval_curves_name,
        "last_training": last_training,
        "best_eval": best_eval_row,
        "best_eval_episode": int(best_eval_row["episode"]) if best_eval_row and best_eval_row.get("episode") not in (None, "") else None,
        "last_eval": last_eval_row,
        "narrative": _narrative_lines(metrics_rows, eval_rows, best_eval_row, last_eval_row),
    }


def _narrative_lines(
    metrics_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
    best_eval_row: dict[str, str] | None,
    last_eval_row: dict[str, str] | None,
) -> list[str]:
    if not metrics_rows:
        return ["No training metrics were recorded."]

    first_training = metrics_rows[0]
    last_training = metrics_rows[-1]
    reward_metric = _first_metric(metrics_rows, ("episode_reward", "avg_reward"))
    loss_metrics = [metric for metric in ("loss", "instance_loss", "node_loss", "actor_loss", "critic_loss") if _has_metric(metrics_rows, metric)]
    primary_success_metric = _first_metric(metrics_rows, ("success_rate", "success_ratio"))
    loss_fragment = _loss_fragment(last_training, loss_metrics)

    lines = [
        "Last training episode "
        f"{int(_episode_number(last_training))}: reward={_format_metric(last_training, reward_metric)}, "
        f"{loss_fragment}, success={_format_metric(last_training, primary_success_metric)}, "
        f"latency={_format_metric(last_training, 'avg_response_time_ms')}, "
        f"runtime_objective={_format_metric(last_training, 'runtime_objective')}.",
        _delta_sentence(first_training, last_training, reward_metric, loss_metrics),
    ]
    if not eval_rows or best_eval_row is None or last_eval_row is None:
        lines.append("No evaluation history was recorded for this run.")
        return lines

    lines.append(
        "Best eval episode "
        f"{int(_episode_number(best_eval_row))}: success={_format_metric(best_eval_row, 'eval_success_rate')}, "
        f"latency={_format_metric(best_eval_row, 'eval_avg_response_time_ms')}, "
        f"runtime_objective={_format_metric(best_eval_row, 'eval_runtime_objective')}."
    )
    lines.append(_eval_regression_sentence(best_eval_row, last_eval_row))
    return lines


def _delta_sentence(first_training: dict[str, str], last_training: dict[str, str], reward_metric: str | None, loss_metrics: list[str]) -> str:
    reward_delta = _describe_delta(first_training, last_training, reward_metric)
    loss_deltas = [_describe_delta(first_training, last_training, metric) for metric in loss_metrics]
    meaningful_loss_deltas = [delta for delta in loss_deltas if delta is not None]
    if reward_delta and meaningful_loss_deltas:
        return f"From the first episode, {reward_delta}; loss moved as follows: {', '.join(meaningful_loss_deltas)}."
    if reward_delta:
        return f"From the first episode, {reward_delta}."
    if meaningful_loss_deltas:
        return f"From the first episode, loss moved as follows: {', '.join(meaningful_loss_deltas)}."
    return "The run did not expose enough reward or loss columns to compute first-to-last deltas."


def _eval_regression_sentence(best_eval_row: dict[str, str], last_eval_row: dict[str, str]) -> str:
    if int(_episode_number(best_eval_row)) == int(_episode_number(last_eval_row)):
        return "Latest eval matches the current best checkpoint."

    best_summary = _strip_eval_prefix(best_eval_row)
    last_summary = _strip_eval_prefix(last_eval_row)
    if summary_is_better(last_summary, best_summary):
        return "Latest eval improved beyond the previous best checkpoint."
    if summary_is_better(best_summary, last_summary):
        return "Latest eval is worse than the best checkpoint and shows regression versus the peak validation point."
    return "Latest eval is effectively tied with the best checkpoint."


def _pick_best_eval_row(rows: list[dict[str, str]]) -> dict[str, str] | None:
    best_row: dict[str, str] | None = None
    best_summary: dict[str, str] | None = None
    for row in rows:
        summary = _strip_eval_prefix(row)
        if not summary:
            continue
        if summary_is_better(summary, best_summary):
            best_row = row
            best_summary = summary
    return best_row


def _strip_eval_prefix(row: dict[str, str]) -> dict[str, str]:
    return {key[len("eval_"):]: value for key, value in row.items() if key.startswith("eval_")}


def _render_markdown_report(payload: dict[str, object]) -> str:
    lines = [
        "# Chapter 3 Training Report",
        "",
        f"- Episodes: {payload['episodes']}",
        f"- Eval points: {payload['eval_points']}",
        f"- Best eval episode: {payload['best_eval_episode'] if payload['best_eval_episode'] is not None else 'n/a'}",
        f"- Training curves: `{payload['training_curves_name']}`",
        f"- Eval curves: `{payload['eval_curves_name']}`",
        "",
        "## Summary",
        "",
    ]
    lines.extend(f"- {line}" for line in payload["narrative"])
    lines.extend(
        [
            "",
            "## Figures",
            "",
            f"![training curves]({payload['training_curves_name']})",
            "",
            f"![eval curves]({payload['eval_curves_name']})",
            "",
        ]
    )
    return "\n".join(lines)


def _render_html_report(payload: dict[str, object]) -> str:
    bullet_lines = "\n".join(f"<li>{line}</li>" for line in payload["narrative"])
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Chapter 3 Training Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; line-height: 1.5; }}
    img {{ max-width: 100%; margin: 16px 0; border: 1px solid #ddd; }}
    code {{ background: #f4f4f4; padding: 2px 4px; }}
  </style>
</head>
<body>
  <h1>Chapter 3 Training Report</h1>
  <p>Episodes: {payload['episodes']} | Eval points: {payload['eval_points']} | Best eval episode: {payload['best_eval_episode'] if payload['best_eval_episode'] is not None else 'n/a'}</p>
  <h2>Summary</h2>
  <ul>
    {bullet_lines}
  </ul>
  <h2>Figures</h2>
  <p><code>{payload['training_curves_name']}</code></p>
  <img src="{payload['training_curves_name']}" alt="Training curves" />
  <p><code>{payload['eval_curves_name']}</code></p>
  <img src="{payload['eval_curves_name']}" alt="Eval curves" />
</body>
</html>
"""


def _episode_number(row: dict[str, str]) -> float:
    return _as_float(row.get("episode")) or 0.0


def _first_metric(rows: list[dict[str, str]], metric_names: tuple[str, ...]) -> str | None:
    for metric_name in metric_names:
        if _has_metric(rows, metric_name):
            return metric_name
    return None


def _has_metric(rows: list[dict[str, str]], metric_name: str) -> bool:
    return any(row.get(metric_name) not in (None, "") for row in rows)


def _loss_fragment(row: dict[str, str], loss_metrics: list[str]) -> str:
    if not loss_metrics:
        return "loss=n/a"
    return "loss=" + ", ".join(f"{metric}={_format_metric(row, metric)}" for metric in loss_metrics)


def _describe_delta(first_row: dict[str, str], last_row: dict[str, str], metric_name: str | None) -> str | None:
    if metric_name is None:
        return None
    first_value = _as_float(first_row.get(metric_name))
    last_value = _as_float(last_row.get(metric_name))
    if first_value is None or last_value is None:
        return None
    delta = last_value - first_value
    direction = "up" if delta > 0 else "down" if delta < 0 else "flat"
    return f"{metric_name} moved {direction} by {abs(delta):.4f} ({first_value:.4f} -> {last_value:.4f})"


def _format_metric(row: dict[str, str], metric_name: str | None) -> str:
    if metric_name is None:
        return "n/a"
    return _format_number(row.get(metric_name))


def _as_float(value: object) -> float | None:
    if value in (None, ""):
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered == "true":
            return 1.0
        if lowered == "false":
            return 0.0
    return float(value)


def _format_number(value: object) -> str:
    number = _as_float(value)
    if number is None:
        return "n/a"
    return f"{number:.4f}"
