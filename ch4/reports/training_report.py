from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt

from foundation.plotting import apply_thesis_style, ema_smooth, finish_axes, save_figure


METRIC_LABELS = {
    "team_reward_mean": "团队奖励",
    "cloud_reward_mean": "云侧奖励",
    "container_reward_mean": "容器侧奖励",
    "central_actor_loss_last": "云侧策略损失",
    "central_critic_loss_last": "云侧价值损失",
    "container_actor_loss_last": "边侧策略损失",
    "container_critic_loss_last": "边侧价值损失",
    "central_entropy_last": "云侧熵",
    "container_entropy_last": "边侧熵",
    "success_rate": "成功率",
    "timeout_rate": "超时率",
    "avg_response_time_ms": "平均响应时间",
    "total_operating_cost": "总运行成本",
    "qos_feasible": "QoS 可行率",
    "lyapunov_queue_mean": "李雅普诺夫队列均值",
    "deployment_quality_mean": "部署质量",
    "scale_up_count": "扩容次数",
    "scale_down_count": "缩容次数",
    "migration_count": "迁移次数",
    "eval_success_rate": "评估成功率",
    "eval_timeout_rate": "评估超时率",
    "eval_avg_response_time_ms": "评估平均响应时间",
    "eval_total_operating_cost": "评估总运行成本",
    "eval_qos_feasible": "评估 QoS 可行率",
    "eval_deployment_quality_mean": "评估部署质量",
    "eval_runtime_objective": "评估运行目标值",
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

    report_payload = _build_report_payload(metrics_rows, eval_rows, training_curves_path.name, eval_curves_path.name)
    report_md_path.write_text(_render_markdown_report(report_payload), encoding="utf-8")
    report_html_path.write_text(_render_html_report(report_payload), encoding="utf-8")

    written = {
        "training_curves_png": training_curves_path,
        "eval_curves_png": eval_curves_path,
        "report_md": report_md_path,
        "report_html": report_html_path,
    }
    (report_dir / "report_index.json").write_text(
        json.dumps({name: str(path) for name, path in written.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    written["report_index_json"] = report_dir / "report_index.json"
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
    episodes = [_as_float(row.get("episode")) for row in rows]
    _plot_panel(
        axes[0],
        episodes,
        rows,
        ("team_reward_mean", "cloud_reward_mean", "container_reward_mean"),
        title="训练奖励变化",
        x_label="训练轮次",
        trailing_mean_for="team_reward_mean",
    )
    _plot_panel(
        axes[1],
        episodes,
        rows,
        (
            "central_actor_loss_last",
            "central_critic_loss_last",
            "container_actor_loss_last",
            "container_critic_loss_last",
            "central_entropy_last",
            "container_entropy_last",
        ),
        title="训练损失与熵",
        x_label="训练轮次",
    )
    _plot_panel(
        axes[2],
        episodes,
        rows,
        ("success_rate", "timeout_rate", "avg_response_time_ms", "total_operating_cost"),
        title="训练性能指标",
        x_label="训练轮次",
    )
    _plot_panel(
        axes[3],
        episodes,
        rows,
        (
            "qos_feasible",
            "lyapunov_queue_mean",
            "deployment_quality_mean",
            "scale_up_count",
            "scale_down_count",
            "migration_count",
        ),
        title="稳定性与动作统计",
        x_label="训练轮次",
    )
    figure.tight_layout()
    save_figure(figure, output_path)
    plt.close(figure)


def _plot_eval_curves(rows: list[dict[str, str]], output_path: Path) -> None:
    apply_thesis_style(base_font_size=9.5)
    figure, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    episodes = [_as_float(row.get("episode")) for row in rows]
    _plot_panel(axes[0], episodes, rows, ("eval_success_rate", "eval_timeout_rate"), title="评估成功率与超时率", x_label="评估轮次")
    _plot_panel(axes[1], episodes, rows, ("eval_avg_response_time_ms",), title="评估响应时间", x_label="评估轮次")
    _plot_panel(axes[2], episodes, rows, ("eval_total_operating_cost", "eval_runtime_objective"), title="评估成本与目标值", x_label="评估轮次")
    _plot_panel(axes[3], episodes, rows, ("eval_qos_feasible", "eval_deployment_quality_mean"), title="评估稳定性", x_label="评估轮次")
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
        sample = [value for value in values[max(0, index - window + 1): index + 1] if value is not None]
        smoothed.append((sum(sample) / len(sample)) if sample else None)
    return smoothed


def _build_report_payload(
    metrics_rows: list[dict[str, str]],
    eval_rows: list[dict[str, str]],
    training_curves_name: str,
    eval_curves_name: str,
) -> dict[str, object]:
    best_eval = _pick_best_eval_row(eval_rows)
    last_eval = eval_rows[-1] if eval_rows else None
    last_training = metrics_rows[-1] if metrics_rows else None
    return {
        "episodes": len(metrics_rows),
        "eval_points": len(eval_rows),
        "training_curves_name": training_curves_name,
        "eval_curves_name": eval_curves_name,
        "best_eval": best_eval,
        "last_eval": last_eval,
        "last_training": last_training,
        "narrative": _narrative_lines(metrics_rows, eval_rows),
    }


def _narrative_lines(metrics_rows: list[dict[str, str]], eval_rows: list[dict[str, str]]) -> list[str]:
    if not metrics_rows:
        return ["No training metrics were recorded."]
    lines = []
    last_training = metrics_rows[-1]
    lines.append(
        "Training finished at episode "
        f"{int(_as_float(last_training.get('episode')) or 0)} with success_rate="
        f"{_format_number(last_training.get('success_rate'))}, timeout_rate={_format_number(last_training.get('timeout_rate'))}, "
        f"avg_response_time_ms={_format_number(last_training.get('avg_response_time_ms'))}."
    )
    if _has_metric(metrics_rows, "team_reward_mean"):
        lines.append(
            "Team reward trend ends at "
            f"{_format_number(last_training.get('team_reward_mean'))}; cloud reward="
            f"{_format_number(last_training.get('cloud_reward_mean'))}, container reward="
            f"{_format_number(last_training.get('container_reward_mean'))}."
        )
    if _has_metric(metrics_rows, "central_actor_loss_last") or _has_metric(metrics_rows, "container_actor_loss_last"):
        lines.append(
            "Latest PPO losses: central actor="
            f"{_format_number(last_training.get('central_actor_loss_last'))}, central critic="
            f"{_format_number(last_training.get('central_critic_loss_last'))}, container actor="
            f"{_format_number(last_training.get('container_actor_loss_last'))}, container critic="
            f"{_format_number(last_training.get('container_critic_loss_last'))}."
        )
    if eval_rows:
        best_eval = _pick_best_eval_row(eval_rows)
        last_eval = eval_rows[-1]
        lines.append(
            "Best eval checkpoint is episode "
            f"{int(_as_float(best_eval.get('episode')) or 0)} with eval_success_rate="
            f"{_format_number(best_eval.get('eval_success_rate'))}, eval_timeout_rate="
            f"{_format_number(best_eval.get('eval_timeout_rate'))}, eval_avg_response_time_ms="
            f"{_format_number(best_eval.get('eval_avg_response_time_ms'))}."
        )
        lines.append(
            "Last eval checkpoint is episode "
            f"{int(_as_float(last_eval.get('episode')) or 0)} with total cost="
            f"{_format_number(last_eval.get('eval_total_operating_cost'))}."
        )
    else:
        lines.append("No evaluation history was recorded for this run.")
    return lines


def _pick_best_eval_row(rows: list[dict[str, str]]) -> dict[str, str] | None:
    if not rows:
        return None
    return min(
        rows,
        key=lambda row: (
            -(_as_float(row.get("eval_qos_feasible")) or 0.0),
            _as_float(row.get("eval_timeout_rate")) if row.get("eval_timeout_rate") not in (None, "") else float("inf"),
            -(_as_float(row.get("eval_success_rate")) or 0.0),
            _as_float(row.get("eval_total_operating_cost")) if row.get("eval_total_operating_cost") not in (None, "") else float("inf"),
            _as_float(row.get("eval_avg_response_time_ms")) if row.get("eval_avg_response_time_ms") not in (None, "") else float("inf"),
        ),
    )


def _render_markdown_report(payload: dict[str, object]) -> str:
    lines = [
        "# Chapter 4 Training Report",
        "",
        f"- Episodes: {payload['episodes']}",
        f"- Eval points: {payload['eval_points']}",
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
  <title>Chapter 4 Training Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; line-height: 1.5; }}
    img {{ max-width: 100%; margin: 16px 0; border: 1px solid #ddd; }}
    code {{ background: #f4f4f4; padding: 2px 4px; }}
  </style>
</head>
<body>
  <h1>Chapter 4 Training Report</h1>
  <p>Episodes: {payload['episodes']} | Eval points: {payload['eval_points']}</p>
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


def _has_metric(rows: list[dict[str, str]], metric_name: str) -> bool:
    return any(row.get(metric_name) not in (None, "") for row in rows)
