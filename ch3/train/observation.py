from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from ch3.objectives import summary_is_better


def prefixed_keys(values: dict[str, object] | None, prefix: str) -> dict[str, object]:
    if not values:
        return {}
    return {f"{prefix}{key}": value for key, value in values.items()}


def collect_fieldnames(rows: Iterable[dict[str, object]]) -> list[str]:
    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key in seen:
                continue
            seen.add(key)
            fieldnames.append(key)
    return fieldnames


def write_csv_rows(path: Path, rows: list[dict[str, object]], *, fieldnames: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_fieldnames = fieldnames or collect_fieldnames(rows)
    if not resolved_fieldnames:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=resolved_fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in resolved_fieldnames})
    return path


def extract_prefixed_summary(row: dict[str, object], *, prefix: str = "eval_") -> dict[str, object]:
    summary: dict[str, object] = {}
    for key, value in row.items():
        if key.startswith(prefix):
            summary[key[len(prefix):]] = value
    return summary


def best_eval_episode(rows: list[dict[str, object]]) -> int | None:
    best_summary: dict[str, object] | None = None
    best_episode: int | None = None
    for row in rows:
        summary = extract_prefixed_summary(row)
        if not summary:
            continue
        if summary_is_better(summary, best_summary):
            best_summary = summary
            episode = row.get("episode")
            best_episode = int(episode) if episode not in (None, "") else None
    return best_episode


def make_training_row(
    summary: dict[str, object],
    *,
    episode: int,
    algorithm: str,
    eval_summary: dict[str, object] | None,
    eval_ran: bool,
) -> dict[str, object]:
    row = {
        "episode": int(episode),
        "algorithm": algorithm,
        "eval_ran": 1.0 if eval_ran else 0.0,
    }
    row.update(summary)
    row.update(prefixed_keys(eval_summary, "eval_"))
    return row


def make_eval_history_row(*, episode: int, eval_seeds: tuple[int, ...], eval_summary: dict[str, object]) -> dict[str, object]:
    row = {
        "episode": int(episode),
        "scene_seed_batch": ",".join(str(seed) for seed in eval_seeds),
    }
    row.update(prefixed_keys(eval_summary, "eval_"))
    return row


def build_artifacts(
    *,
    metrics_path: Path,
    system_metrics_path: Path,
    eval_history_path: Path,
    report_artifacts: dict[str, Path],
) -> dict[str, str]:
    artifacts = {
        "metrics_csv": str(metrics_path),
        "system_metrics_csv": str(system_metrics_path),
        "eval_history_csv": str(eval_history_path),
    }
    for name, path in report_artifacts.items():
        artifacts[name] = str(path)
    return artifacts
