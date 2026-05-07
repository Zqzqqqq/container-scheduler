from __future__ import annotations

from collections.abc import Mapping


def record_metric(store: dict[str, list[float]], name: str, value: float | int | None) -> None:
    if value is None:
        return
    store.setdefault(str(name), []).append(float(value))


def summarize_metrics(store: Mapping[str, list[float]]) -> dict[str, float | int | None]:
    summary: dict[str, float | int | None] = {}
    for name, values in store.items():
        if not values:
            continue
        summary[f"{name}_count"] = len(values)
        summary[f"{name}_sum"] = float(sum(values))
        summary[f"{name}_mean"] = float(sum(values) / len(values))
        summary[f"{name}_min"] = float(min(values))
        summary[f"{name}_max"] = float(max(values))
        summary[f"{name}_last"] = float(values[-1])
    return summary


def prefixed_keys(values: Mapping[str, object] | None, prefix: str) -> dict[str, object]:
    if not values:
        return {}
    return {f"{prefix}{key}": value for key, value in values.items()}
