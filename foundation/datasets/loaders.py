from __future__ import annotations

import csv
import json
from pathlib import Path

from foundation.datasets.paths import DataPaths
from foundation.entities.models import ImageLayer, JobTaskDefinition, JobTypeDefinition, ServiceDefinition


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_edge_server_records(paths: DataPaths) -> list[dict[str, str]]:
    return _read_csv_rows(paths.edge_servers)


def load_user_records(paths: DataPaths) -> list[dict[str, str]]:
    return _read_csv_rows(paths.users)


def load_job_type_records(paths: DataPaths) -> list[dict[str, str]]:
    return _read_csv_rows(paths.job_types)


def load_call_graph(paths: DataPaths) -> list[dict[str, str]]:
    return _read_csv_rows(paths.call_graph)


def _default_layer_size_bytes(layer_id: str) -> int:
    if layer_id.startswith("L_BASE"):
        return 130_000_000
    if layer_id.startswith("L_RT"):
        return 65_000_000
    if layer_id.startswith("L_FW"):
        return 45_000_000
    if layer_id.startswith("L_LIB"):
        return 28_000_000
    if layer_id.startswith("L_DB"):
        return 50_000_000
    if layer_id.startswith("L_CACHE"):
        return 35_000_000
    if layer_id.startswith("L_MQ"):
        return 40_000_000
    if layer_id.startswith("L_GATEWAY"):
        return 30_000_000
    if layer_id.startswith("L_APP"):
        return 8_000_000
    return 20_000_000


def _split_task_sequence(task_sequence: str) -> tuple[tuple[str, ...], ...]:
    parts: list[str] = []
    buffer: list[str] = []
    depth = 0
    index = 0
    while index < len(task_sequence):
        chunk = task_sequence[index : index + 2]
        char = task_sequence[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth = max(0, depth - 1)
        if chunk == "->" and depth == 0:
            parts.append("".join(buffer).strip())
            buffer.clear()
            index += 2
            continue
        buffer.append(char)
        index += 1
    if buffer:
        parts.append("".join(buffer).strip())

    stages: list[tuple[str, ...]] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("(") and part.endswith(")"):
            stages.append(tuple(token.strip() for token in part[1:-1].split(",") if token.strip()))
        else:
            stages.append((part,))
    return tuple(stages)


def load_service_definitions(paths: DataPaths, num_services: int) -> list[ServiceDefinition]:
    rows = _read_csv_rows(paths.services)
    rows.sort(key=lambda row: int(row.get("total_calls", "0")), reverse=True)
    selected_rows = rows[:num_services]

    templates = json.loads(paths.layer_templates.read_text(encoding="utf-8"))
    template_names = sorted(templates)

    services: list[ServiceDefinition] = []
    for index, row in enumerate(selected_rows):
        template_name = template_names[index % len(template_names)]
        layer_names = templates[template_name]
        layers = []
        for layer_name in layer_names:
            layer_id = layer_name.replace("{service_id}", row["service_id"])
            layers.append(ImageLayer(layer_id=layer_id, size_bytes=_default_layer_size_bytes(layer_id)))
        services.append(
            ServiceDefinition(
                service_id=row["service_id"],
                original_id=row.get("original_id", row["service_id"]),
                total_calls=int(row.get("total_calls", "0")),
                image_layers=tuple(layers),
                cpu_units=int(row["cpu_units"]) if "cpu_units" in row else 2,
                memory_mb=int(row["memory_mb"]) if "memory_mb" in row else 2000,
                storage_mb=int(row["storage_mb"]) if "storage_mb" in row else 2000,
            )
        )
    return services


def load_job_type_definitions(paths: DataPaths, service_ids: set[str]) -> list[JobTypeDefinition]:
    rows = _read_csv_rows(paths.job_types)
    definitions: list[JobTypeDefinition] = []
    for row in rows:
        parsed_stages = _split_task_sequence(row["task_sequence"])
        filtered_stages = [tuple(service_id for service_id in stage if service_id in service_ids) for stage in parsed_stages]
        filtered_stages = [stage for stage in filtered_stages if stage]
        if not filtered_stages:
            continue
        avg_rt = float(row.get("avg_rt", "0.0"))
        task_alpha = 1.0 + max(avg_rt, 0.0) / 50.0
        tasks: list[JobTaskDefinition] = []
        stage_task_ids: list[tuple[str, ...]] = []
        predecessor_ids: tuple[str, ...] = tuple()
        for stage in filtered_stages:
            current_stage_task_ids: list[str] = []
            for service_id in stage:
                task_id = f"task_{len(tasks)}"
                tasks.append(
                    JobTaskDefinition(
                        task_id=task_id,
                        service_id=service_id,
                        predecessors=predecessor_ids,
                        alpha=task_alpha,
                    )
                )
                current_stage_task_ids.append(task_id)
            if current_stage_task_ids:
                stage_task_ids.append(tuple(current_stage_task_ids))
                predecessor_ids = tuple(current_stage_task_ids)
        definitions.append(
            JobTypeDefinition(
                job_type_id=row["job_type"],
                tasks=tuple(tasks),
                stage_task_ids=tuple(stage_task_ids),
                timeout_ms=float(row.get("timeout", "3000")),
                frequency=int(float(row.get("frequency", "1"))),
                avg_response_time_ms=avg_rt,
            )
        )
    return definitions
