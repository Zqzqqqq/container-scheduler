from __future__ import annotations

import os
from dataclasses import fields
from dataclasses import dataclass
from pathlib import Path


DATA_DIR_ENV_VAR = "CONTAINER_MIGRATION_DATA_DIR"


@dataclass(frozen=True, slots=True)
class DataPaths:
    root: Path
    edge_servers: Path
    users: Path
    services: Path
    job_types: Path
    call_graph: Path
    layer_templates: Path


def resolve_data_paths(root: Path | str | None = None) -> DataPaths:
    override = os.environ.get(DATA_DIR_ENV_VAR)
    if root is None:
        base = Path(override) if override else Path(__file__).resolve().parents[2] / "data"
    else:
        candidate = Path(root)
        if override and not candidate.is_absolute() and candidate.parts and candidate.parts[0] == "data":
            base = Path(override).joinpath(*candidate.parts[1:])
        else:
            base = candidate
    base = base.expanduser().resolve()
    paths = DataPaths(
        root=base,
        edge_servers=base / "edge_servers_cbd.csv",
        users=base / "users.csv",
        services=base / "processed" / "services_real.csv",
        job_types=base / "processed" / "job_types_real.csv",
        call_graph=base / "processed" / "call_graph.csv",
        layer_templates=base / "processed" / "service_type_layers.json",
    )
    missing = []
    for field in fields(DataPaths):
        value = getattr(paths, field.name)
        if isinstance(value, Path) and not value.exists():
            missing.append(str(value))
    if missing:
        raise FileNotFoundError(f"Missing required dataset files: {missing}")
    return paths
