from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path


EXPECTED_CONDA_ENV = "container-scheduler"


def ensure_container_scheduler_environment(*, required_modules: tuple[str, ...] = ("torch", "torch_geometric")) -> dict[str, str]:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    env_name = os.environ.get("CONDA_DEFAULT_ENV")
    prefix_name = Path(sys.prefix).name
    executable = Path(sys.executable)
    if env_name != EXPECTED_CONDA_ENV and prefix_name != EXPECTED_CONDA_ENV and EXPECTED_CONDA_ENV not in str(executable):
        raise RuntimeError(
            f"TS-GAT-DQL must run in the '{EXPECTED_CONDA_ENV}' conda environment. "
            f"Current executable: {sys.executable}"
        )
    for module_name in required_modules:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            raise RuntimeError(
                f"Missing required dependency '{module_name}' in environment '{EXPECTED_CONDA_ENV}': {exc}"
            ) from exc
    return {
        "env_name": EXPECTED_CONDA_ENV if prefix_name == EXPECTED_CONDA_ENV or EXPECTED_CONDA_ENV in str(executable) else (env_name or prefix_name),
        "python": sys.executable,
    }
