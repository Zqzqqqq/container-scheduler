from __future__ import annotations

import json
from pathlib import Path

from foundation.contracts.scenes import SceneSpec
from foundation.scenes.builder import SceneBuilder
from foundation.simulator.algorithms import NoOpPlacementAlgorithm
from foundation.simulator.runner import SimulationRunner


def run_smoke() -> dict[str, object]:
    repo_root = Path(__file__).resolve().parents[1]
    scene = SceneBuilder(repo_root / "data").build(
        SceneSpec(
            dataset_root=repo_root / "data",
            num_edge_servers=10,
            num_users=50,
            num_services=5,
            seed=42,
        )
    )
    metrics = SimulationRunner().run(scene, NoOpPlacementAlgorithm())
    return {
        "scene_fingerprint": scene.fingerprint(),
        "metrics": metrics.to_dict(),
    }


def main() -> None:
    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
