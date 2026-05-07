from __future__ import annotations

import json
from pathlib import Path

from ch3.algorithms.dummy_placement import Chapter3DummyPlacementAlgorithm
from ch3.configs.standard import Chapter3StandardConfig
from ch3.objectives.qos_first import compute_qos_first_score
from foundation.scenes.builder import SceneBuilder
from foundation.simulator.runner import SimulationRunner


def run_smoke():
    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3StandardConfig(dataset_root=repo_root / "data")
    scene = SceneBuilder(config.dataset_root).build(config.to_scene_spec())
    metrics = SimulationRunner().run(scene, Chapter3DummyPlacementAlgorithm())
    chapter_score = compute_qos_first_score(
        avg_response_time_ms=metrics.avg_response_time_ms,
        success_rate=metrics.success_rate,
        image_pull_cost=metrics.image_pull_cost,
        resource_cost=metrics.resource_cost,
    )
    return {
        "scene_fingerprint": scene.fingerprint(),
        "metrics": metrics.to_dict(),
        "chapter_score": chapter_score,
    }


def main() -> None:
    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
