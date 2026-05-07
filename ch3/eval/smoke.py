from __future__ import annotations

import json
from pathlib import Path

from ch3.configs import Chapter3EvaluationConfig
from ch3.eval.evaluator import Chapter3PlacementEvaluator


def run_smoke():
    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3EvaluationConfig(
        dataset_root=repo_root / "data",
        num_edge_servers=8,
        num_users=12,
        num_services=4,
        episodes=1,
        algorithms=("random",),
        output_dir=repo_root / "results" / "ch3-smoke",
    )
    summary = Chapter3PlacementEvaluator(config=config).evaluate()
    return {
        "summary": summary,
        "output_dir": str(config.output_dir),
    }


def main() -> None:
    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
