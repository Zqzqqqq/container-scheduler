from __future__ import annotations

import json
from pathlib import Path

from ch4.configs import Chapter4EvaluationConfig
from ch4.eval.evaluator import Chapter4Evaluator


def run_smoke() -> dict[str, object]:
    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter4EvaluationConfig(
        dataset_root=repo_root / "data",
        num_edge_servers=4,
        num_users=120,
        num_services=4,
        workload_profile="standard",
        episode_time_ms=30000,
        episodes=1,
        output_dir=repo_root / "results" / "ch4" / "smoke",
    )
    summary, written = Chapter4Evaluator(config=config).evaluate()
    return {
        "summary": summary,
        "written": {name: str(path) for name, path in written.items()},
    }


def main() -> None:
    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
