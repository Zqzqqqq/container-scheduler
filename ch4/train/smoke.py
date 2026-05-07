from __future__ import annotations

import json
from pathlib import Path

from ch4.configs import Chapter4TrainingConfig
from ch4.train.cloud_container_marl import run_training


def run_smoke() -> dict[str, object]:
    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter4TrainingConfig(
        dataset_root=repo_root / "data",
        num_edge_servers=4,
        num_users=24,
        num_services=4,
        episode_time_ms=5_000,
        episodes=1,
        train_seeds=(42,),
        eval_seeds=(142,),
        eval_interval=1,
        model_dir=repo_root / "models" / "ch4" / "smoke",
        force_rule_based=True,
    )
    return run_training(config, skip_runtime_checks=True)


def main() -> None:
    print(json.dumps(run_smoke(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
