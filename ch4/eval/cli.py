from __future__ import annotations

import argparse
import json
from pathlib import Path

from ch4.configs import Chapter4EvaluationConfig
from ch4.eval.evaluator import Chapter4Evaluator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Chapter 4 runtime-control policies")
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--algorithms", nargs="+", default=["no_scaling", "threshold_scaling"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-edge-servers", type=int, default=50)
    parser.add_argument("--num-users", type=int, default=300)
    parser.add_argument("--num-services", type=int, default=12)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[2] / "results" / "ch4")
    parser.add_argument("--checkpoint-path", type=Path, default=None)
    parser.add_argument("--response-time-target-ms", type=float, default=250.0)
    parser.add_argument("--response-time-weight", type=float, default=0.05)
    parser.add_argument("--resource-time-cost-weight", type=float, default=1.0)
    parser.add_argument("--pull-cost-weight", type=float, default=1.0)
    parser.add_argument("--migration-cost-weight", type=float, default=1.0)
    parser.add_argument("--cloud-resource-penalty-weight", type=float, default=0.5)
    parser.add_argument("--cloud-pull-penalty-weight", type=float, default=0.25)
    parser.add_argument("--cloud-action-penalty-weight", type=float, default=0.05)
    parser.add_argument("--container-locality-gain-weight", type=float, default=0.25)
    parser.add_argument("--container-migration-penalty-weight", type=float, default=0.5)
    parser.add_argument("--container-action-penalty-weight", type=float, default=0.05)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = Chapter4EvaluationConfig(
        dataset_root=args.dataset_root,
        seed=args.seed,
        num_edge_servers=args.num_edge_servers,
        num_users=args.num_users,
        num_services=args.num_services,
        episodes=args.episodes,
        algorithms=tuple(args.algorithms),
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint_path,
        response_time_target_ms=args.response_time_target_ms,
        response_time_weight=args.response_time_weight,
        resource_time_cost_weight=args.resource_time_cost_weight,
        pull_cost_weight=args.pull_cost_weight,
        migration_cost_weight=args.migration_cost_weight,
        cloud_resource_penalty_weight=float(getattr(args, "cloud_resource_penalty_weight", 0.5)),
        cloud_pull_penalty_weight=float(getattr(args, "cloud_pull_penalty_weight", 0.25)),
        cloud_action_penalty_weight=float(getattr(args, "cloud_action_penalty_weight", 0.05)),
        container_locality_gain_weight=float(getattr(args, "container_locality_gain_weight", 0.25)),
        container_migration_penalty_weight=float(getattr(args, "container_migration_penalty_weight", 0.5)),
        container_action_penalty_weight=float(getattr(args, "container_action_penalty_weight", 0.05)),
    )
    summary, written = Chapter4Evaluator(config=config).evaluate()
    payload = {
        "summary": summary,
        "written": {name: str(path) for name, path in written.items()},
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
