from __future__ import annotations

import argparse
import json
from pathlib import Path

from ch3.configs import Chapter3EvaluationConfig
from ch3.eval.evaluator import Chapter3PlacementEvaluator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Chapter 3 placement baseline evaluator")
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--algorithms", nargs="+", default=["random", "greedy", "genetic", "simulated_annealing"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-edge-servers", type=int, default=28)
    parser.add_argument("--num-users", type=int, default=280)
    parser.add_argument("--num-services", type=int, default=16)
    parser.add_argument("--workload-profile", type=str, default="standard")
    parser.add_argument("--edge-connection-density", type=float, default=0.04)
    parser.add_argument("--cache-capacity-ratio", type=float, default=0.18)
    parser.add_argument("--base-wired-delay-ms", type=float, default=4.0)
    parser.add_argument("--distance-delay-scale", type=float, default=80.0)
    parser.add_argument("--base-bandwidth-mbps", type=float, default=90.0)
    parser.add_argument("--distance-bandwidth-scale", type=float, default=140.0)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[2] / "results" / "ch3")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--scene-seeds", nargs="*", type=int, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = Chapter3EvaluationConfig(
        dataset_root=args.dataset_root,
        seed=args.seed,
        num_edge_servers=args.num_edge_servers,
        num_users=args.num_users,
        num_services=args.num_services,
        workload_profile=args.workload_profile,
        edge_connection_density=args.edge_connection_density,
        cache_capacity_ratio=args.cache_capacity_ratio,
        base_wired_delay_ms=args.base_wired_delay_ms,
        distance_delay_scale=args.distance_delay_scale,
        base_bandwidth_mbps=args.base_bandwidth_mbps,
        distance_bandwidth_scale=args.distance_bandwidth_scale,
        episodes=args.episodes,
        algorithms=tuple(args.algorithms),
        output_dir=args.output_dir,
        scene_seeds=tuple(args.scene_seeds) if args.scene_seeds else None,
        model_path=args.model_path,
    )
    summary = Chapter3PlacementEvaluator(config=config).evaluate()
    print(json.dumps({"summary": summary, "output_dir": str(args.output_dir)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
