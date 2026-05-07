"""Chapter 5 analytic evaluation CLI.

Usage::

    python -m ch5.eval.cli --seed 42 --scenario-set full
    python -m ch5.eval.cli --scenario-set full --pareto
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from ch5.configs.default import DEFAULT_LAMBDA_VALUES, DEFAULT_METHODS, Chapter5Config
from ch5.eval.evaluator import (
    build_problem_from_scene,
    build_scenarios,
    evaluate_methods,
    evaluate_pareto_sweep,
    print_summary,
    resolve_methods,
    write_results,
)
from foundation.scenes.builder import SceneBuilder

LOGGER = logging.getLogger("ch5_eval_cli")


def _find_dataset_root() -> Path:
    candidates = [
        Path(__file__).resolve().parents[2] / "data",
        Path("data"),
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError("Cannot locate data/ directory")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chapter 5 analytic robustness-cost evaluation.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-edge-servers", type=int, default=15)
    parser.add_argument("--num-users", type=int, default=150)
    parser.add_argument("--num-services", type=int, default=20)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=list(DEFAULT_METHODS),
    )
    parser.add_argument(
        "--scenario-set",
        choices=["smoke", "full"],
        default="smoke",
    )
    parser.add_argument("--guard-ratio", type=float, default=0.20)
    parser.add_argument("--pareto", action="store_true", help="Run Pareto lambda sweep")
    parser.add_argument(
        "--output",
        default="results/ch5_analytic/ch5_main.csv",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    dataset_root = _find_dataset_root()
    config = Chapter5Config(
        dataset_root=dataset_root,
        seed=args.seed,
        num_edge_servers=args.num_edge_servers,
        num_users=args.num_users,
        num_services=args.num_services,
    )
    spec = config.to_scene_spec()
    LOGGER.info(
        "Building scene: %d servers, %d users, %d services, seed=%d",
        spec.num_edge_servers,
        spec.num_users,
        spec.num_services,
        spec.seed,
    )
    scene = SceneBuilder(dataset_root).build(spec)

    methods = resolve_methods(args.methods)
    scenarios = build_scenarios(args.scenario_set)

    all_rows = []
    for scenario in scenarios:
        problem = build_problem_from_scene(
            scene, scenario, seed=args.seed, guard_ratio=args.guard_ratio,
        )
        LOGGER.info(
            "Evaluating scenario=%s methods=%s services=%d nodes=%d push_budget=%d",
            scenario.name,
            ",".join(methods),
            len(problem.services),
            len(problem.nodes),
            problem.push_budget,
        )
        rows = evaluate_methods(problem, methods, seed=args.seed)
        for row in rows:
            row["scenario"] = scenario.name
            row["guard_ratio"] = args.guard_ratio
            all_rows.append(row)

    write_results(all_rows, args.output)
    print_summary(all_rows)
    print(f"\nSaved results to {args.output}")

    if args.pareto:
        pareto_output = str(args.output).replace(".csv", "_pareto.csv")
        LOGGER.info("Running Pareto sweep with lambda values: %s", DEFAULT_LAMBDA_VALUES)
        for scenario in scenarios:
            problem = build_problem_from_scene(
                scene, scenario, seed=args.seed, guard_ratio=args.guard_ratio,
            )
            pareto_rows = evaluate_pareto_sweep(
                problem, methods, DEFAULT_LAMBDA_VALUES, seed=args.seed,
            )
            for row in pareto_rows:
                row["scenario"] = scenario.name
                row["guard_ratio"] = args.guard_ratio
                all_rows.extend(pareto_rows)
        write_results(all_rows, pareto_output)
        print(f"Saved Pareto results to {pareto_output}")


if __name__ == "__main__":
    main()
