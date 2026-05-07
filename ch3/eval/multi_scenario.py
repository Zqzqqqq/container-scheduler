"""Multi-scenario comparative evaluation across workload profiles.

Runs all algorithms under light / standard / heavy workloads to produce
a comprehensive comparison table for the thesis.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from ch3.algorithms import (
    Chapter3GNNDRLPaperPlacementAlgorithm,
    Chapter3RSDQLPaperPlacementAlgorithm,
    Chapter3TSGATDQLPlacementAlgorithm,
    build_algorithm_suite,
)
from ch3.configs import (
    Chapter3EvaluationConfig,
    Chapter3GNNDRLPaperConfig,
    Chapter3RSDQLPaperConfig,
    Chapter3TSGATDQLConfig,
)
from ch3.eval.evaluator import Chapter3PlacementEvaluator

REPO_ROOT = Path(__file__).resolve().parents[2]

WORKLOAD_PROFILES = ("light", "standard", "heavy")

SCENE_SEEDS = (142, 143, 144, 145, 146)

DISPLAY_COLUMNS = (
    ("algorithm", "<22", "s"),
    ("success_rate", ">8", ".4f"),
    ("success_sla_feasible", ">7", ".2f"),
    ("avg_response_time_ms", ">10", ".1f"),
    ("secondary_objective_score", ">8", ".4f"),
    ("image_pull_cost", ">10", ".1f"),
    ("resource_cost", ">10", ".1f"),
    ("runtime_objective", ">12", ".1f"),
)


def _header():
    parts = []
    for col, align, _ in DISPLAY_COLUMNS:
        label = {
            "algorithm": "Algorithm",
            "success_rate": "Success",
            "success_sla_feasible": "SLA_OK",
            "avg_response_time_ms": "Resp(ms)",
            "secondary_objective_score": "SecObj",
            "image_pull_cost": "ImgCost",
            "resource_cost": "ResCost",
            "runtime_objective": "RuntimeObj",
        }.get(col, col)
        width = int(align[1:])
        parts.append(f"{label:{align[0]}{width}s}")
    return "  ".join(parts)


def _row(data: dict) -> str:
    parts = []
    for col, align, fmt in DISPLAY_COLUMNS:
        val = data.get(col, "")
        width = int(align[1:])
        if isinstance(val, float):
            parts.append(f"{val:{align[0]}{width}{fmt}}")
        else:
            parts.append(f"{str(val):{align[0]}{width}s}")
    return "  ".join(parts)


def _find_best_checkpoint(model_dir: Path, algorithm_name: str) -> Path | None:
    algo_dir = model_dir / algorithm_name
    if not algo_dir.exists():
        return None
    runs = sorted(algo_dir.iterdir())
    if not runs:
        return None
    latest = runs[-1]
    best = latest / "best.pt"
    return best if best.exists() else (latest / "last.pt" if (latest / "last.pt").exists() else None)


def _build_all_algorithms(
    config: Chapter3EvaluationConfig,
    *,
    tsgatdql_path: Path | None,
    rsdql_path: Path | None,
    gnndrl_path: Path | None,
) -> dict[str, object]:
    suite = build_algorithm_suite(seed=config.seed)
    algorithms: dict[str, object] = {}

    for name in ("random", "greedy", "genetic", "simulated_annealing"):
        if name in suite:
            algorithms[name] = suite[name]

    if tsgatdql_path and tsgatdql_path.exists():
        algorithms["ts_gat_dql"] = Chapter3TSGATDQLPlacementAlgorithm(
            config=Chapter3TSGATDQLConfig(
                dataset_root=config.dataset_root,
                num_edge_servers=config.num_edge_servers,
                num_users=config.num_users,
                num_services=config.num_services,
                workload_profile=config.workload_profile,
                arrival_pattern=config.arrival_pattern,
                edge_connection_density=config.edge_connection_density,
                cache_capacity_ratio=config.cache_capacity_ratio,
                edge_host_bounds=config.edge_host_bounds,
                edge_frequency_bounds_ghz=config.edge_frequency_bounds_ghz,
                base_wired_delay_ms=config.base_wired_delay_ms,
                distance_delay_scale=config.distance_delay_scale,
                base_bandwidth_mbps=config.base_bandwidth_mbps,
                distance_bandwidth_scale=config.distance_bandwidth_scale,
            ),
            model_path=tsgatdql_path,
        )

    if rsdql_path and rsdql_path.exists():
        algorithms["rsdql_paper"] = Chapter3RSDQLPaperPlacementAlgorithm(
            config=Chapter3RSDQLPaperConfig(
                dataset_root=config.dataset_root,
                num_edge_servers=config.num_edge_servers,
                num_users=config.num_users,
                num_services=config.num_services,
                workload_profile=config.workload_profile,
                arrival_pattern=config.arrival_pattern,
                edge_connection_density=config.edge_connection_density,
                cache_capacity_ratio=config.cache_capacity_ratio,
                edge_host_bounds=config.edge_host_bounds,
                edge_frequency_bounds_ghz=config.edge_frequency_bounds_ghz,
                base_wired_delay_ms=config.base_wired_delay_ms,
                distance_delay_scale=config.distance_delay_scale,
                base_bandwidth_mbps=config.base_bandwidth_mbps,
                distance_bandwidth_scale=config.distance_bandwidth_scale,
            ),
            model_path=rsdql_path,
        )

    if gnndrl_path and gnndrl_path.exists():
        algorithms["gnndrl_paper"] = Chapter3GNNDRLPaperPlacementAlgorithm(
            config=Chapter3GNNDRLPaperConfig(
                dataset_root=config.dataset_root,
                num_edge_servers=config.num_edge_servers,
                num_users=config.num_users,
                num_services=config.num_services,
                workload_profile=config.workload_profile,
                arrival_pattern=config.arrival_pattern,
                edge_connection_density=config.edge_connection_density,
                cache_capacity_ratio=config.cache_capacity_ratio,
                edge_host_bounds=config.edge_host_bounds,
                edge_frequency_bounds_ghz=config.edge_frequency_bounds_ghz,
                base_wired_delay_ms=config.base_wired_delay_ms,
                distance_delay_scale=config.distance_delay_scale,
                base_bandwidth_mbps=config.base_bandwidth_mbps,
                distance_bandwidth_scale=config.distance_bandwidth_scale,
            ),
            model_path=gnndrl_path,
        )

    return algorithms


def run_multi_scenario(
    *,
    output_dir: Path | None = None,
) -> dict[str, list[dict]]:
    model_base = REPO_ROOT / "models" / "ch3"
    tsgatdql_path = _find_best_checkpoint(model_base, "ts_gat_dql")
    rsdql_path = _find_best_checkpoint(model_base, "rsdql_paper")
    gnndrl_path = _find_best_checkpoint(model_base, "gnndrl_paper")

    if output_dir is None:
        output_dir = REPO_ROOT / "results" / "ch3" / "multi_scenario" / datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"TS-GAT-DQL model: {tsgatdql_path}")
    print(f"RSDQL model:      {rsdql_path}")
    print(f"GNNDRL model:     {gnndrl_path}")
    print(f"Output:           {output_dir}")
    print()

    all_results: dict[str, list[dict]] = {}

    for profile in WORKLOAD_PROFILES:
        print(f"{'=' * 120}")
        print(f"  Workload: {profile.upper()}")
        print(f"{'=' * 120}")

        config = Chapter3EvaluationConfig(
            dataset_root=REPO_ROOT / "data",
            episodes=len(SCENE_SEEDS),
            algorithms=tuple(),
            scene_seeds=SCENE_SEEDS,
            workload_profile=profile,
            output_dir=output_dir / profile,
        )

        algorithms = _build_all_algorithms(
            config,
            tsgatdql_path=tsgatdql_path,
            rsdql_path=rsdql_path,
            gnndrl_path=gnndrl_path,
        )

        rows = Chapter3PlacementEvaluator(config=config).evaluate(algorithms=algorithms)
        all_results[profile] = rows

        print(f"  {_header()}")
        print(f"  {'-' * 116}")
        for row in rows:
            print(f"  {_row(row)}")
        print()

    combined_path = output_dir / "all_scenarios.json"
    combined_path.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(f"Saved combined results to: {combined_path}")
    return all_results


def main() -> None:
    run_multi_scenario()


if __name__ == "__main__":
    main()
