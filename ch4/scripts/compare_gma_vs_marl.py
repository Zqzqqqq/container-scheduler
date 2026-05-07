"""Chapter 4 structured comparison: 3 scenarios x 3 algorithm layers x multi-metric."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ch4.configs import Chapter4EvaluationConfig
from ch4.eval.evaluator import Chapter4Evaluator, TIMEOUT_PENALTY_WEIGHT

REPO_ROOT = Path(__file__).resolve().parents[2]

GMA_RUN = REPO_ROOT / "models/ch4/gma"

MARL_CKPTS_BY_SHAPE = {
    (6, 6): REPO_ROOT / "models/ch4/cloud_container_marl_scaling/2026-03-20-11-04-12_coupled/eval_snapshots/episode_0160/strategy/checkpoints/cloud_container_marl_latest.pt",
    (8, 6): REPO_ROOT / "models/ch4/cloud_container_marl_scaling/2026-03-20-19-47-45_coupled/eval_snapshots/episode_0140/strategy/checkpoints/cloud_container_marl_latest.pt",
    (12, 6): REPO_ROOT / "models/ch4/cloud_container_marl_scaling/2026-03-20-20-00-30_coupled/eval_snapshots/episode_0020/strategy/checkpoints/cloud_container_marl_latest.pt",
}

MARL_CKPTS_BY_SCENARIO: dict[str, Path | None] = {
    "light": REPO_ROOT / "models/ch4/cloud_container_marl_scaling/2026-03-20-20-30-49_coupled/eval_snapshots/episode_0140/strategy/checkpoints/cloud_container_marl_latest.pt",
    "medium": REPO_ROOT / "models/ch4/cloud_container_marl_scaling/2026-03-20-20-30-49_coupled/eval_snapshots/episode_0160/strategy/checkpoints/cloud_container_marl_latest.pt",
}

GMA_CKPTS = {
    (6, 6): REPO_ROOT / "models/ch4/gma/2026-03-20-13-59-45_coupled/gma_latest.pt",
    (8, 6): REPO_ROOT / "models/ch4/gma/2026-03-20-19-47-48_coupled/gma_latest.pt",
    (12, 6): REPO_ROOT / "models/ch4/gma/2026-03-20-21-05-28_coupled/gma_latest.pt",
}

# ---------------------------------------------------------------------------
# Algorithm groups (three layers)
# ---------------------------------------------------------------------------
ABLATION_ALGOS = (
    "no_scaling",
    "cloud_scaling_rl",
    "container_migration_rl",
    "cloud_container_marl_scaling",
)

CROSS_PARADIGM_ALGOS = (
    "gma",
    "trajectory_dependency_hgs",
    "cloud_container_marl_scaling",
)

HEURISTIC_ALGOS = (
    "no_scaling",
    "threshold_scaling",
    "greedy_cost",
)

ALL_ALGOS_UNIQUE = tuple(dict.fromkeys(
    ABLATION_ALGOS + CROSS_PARADIGM_ALGOS + HEURISTIC_ALGOS
))

NEEDS_MARL_CKPT = {"cloud_container_marl_scaling", "cloud_scaling_rl", "container_migration_rl"}
NEEDS_GMA_CKPT = {"gma"}

# ---------------------------------------------------------------------------
# Scenario presets
# ---------------------------------------------------------------------------
_STANDARD_BDC = 0.4

SCENARIOS = {
    "small": dict(
        label="Small (6N/230U/6S/heavy)",
        num_edge_servers=6, num_users=230, num_services=6,
        workload_profile="heavy",
        burst_duty_cycle=_STANDARD_BDC,
        scene_seeds=(42,),
    ),
    "standard": dict(
        label="Standard (8N/310U/6S/heavy)",
        num_edge_servers=8, num_users=310, num_services=6,
        workload_profile="heavy",
        burst_duty_cycle=_STANDARD_BDC,
        scene_seeds=(42,),
    ),
    "large": dict(
        label="Large (12N/380U/6S/heavy)",
        num_edge_servers=12, num_users=380, num_services=6,
        workload_profile="heavy",
        burst_duty_cycle=_STANDARD_BDC,
        scene_seeds=(42,),
    ),
    "light": dict(
        label="Light load (8N/310U/6S/light)",
        num_edge_servers=8, num_users=310, num_services=6,
        workload_profile="light",
        burst_duty_cycle=_STANDARD_BDC,
        scene_seeds=(42,),
    ),
    "medium": dict(
        label="Standard load (8N/310U/6S/standard)",
        num_edge_servers=8, num_users=310, num_services=6,
        workload_profile="standard",
        burst_duty_cycle=_STANDARD_BDC,
        scene_seeds=(42,),
    ),
    "heavy": dict(
        label="Heavy load (8N/310U/6S/heavy)",
        num_edge_servers=8, num_users=310, num_services=6,
        workload_profile="heavy",
        burst_duty_cycle=_STANDARD_BDC,
        scene_seeds=(42,),
    ),
}


_EVAL_TEMPERATURE = 0.5


def _make_config(scenario_key: str, algorithms: tuple[str, ...], checkpoint_path=None):
    s = SCENARIOS[scenario_key]
    seeds = s["scene_seeds"]
    return Chapter4EvaluationConfig(
        dataset_root=REPO_ROOT / "data",
        num_edge_servers=s["num_edge_servers"],
        num_users=s["num_users"],
        num_services=s["num_services"],
        workload_profile=s["workload_profile"],
        burst_duty_cycle=s.get("burst_duty_cycle", 0.2),
        episode_time_ms=60_000,
        episodes=len(seeds),
        scene_seeds=seeds,
        scenario_profile="coupled",
        algorithms=algorithms,
        checkpoint_path=checkpoint_path,
        eval_temperature=_EVAL_TEMPERATURE,
    )


def _get_shape(scenario_key: str) -> tuple[int, int]:
    s = SCENARIOS[scenario_key]
    return (s["num_edge_servers"], s["num_services"])


def _get_marl_ckpt(scenario_key: str) -> Path | None:
    if scenario_key in MARL_CKPTS_BY_SCENARIO:
        ckpt = MARL_CKPTS_BY_SCENARIO[scenario_key]
        if ckpt and ckpt.exists():
            return ckpt
    shape = _get_shape(scenario_key)
    ckpt = MARL_CKPTS_BY_SHAPE.get(shape)
    if ckpt and ckpt.exists():
        return ckpt
    return None


def _get_gma_ckpt(scenario_key: str) -> Path | None:
    shape = _get_shape(scenario_key)
    ckpt = GMA_CKPTS.get(shape)
    if ckpt and ckpt.exists():
        return ckpt
    return None


def _run_all_algos(scenario_key: str) -> dict[str, dict]:
    """Evaluate all unique algorithms for one scenario, returns {algo: row}."""
    no_ckpt = tuple(a for a in ALL_ALGOS_UNIQUE if a not in NEEDS_MARL_CKPT and a not in NEEDS_GMA_CKPT)
    by_algo: dict[str, dict] = {}

    if no_ckpt:
        cfg = _make_config(scenario_key, no_ckpt)
        rows, _ = Chapter4Evaluator(config=cfg).evaluate()
        for r in rows:
            by_algo[r["algorithm"]] = r

    marl_algos = tuple(a for a in ALL_ALGOS_UNIQUE if a in NEEDS_MARL_CKPT)
    if marl_algos:
        ckpt = _get_marl_ckpt(scenario_key)
        for algo in marl_algos:
            cfg = _make_config(scenario_key, (algo,), checkpoint_path=ckpt)
            rows, _ = Chapter4Evaluator(config=cfg).evaluate()
            if rows:
                by_algo[algo] = rows[0]

    gma_algos = tuple(a for a in ALL_ALGOS_UNIQUE if a in NEEDS_GMA_CKPT)
    if gma_algos:
        ckpt = _get_gma_ckpt(scenario_key)
        for algo in gma_algos:
            cfg = _make_config(scenario_key, (algo,), checkpoint_path=ckpt)
            rows, _ = Chapter4Evaluator(config=cfg).evaluate()
            if rows:
                by_algo[algo] = rows[0]

    return by_algo


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------
DISPLAY_NAMES = {
    "no_scaling": "Static (no action)",
    "threshold_scaling": "Threshold Scaling",
    "greedy_cost": "Greedy Cost",
    "cloud_scaling_rl": "JCESM Scaling-only",
    "container_migration_rl": "JCESM Migration-only",
    "cloud_container_marl_scaling": "JCESM (ours)",
    "gma": "GMA",
    "trajectory_dependency_hgs": "HGS",
}

METRIC_COLS = [
    ("RuntimeObj", "runtime_objective", ".1f", 10),
    ("AvgRT", "avg_response_time_ms", ".1f", 8),
    ("TO%", "timeout_rate", ".1%", 6),
    ("SuccRate", "success_rate", ".3f", 7),
    ("RTC", "resource_time_cost", ".1f", 10),
    ("PullCost", "image_pull_cost", ".1f", 10),
    ("Inst", "num_instances", ".0f", 5),
    ("Up", "scale_up_count", ".0f", 4),
    ("Dn", "scale_down_count", ".0f", 4),
    ("Mig", "migration_count", ".0f", 4),
]


def _fmt(value, fmt_spec: str) -> str:
    if fmt_spec == ".1%":
        return f"{float(value) * 100:.1f}%"
    return f"{float(value):{fmt_spec}}"


def _print_group(title: str, algo_order: tuple[str, ...], by_algo: dict[str, dict]):
    rows = [(a, by_algo[a]) for a in algo_order if a in by_algo]
    if not rows:
        return
    print(f"\n{'=' * 120}")
    print(f"  {title}")
    print(f"{'=' * 120}")
    header_parts = [f"{'Algorithm':<30}"]
    for label, _, _, width in METRIC_COLS:
        header_parts.append(f"{label:>{width}}")
    header = "  ".join(header_parts)
    print(header)
    print("-" * len(header))
    for algo_key, r in rows:
        name = DISPLAY_NAMES.get(algo_key, algo_key)
        parts = [f"{name:<30}"]
        for _, key, fmt, width in METRIC_COLS:
            val = r.get(key, 0.0)
            parts.append(f"{_fmt(val, fmt):>{width}}")
        print("  ".join(parts))


def _print_scenario_results(scenario_key: str, by_algo: dict[str, dict]):
    label = SCENARIOS[scenario_key]["label"]
    marl_ckpt = _get_marl_ckpt(scenario_key)
    gma_ckpt = _get_gma_ckpt(scenario_key)
    print(f"\n{'#' * 120}")
    print(f"  SCENARIO: {label}")
    print(f"  TIMEOUT_PENALTY_WEIGHT = {TIMEOUT_PENALTY_WEIGHT}")
    print(f"  GMA ckpt: {gma_ckpt}")
    print(f"  MARL ckpt: {marl_ckpt}")
    print(f"{'#' * 120}")

    _print_group("Layer 1: Ablation (JCESM framework, toggle scaling/migration)", ABLATION_ALGOS, by_algo)
    _print_group("Layer 2: Cross-paradigm (GMA scaling vs HGS migration vs JCESM joint)", CROSS_PARADIGM_ALGOS, by_algo)
    _print_group("Layer 3: Heuristic baselines", HEURISTIC_ALGOS, by_algo)

    print(f"\n{'─' * 80}")
    print("  Full ranking by RuntimeObjective:")
    sorted_rows = sorted(by_algo.values(), key=lambda r: float(r.get("runtime_objective", 1e9)))
    for rank, r in enumerate(sorted_rows, 1):
        name = DISPLAY_NAMES.get(r["algorithm"], r["algorithm"])
        obj = float(r["runtime_objective"])
        print(f"    #{rank}  {name:<35}  RuntimeObj={obj:.1f}")


def _collect_runtime_obj_table(all_results: dict[str, dict[str, dict]]) -> None:
    """Print cross-scenario runtime_objective comparison table."""
    scenario_keys = list(all_results.keys())
    if len(scenario_keys) <= 1:
        return
    all_algos = set()
    for by_algo in all_results.values():
        all_algos.update(by_algo.keys())
    algo_order = [a for a in (*ABLATION_ALGOS, *CROSS_PARADIGM_ALGOS, *HEURISTIC_ALGOS) if a in all_algos]
    algo_order = list(dict.fromkeys(algo_order))

    print(f"\n{'#' * 120}")
    print("  Cross-scenario RuntimeObjective comparison")
    print(f"{'#' * 120}")

    header_parts = [f"{'Algorithm':<30}"]
    for sk in scenario_keys:
        label = SCENARIOS[sk]["label"][:20]
        header_parts.append(f"{label:>22}")
    header = "  ".join(header_parts)
    print(header)
    print("-" * len(header))
    for algo in algo_order:
        name = DISPLAY_NAMES.get(algo, algo)
        parts = [f"{name:<30}"]
        for sk in scenario_keys:
            by_algo = all_results[sk]
            if algo in by_algo:
                obj = float(by_algo[algo]["runtime_objective"])
                parts.append(f"{obj:>22.1f}")
            else:
                parts.append(f"{'—':>22}")
        print("  ".join(parts))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Chapter 4 structured comparison")
    parser.add_argument("--scenarios", nargs="*", default=["standard"],
                        choices=list(SCENARIOS.keys()) + ["all", "scale", "load"],
                        help="Which scenarios to run")
    parser.add_argument("--json", type=str, default=None, help="Save results to JSON file")
    args = parser.parse_args()

    scenario_keys: list[str] = []
    for s in args.scenarios:
        if s == "all":
            scenario_keys = list(SCENARIOS.keys())
            break
        elif s == "scale":
            scenario_keys.extend(["small", "standard", "large"])
        elif s == "load":
            scenario_keys.extend(["light", "medium", "heavy"])
        else:
            scenario_keys.append(s)
    scenario_keys = list(dict.fromkeys(scenario_keys))

    all_results: dict[str, dict[str, dict]] = {}
    for sk in scenario_keys:
        print(f"\n>>> Running scenario: {SCENARIOS[sk]['label']} ...")
        by_algo = _run_all_algos(sk)
        all_results[sk] = by_algo
        _print_scenario_results(sk, by_algo)

    if len(all_results) > 1:
        _collect_runtime_obj_table(all_results)

    if args.json:
        out_path = Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        serializable = {}
        for sk, by_algo in all_results.items():
            serializable[sk] = {k: {mk: float(v) if isinstance(v, (int, float)) else str(v) for mk, v in row.items()} for k, row in by_algo.items()}
        out_path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
