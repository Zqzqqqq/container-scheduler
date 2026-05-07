"""Run full baseline comparison with the best MARL checkpoint."""
from pathlib import Path

from ch4.eval.evaluator import Chapter4Evaluator, TIMEOUT_PENALTY_WEIGHT
from ch4.configs.default import Chapter4EvaluationConfig

CHECKPOINT = Path(__file__).resolve().parents[2] / (
    "models/ch4/cloud_container_marl_scaling/"
    "2026-03-19-23-51-04_coupled/eval_snapshots/"
    "episode_0300/strategy/checkpoints/cloud_container_marl_latest.pt"
)

cfg = Chapter4EvaluationConfig(
    dataset_root=Path(__file__).resolve().parents[2] / "data",
    num_edge_servers=6,
    num_users=200,
    num_services=6,
    workload_profile="standard",
    episode_time_ms=60_000,
    episodes=1,
    scene_seeds=(42,),
    scenario_profile="coupled",
    algorithms=(
        "no_scaling",
        "threshold_scaling",
        "threshold_scaling_with_migration",
        "greedy_cost",
        "cloud_container_marl_scaling",
    ),
    checkpoint_path=CHECKPOINT,
)

rows, _ = Chapter4Evaluator(config=cfg).evaluate()

header = (
    f"{'Rank':>4}  {'Algorithm':<40}  {'RuntimeObj':>10}  {'AvgRT':>8}"
    f"  {'TO%':>6}  {'PullCost':>10}  {'RTC':>10}  {'Inst':>5}"
    f"  {'Up':>3}  {'Dn':>3}  {'Mig':>3}"
)
print(f"\nTIMEOUT_PENALTY_WEIGHT = {TIMEOUT_PENALTY_WEIGHT}\n")
print(header)
print("-" * len(header))
sorted_rows = sorted(rows, key=lambda r: float(r.get("runtime_objective", 1e9)))
for rank, r in enumerate(sorted_rows, 1):
    algo = r["algorithm"]
    obj = float(r["runtime_objective"])
    rt = float(r["avg_response_time_ms"])
    to = float(r["timeout_rate"]) * 100
    pull = float(r["image_pull_cost"])
    rtc = float(r["resource_time_cost"])
    inst = float(r["num_instances"])
    up = float(r.get("scale_up_count", 0))
    dn = float(r.get("scale_down_count", 0))
    mig = float(r.get("migration_count", 0))
    print(
        f"{rank:>4}  {algo:<40}  {obj:>10.1f}  {rt:>8.1f}"
        f"  {to:>5.1f}%  {pull:>10.1f}  {rtc:>10.1f}  {inst:>5.0f}"
        f"  {up:>3.0f}  {dn:>3.0f}  {mig:>3.0f}"
    )
