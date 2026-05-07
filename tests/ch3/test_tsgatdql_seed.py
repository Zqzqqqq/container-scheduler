from pathlib import Path

from ch3.train.seeding import build_seed_usage_counts, resolve_episode_seed
from foundation.contracts.scenes import SceneSpec
from foundation.scenes import SceneBuilder


def test_resolve_episode_seed_cycles_through_fixed_seed_list():
    seeds = (42, 43, 44)

    assert resolve_episode_seed(seeds, 0) == 42
    assert resolve_episode_seed(seeds, 1) == 43
    assert resolve_episode_seed(seeds, 4) == 43


def test_scene_fingerprint_is_stable_for_same_seed_and_changes_for_different_seed():
    repo_root = Path(__file__).resolve().parents[2]
    builder = SceneBuilder(repo_root / "data")

    scene_a = builder.build(SceneSpec(dataset_root=repo_root / "data", num_edge_servers=10, num_users=20, num_services=4, seed=42))
    scene_b = builder.build(SceneSpec(dataset_root=repo_root / "data", num_edge_servers=10, num_users=20, num_services=4, seed=42))
    scene_c = builder.build(SceneSpec(dataset_root=repo_root / "data", num_edge_servers=10, num_users=20, num_services=4, seed=43))

    assert scene_a.fingerprint() == scene_b.fingerprint()
    assert scene_a.fingerprint() != scene_c.fingerprint()


def test_build_seed_usage_counts_reflects_round_robin_training_schedule():
    counts = build_seed_usage_counts((42, 43, 44), 8)

    assert counts == {42: 3, 43: 3, 44: 2}
