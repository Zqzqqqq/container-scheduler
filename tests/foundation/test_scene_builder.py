from pathlib import Path

from foundation.config import DEFAULT_IMAGE_CACHE_CAPACITY_RATIO
from foundation.contracts.scenes import SceneSpec
from foundation.scenes import SceneBuilder
from foundation.workload import build_arrival_generator


def test_scene_builder_is_deterministic_for_same_seed():
    repo_root = Path(__file__).resolve().parents[2]
    builder = SceneBuilder(repo_root / "data")
    spec = SceneSpec(dataset_root=repo_root / "data", num_edge_servers=10, num_users=20, num_services=4, seed=42)
    scene_a = builder.build(spec)
    scene_b = builder.build(spec)
    assert scene_a.fingerprint() == scene_b.fingerprint()


def test_scene_builder_changes_when_seed_changes():
    repo_root = Path(__file__).resolve().parents[2]
    builder = SceneBuilder(repo_root / "data")
    scene_a = builder.build(SceneSpec(dataset_root=repo_root / "data", num_edge_servers=10, num_users=20, num_services=4, seed=42))
    scene_b = builder.build(SceneSpec(dataset_root=repo_root / "data", num_edge_servers=10, num_users=20, num_services=4, seed=43))
    assert scene_a.fingerprint() != scene_b.fingerprint()


def test_scene_builder_assigns_reproducible_mixed_workloads():
    repo_root = Path(__file__).resolve().parents[2]
    builder = SceneBuilder(repo_root / "data")
    spec = SceneSpec(
        dataset_root=repo_root / "data",
        num_edge_servers=10,
        num_users=8,
        num_services=4,
        seed=42,
        arrival_pattern="mixed",
        mobility_enabled=True,
        dynamic_user_activity_enabled=True,
    )

    scene_a = builder.build(spec)
    scene_b = builder.build(spec)

    summary_a = [
        (user.arrival_pattern, user.activity_threshold, user.speed_mps, user.direction_rad, user.runtime_seed)
        for user in scene_a.users
    ]
    summary_b = [
        (user.arrival_pattern, user.activity_threshold, user.speed_mps, user.direction_rad, user.runtime_seed)
        for user in scene_b.users
    ]
    assert summary_a == summary_b


def test_mixed_arrival_generator_is_reproducible_for_same_seed():
    generator_a = build_arrival_generator(pattern="mixed", start_ms=10, base_interval_ms=100, seed=9)
    generator_b = build_arrival_generator(pattern="mixed", start_ms=10, base_interval_ms=100, seed=9)

    samples_a = [generator_a.next_interval_ms() for _ in range(6)]
    samples_b = [generator_b.next_interval_ms() for _ in range(6)]

    assert samples_a == samples_b


def test_scene_builder_synthesizes_explicit_node_capacities_and_cache():
    repo_root = Path(__file__).resolve().parents[2]
    builder = SceneBuilder(repo_root / "data")
    scene = builder.build(
        SceneSpec(dataset_root=repo_root / "data", num_edge_servers=6, num_users=12, num_services=4, seed=42)
    )

    max_cpu = max(service.cpu_units for service in scene.services)
    max_memory = max(service.memory_mb for service in scene.services)
    max_storage = max(service.storage_mb for service in scene.services)

    for node in scene.edge_nodes:
        assert node.cpu_capacity_units == node.max_containers * max_cpu
        assert node.memory_capacity_mb == node.max_containers * max_memory
        assert node.storage_capacity_mb == node.max_containers * max_storage
        assert node.cache_capacity_bytes == round(
            node.storage_capacity_mb * 1024 * 1024 * DEFAULT_IMAGE_CACHE_CAPACITY_RATIO
        )
