from __future__ import annotations

from pathlib import Path

from foundation.scenes import SceneBuilder


def build_scene(*, seed: int = 42, num_edge_servers: int = 8, num_users: int = 16, num_services: int = 4):
    from ch3.configs.eval import Chapter3EvaluationConfig

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3EvaluationConfig(
        dataset_root=repo_root / "data",
        seed=seed,
        num_edge_servers=num_edge_servers,
        num_users=num_users,
        num_services=num_services,
        episodes=1,
        algorithms=("random",),
    )
    return SceneBuilder(config.dataset_root).build(config.to_scene_spec(seed=seed))


def test_fixed_container_counts_are_deterministic_for_same_scene_seed():
    from ch3.algorithms.rsdql_paper import Chapter3RSDQLPaperPlacementAlgorithm
    from ch3.configs.rsdql_paper import Chapter3RSDQLPaperConfig

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3RSDQLPaperConfig(dataset_root=repo_root / "data")
    algorithm = Chapter3RSDQLPaperPlacementAlgorithm(config=config)
    scene = build_scene(seed=42)

    left = algorithm._fixed_container_counts(scene)
    right = algorithm._fixed_container_counts(scene)

    assert left == right
    assert sum(left.values()) > 0


def test_scene_seed_changes_scene_fingerprint_and_counts_remain_valid():
    from ch3.algorithms.rsdql_paper import Chapter3RSDQLPaperPlacementAlgorithm
    from ch3.configs.rsdql_paper import Chapter3RSDQLPaperConfig

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3RSDQLPaperConfig(dataset_root=repo_root / "data")
    algorithm = Chapter3RSDQLPaperPlacementAlgorithm(config=config)

    first_scene = build_scene(seed=42)
    second_scene = build_scene(seed=43)
    first = algorithm._fixed_container_counts(first_scene)
    second = algorithm._fixed_container_counts(second_scene)

    assert first_scene.fingerprint() != second_scene.fingerprint()
    assert set(first) == set(second)
    assert all(count >= 1 for count in first.values())
    assert all(count >= 1 for count in second.values())


def test_plan_uses_only_node_actions_and_matches_fixed_container_total():
    from ch3.algorithms.rsdql_paper import Chapter3RSDQLPaperPlacementAlgorithm
    from ch3.configs.rsdql_paper import Chapter3RSDQLPaperConfig

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3RSDQLPaperConfig(dataset_root=repo_root / "data")
    algorithm = Chapter3RSDQLPaperPlacementAlgorithm(config=config)
    scene = build_scene(seed=42)

    algorithm.prepare_episode(scene_seed=42, training=False, episode_index=0)
    plan = algorithm.plan(scene)
    fixed_counts = algorithm._fixed_container_counts(scene)

    assert plan.instance_count() == sum(fixed_counts.values())
    assert all(0 <= node_id < len(scene.edge_nodes) for node_ids in plan.placements.values() for node_id in node_ids)
    assert getattr(algorithm, "instance_network", None) is None


def test_paper_reward_returns_zero_for_first_episode():
    from ch3.algorithms.rsdql_paper import compute_paper_reward

    reward = compute_paper_reward(
        episode_index=0,
        cost=0.4,
        min_cost=float("inf"),
        reward_anchor=0.0,
        is_valid=True,
    )

    assert reward["reward"] == 0.0


def test_paper_reward_returns_negative_hundred_for_invalid_placement():
    from ch3.algorithms.rsdql_paper import compute_paper_reward

    reward = compute_paper_reward(
        episode_index=3,
        cost=0.9,
        min_cost=0.7,
        reward_anchor=5.0,
        is_valid=False,
    )

    assert reward["reward"] == -100.0


def test_paper_reward_improves_when_cost_beats_min_cost():
    from ch3.algorithms.rsdql_paper import compute_paper_reward

    improved = compute_paper_reward(
        episode_index=2,
        cost=0.45,
        min_cost=0.60,
        reward_anchor=3.0,
        is_valid=True,
    )
    worse = compute_paper_reward(
        episode_index=2,
        cost=0.85,
        min_cost=0.60,
        reward_anchor=3.0,
        is_valid=True,
    )

    assert improved["reward"] > worse["reward"]
    assert improved["next_min_cost"] == 0.45


def test_joint_cost_prefers_colocation_and_balanced_load():
    from ch3.algorithms.rsdql_paper import calculate_joint_cost
    from foundation.contracts.algorithm import DeploymentPlan

    scene = build_scene(seed=42)
    service_a = scene.services[0].service_id
    service_b = scene.services[1].service_id

    colocated = DeploymentPlan(
        placements={
            service_a: (0,),
            service_b: (0,),
        }
    )
    separated = DeploymentPlan(
        placements={
            service_a: (0,),
            service_b: (max(node.node_id for node in scene.edge_nodes),),
        }
    )

    colocated_cost = calculate_joint_cost(scene=scene, deployment_plan=colocated, beta=0.5, resource_weights=(0.5, 0.5))
    separated_cost = calculate_joint_cost(scene=scene, deployment_plan=separated, beta=0.5, resource_weights=(0.5, 0.5))

    assert colocated_cost["communication_cost"] <= separated_cost["communication_cost"]
    assert colocated_cost["usage_variance"] >= separated_cost["usage_variance"]
    assert colocated_cost["joint_cost"] >= 0.0
    assert separated_cost["joint_cost"] >= 0.0


def test_shared_episode_reward_assigns_identical_reward_to_all_transitions():
    from ch3.algorithms.rsdql_paper import Chapter3RSDQLPaperPlacementAlgorithm
    from ch3.configs.rsdql_paper import Chapter3RSDQLPaperConfig

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3RSDQLPaperConfig(dataset_root=repo_root / "data")
    algorithm = Chapter3RSDQLPaperPlacementAlgorithm(config=config)
    algorithm._pending_transitions = [
        {"action": 0},
        {"action": 1},
        {"action": 2},
    ]

    algorithm._apply_shared_reward(7.5)

    rewards = {transition["reward"] for transition in algorithm._pending_transitions}
    assert rewards == {7.5}
