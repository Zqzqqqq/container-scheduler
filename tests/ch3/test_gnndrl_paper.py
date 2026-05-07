from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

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


def test_paper_adapter_is_deterministic_and_respects_paper_ranges():
    from ch3.configs.gnndrl_paper import Chapter3GNNDRLPaperConfig
    from ch3.gnndrl_paper.adapter import Chapter3GNNDRLPaperAdapter

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3GNNDRLPaperConfig(dataset_root=repo_root / "data")
    scene = build_scene(seed=42)
    adapter = Chapter3GNNDRLPaperAdapter(config=config)

    left = adapter.build_training_benchmark(scene=scene, benchmark_seed=42)
    right = adapter.build_training_benchmark(scene=scene, benchmark_seed=42)
    other = adapter.build_training_benchmark(scene=scene, benchmark_seed=43)

    assert left.fingerprint == right.fingerprint
    assert left.fingerprint != other.fingerprint
    assert all(500 <= node.cpu_capacity <= 1500 for node in left.edge_nodes)
    assert all(500 <= node.storage_capacity <= 1500 for node in left.edge_nodes)
    assert all(400 <= link.bandwidth_capacity <= 600 for link in left.directed_links)
    assert all(2 <= len(arrival.microservices) <= 6 for arrival in left.arrivals)
    assert all(80 <= ms.cpu_demand <= 120 for arrival in left.arrivals for ms in arrival.microservices)
    assert all(80 <= ms.storage_demand <= 120 for arrival in left.arrivals for ms in arrival.microservices)
    assert all(10 <= edge.bandwidth_demand <= 50 for arrival in left.arrivals for edge in arrival.invocations)


def test_eval_problem_expands_instances_using_heuristic_counts():
    from ch3.configs.gnndrl_paper import Chapter3GNNDRLPaperConfig
    from ch3.gnndrl_paper.adapter import Chapter3GNNDRLPaperAdapter

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3GNNDRLPaperConfig(dataset_root=repo_root / "data")
    scene = build_scene(seed=42)
    adapter = Chapter3GNNDRLPaperAdapter(config=config)

    problem = adapter.build_eval_problem(scene)

    assert problem.total_instances == sum(problem.fixed_instance_counts.values())
    assert len(problem.instance_microservices) == problem.total_instances
    assert len(problem.decoder_order) == problem.total_instances


def test_gnndrl_plan_returns_valid_deployment_plan():
    from ch3.algorithms.gnndrl_paper import Chapter3GNNDRLPaperPlacementAlgorithm
    from ch3.configs.gnndrl_paper import Chapter3GNNDRLPaperConfig

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3GNNDRLPaperConfig(dataset_root=repo_root / "data", num_workers=1, episode_horizon=5.0)
    algorithm = Chapter3GNNDRLPaperPlacementAlgorithm(config=config)
    scene = build_scene(seed=42)

    algorithm.prepare_episode(scene_seed=42, training=False, episode_index=0)
    plan = algorithm.plan(scene)

    assert plan.instance_count() > 0
    assert all(0 <= node_id < len(scene.edge_nodes) for node_ids in plan.placements.values() for node_id in node_ids)


def test_gnndrl_model_shapes_are_consistent():
    from ch3.algorithms.gnndrl_paper import GraphAttentionServiceEncoder, MultiChannelDGCNEncoder, Seq2SeqActor, ValueCritic

    torch = __import__("torch")

    system_encoder = MultiChannelDGCNEncoder(node_feature_dim=2, hidden_dim=8, output_dim=6, num_channels=1)
    service_encoder = GraphAttentionServiceEncoder(node_feature_dim=3, edge_feature_dim=1, hidden_dim=8, output_dim=6)
    actor = Seq2SeqActor(system_feature_dim=6, service_feature_dim=6, hidden_dim=8, num_nodes=4)
    critic = ValueCritic(input_dim=13, hidden_dim=8)

    node_features = torch.rand(4, 2)
    forward_bandwidth = torch.rand(4, 4)
    backward_bandwidth = torch.rand(4, 4)
    service_features = torch.rand(3, 3)
    service_edges = torch.tensor([[0, 1], [1, 2]], dtype=torch.long)
    edge_features = torch.rand(2, 1)

    system_seq = system_encoder(node_features, forward_bandwidth, backward_bandwidth)
    service_seq = service_encoder(service_features, service_edges, edge_features)
    logits = actor(system_seq, service_seq, lifetime=torch.tensor([0.5]))
    value = critic(torch.rand(13))

    assert system_seq.shape[0] == 4
    assert service_seq.shape[0] == 3
    assert logits.shape == (3, 4)
    assert value.shape == (1,)


def test_valid_node_mask_blocks_overfull_nodes():
    from ch3.algorithms.gnndrl_paper import build_valid_node_mask

    mask = build_valid_node_mask(
        remaining_cpu=[100.0, 20.0, 80.0],
        remaining_storage=[100.0, 10.0, 90.0],
        required_cpu=30.0,
        required_storage=30.0,
        max_containers=[3, 1, 2],
        placed_counts=[0, 1, 2],
    )

    assert mask == [1, 0, 0]


def test_gnndrl_training_parser_defaults_to_single_worker():
    from ch3.train.gnndrl_paper import build_parser

    args = build_parser().parse_args([])

    assert args.num_workers == 1
    assert args.max_training_arrivals == 64


def test_gnndrl_system_reward_is_log_scaled_and_clipped_for_stability():
    from ch3.train.gnndrl_paper import _compute_system_reward

    edge_nodes = (
        SimpleNamespace(node_id=0, cpu_capacity=1000.0, storage_capacity=1000.0),
        SimpleNamespace(node_id=1, cpu_capacity=1000.0, storage_capacity=1000.0),
    )
    directed_links = (
        SimpleNamespace(src_node_id=0, dst_node_id=1, bandwidth_capacity=500.0),
        SimpleNamespace(src_node_id=1, dst_node_id=0, bandwidth_capacity=500.0),
    )
    problem = SimpleNamespace(
        instance_microservices=(
            SimpleNamespace(cpu_demand=120.0, storage_demand=120.0),
            SimpleNamespace(cpu_demand=120.0, storage_demand=120.0),
            SimpleNamespace(cpu_demand=120.0, storage_demand=120.0),
        ),
        invocations=(
            SimpleNamespace(bandwidth_demand=50.0),
            SimpleNamespace(bandwidth_demand=50.0),
        ),
    )
    config = SimpleNamespace(
        node_resource_coefficients=(1.0, 1.0),
        link_resource_coefficients=(1.0,),
        load_balance_coefficients=(0.5, 0.5),
    )

    reward = _compute_system_reward(
        benchmark_edge_nodes=edge_nodes,
        directed_links=directed_links,
        remaining_cpu={0: 999.0, 1: 999.0},
        remaining_storage={0: 999.0, 1: 999.0},
        remaining_bandwidth={(0, 1): 500.0, (1, 0): 500.0},
        problem=problem,
        lifetime=300.0,
        config=config,
        success=True,
    )

    assert reward["success"] is True
    assert abs(reward["reward"]) <= 10.0


def test_gnndrl_system_reward_prefers_higher_utilization_with_lower_imbalance():
    from ch3.train.gnndrl_paper import _compute_system_reward

    edge_nodes = (
        SimpleNamespace(node_id=0, cpu_capacity=1000.0, storage_capacity=1000.0),
        SimpleNamespace(node_id=1, cpu_capacity=1000.0, storage_capacity=1000.0),
    )
    directed_links = (
        SimpleNamespace(src_node_id=0, dst_node_id=1, bandwidth_capacity=500.0),
        SimpleNamespace(src_node_id=1, dst_node_id=0, bandwidth_capacity=500.0),
    )
    problem = SimpleNamespace(
        instance_microservices=(SimpleNamespace(cpu_demand=120.0, storage_demand=120.0),),
        invocations=tuple(),
    )
    config = SimpleNamespace(
        node_resource_coefficients=(1.0, 1.0),
        link_resource_coefficients=(1.0,),
        load_balance_coefficients=(0.5, 0.5),
    )

    better = _compute_system_reward(
        benchmark_edge_nodes=edge_nodes,
        directed_links=directed_links,
        remaining_cpu={0: 820.0, 1: 820.0},
        remaining_storage={0: 820.0, 1: 820.0},
        remaining_bandwidth={(0, 1): 480.0, (1, 0): 480.0},
        problem=problem,
        lifetime=10.0,
        config=config,
        success=True,
    )
    worse = _compute_system_reward(
        benchmark_edge_nodes=edge_nodes,
        directed_links=directed_links,
        remaining_cpu={0: 950.0, 1: 700.0},
        remaining_storage={0: 950.0, 1: 700.0},
        remaining_bandwidth={(0, 1): 400.0, (1, 0): 400.0},
        problem=problem,
        lifetime=10.0,
        config=config,
        success=True,
    )

    assert better["reward"] > worse["reward"]


def test_gnndrl_training_benchmark_caps_arrival_count():
    from ch3.configs.gnndrl_paper import Chapter3GNNDRLPaperConfig
    from ch3.gnndrl_paper.adapter import Chapter3GNNDRLPaperAdapter

    repo_root = Path(__file__).resolve().parents[2]
    config = Chapter3GNNDRLPaperConfig(
        dataset_root=repo_root / "data",
        episode_horizon=300.0,
        arrival_rate_lambda=10.0,
        max_training_arrivals=32,
    )
    scene = build_scene(seed=42, num_edge_servers=50, num_users=300, num_services=12)
    adapter = Chapter3GNNDRLPaperAdapter(config=config)

    benchmark = adapter.build_training_benchmark(scene=scene, benchmark_seed=42)

    assert len(benchmark.arrivals) <= 32
