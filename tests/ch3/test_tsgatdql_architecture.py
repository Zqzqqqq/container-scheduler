from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import pytest
torch = pytest.importorskip("torch")

from ch3.configs.tsgatdql import Chapter3TSGATDQLConfig
from foundation.contracts.scenes import SceneSpec
from foundation.entities import (
    CloudNodeDefinition,
    Coordinate,
    EdgeNodeDefinition,
    ImageLayer,
    JobTaskDefinition,
    JobTypeDefinition,
    ServiceDefinition,
    UserDefinition,
)
from foundation.network import NetworkTopology
from foundation.scenes import BuiltScene


class _FakeGATConv(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, heads: int = 1, concat: bool = True, dropout: float = 0.0):
        super().__init__()
        output_dim = hidden_dim * heads if concat else hidden_dim
        self.proj = torch.nn.Linear(input_dim, output_dim)

    def forward(self, x, edge_index):
        return self.proj(x)


class _FakeGCNConv(torch.nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.proj = torch.nn.Linear(input_dim, hidden_dim)

    def forward(self, x, edge_index, edge_weight=None):
        return self.proj(x)


def _load_algorithm_module(monkeypatch):
    fake_tg = types.ModuleType("torch_geometric")
    fake_tg_nn = types.ModuleType("torch_geometric.nn")
    fake_tg_nn.GATConv = _FakeGATConv
    fake_tg_nn.GCNConv = _FakeGCNConv
    fake_tg.nn = fake_tg_nn
    monkeypatch.setitem(sys.modules, "torch_geometric", fake_tg)
    monkeypatch.setitem(sys.modules, "torch_geometric.nn", fake_tg_nn)
    monkeypatch.setenv("KMP_DUPLICATE_LIB_OK", "TRUE")

    import ch3.algorithms.ts_gat_dql as module

    return importlib.reload(module)


def _build_manual_scene() -> BuiltScene:
    return BuiltScene(
        spec=SceneSpec(dataset_root=Path("."), num_edge_servers=2, num_users=1, num_services=1, seed=1),
        edge_nodes=(
            EdgeNodeDefinition(
                node_id=0,
                coordinate=Coordinate(x=0, y=0),
                coverage=100,
                max_containers=4,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=1,
                memory_capacity_mb=1000,
                storage_capacity_mb=1000,
            ),
            EdgeNodeDefinition(
                node_id=1,
                coordinate=Coordinate(x=10, y=0),
                coverage=100,
                max_containers=4,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=8,
                memory_capacity_mb=8000,
                storage_capacity_mb=8000,
            ),
        ),
        users=(
            UserDefinition(
                user_id=0,
                coordinate=Coordinate(x=0, y=0),
                start_ms=0,
                interval_ms=10_000,
                closest_node_id=0,
                job_type_id="job-1",
            ),
        ),
        services=(
            ServiceDefinition(
                service_id="svc-a",
                original_id="svc-a",
                total_calls=1,
                image_layers=tuple(),
                cpu_units=2,
                memory_mb=2000,
                storage_mb=2000,
            ),
        ),
        job_types=(
            JobTypeDefinition(
                job_type_id="job-1",
                tasks=(JobTaskDefinition(task_id="task_0", service_id="svc-a"),),
                stage_task_ids=(("task_0",),),
                timeout_ms=500.0,
                frequency=1,
                avg_response_time_ms=0.0,
            ),
        ),
        topology=NetworkTopology(
            adjacency={0: (1,), 1: (0,)},
            edge_metrics={(0, 1): {"wired_delay_ms": 4.0, "bandwidth_mbps": 100.0}},
        ),
        cloud=CloudNodeDefinition(),
    )


def _build_ablation_scene() -> BuiltScene:
    return BuiltScene(
        spec=SceneSpec(dataset_root=Path("."), num_edge_servers=2, num_users=10, num_services=1, seed=1),
        edge_nodes=(
            EdgeNodeDefinition(
                node_id=0,
                coordinate=Coordinate(x=0, y=0),
                coverage=100,
                max_containers=4,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=8,
                memory_capacity_mb=8000,
                storage_capacity_mb=8000,
            ),
            EdgeNodeDefinition(
                node_id=1,
                coordinate=Coordinate(x=10, y=0),
                coverage=100,
                max_containers=4,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=8,
                memory_capacity_mb=8000,
                storage_capacity_mb=8000,
            ),
        ),
        users=tuple(
            UserDefinition(
                user_id=index,
                coordinate=Coordinate(x=0, y=0),
                start_ms=0,
                interval_ms=100,
                closest_node_id=0,
                job_type_id="job-1",
            )
            for index in range(10)
        ),
        services=(
            ServiceDefinition(
                service_id="svc-a",
                original_id="svc-a",
                total_calls=1,
                image_layers=tuple(),
                cpu_units=2,
                memory_mb=2000,
                storage_mb=2000,
            ),
        ),
        job_types=(
            JobTypeDefinition(
                job_type_id="job-1",
                tasks=(JobTaskDefinition(task_id="task_0", service_id="svc-a"),),
                stage_task_ids=(("task_0",),),
                timeout_ms=500.0,
                frequency=1,
                avg_response_time_ms=0.0,
            ),
        ),
        topology=NetworkTopology(
            adjacency={0: (1,), 1: (0,)},
            edge_metrics={(0, 1): {"wired_delay_ms": 4.0, "bandwidth_mbps": 100.0}},
        ),
        cloud=CloudNodeDefinition(),
    )


def test_tsgatdql_builds_dueling_heads_cross_graph_attention_and_targets(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."), gamma=0.5, target_update_interval=2)
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)

    algorithm._ensure_networks()

    assert hasattr(algorithm.instance_network, "cross_attention")
    assert hasattr(algorithm.instance_network, "value_head")
    assert hasattr(algorithm.instance_network, "advantage_head")
    assert hasattr(algorithm.node_network, "cross_attention")
    assert hasattr(algorithm.node_network, "value_head")
    assert hasattr(algorithm.node_network, "advantage_head")
    assert algorithm.instance_target_network is not None
    assert algorithm.node_target_network is not None


def test_tsgatdql_service_instance_bounds_respect_explicit_capacity(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."))
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)
    scene = _build_manual_scene()

    lower, upper = algorithm._service_instance_bounds(scene, scene.services[0])

    assert lower == 1
    assert upper == 1


def test_tsgatdql_td_target_uses_gamma_next_state_and_terminal_flag(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."), gamma=0.5)
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)

    continuing = algorithm._compute_td_target(reward=1.0, next_q_values_target=torch.tensor([2.0, 3.0]), done=False)
    terminal = algorithm._compute_td_target(reward=1.0, next_q_values_target=torch.tensor([2.0, 3.0]), done=True)

    assert continuing == pytest.approx(2.5)
    assert terminal == pytest.approx(1.0)

    double_dqn = algorithm._compute_td_target(
        reward=1.0,
        next_q_values_target=torch.tensor([5.0, 2.0]),
        next_q_values_online=torch.tensor([1.0, 4.0]),
        done=False,
    )
    assert double_dqn == pytest.approx(1.0 + 0.5 * 2.0)


def test_tsgatdql_fixed_instance_count_ablation_uses_heuristic_count(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."), fixed_instance_count_ablation=True, max_instances=5)
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)
    scene = _build_ablation_scene()
    users_by_service = algorithm._users_by_service(scene)
    heuristic = algorithm._heuristic_demand(scene, scene.services[0], users_by_service.get(scene.services[0].service_id, []))

    resolved = algorithm._resolve_instance_count(
        scene,
        scene.services[0],
        service_graph=(torch.zeros((1, 13)), torch.zeros((2, 1), dtype=torch.long)),
        node_graph=(torch.zeros((2, 18)), torch.zeros((2, 2), dtype=torch.long), torch.ones(2)),
        service_idx=0,
        heuristic_demand=heuristic,
        action_mask=algorithm._instance_action_mask(1, 2),
    )

    assert heuristic == 2
    assert resolved == heuristic


def test_tsgatdql_prepare_episode_uses_episode_index_in_policy_rng(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."))
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)

    algorithm.prepare_episode(scene_seed=42, training=True, episode_index=0)
    first = algorithm._exploration_rng.random()
    algorithm.prepare_episode(scene_seed=42, training=True, episode_index=1)
    second = algorithm._exploration_rng.random()

    assert first != second


def test_tsgatdql_latency_reference_is_cached_by_scene_fingerprint(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."))
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)
    scene = _build_manual_scene()
    calls = {"count": 0}

    def _fake_compute(target_scene):
        _ = target_scene
        calls["count"] += 1
        return 123.0

    monkeypatch.setattr(algorithm, "_compute_latency_reference_ms", _fake_compute)

    first = algorithm._resolve_latency_reference_ms(scene)
    second = algorithm._resolve_latency_reference_ms(scene)

    assert first == pytest.approx(123.0)
    assert second == pytest.approx(123.0)
    assert calls["count"] == 1


def test_tsgatdql_reward_terms_use_scene_adaptive_latency_reference(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."), success_threshold=0.98)
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)
    scene = _build_manual_scene()

    monkeypatch.setattr(algorithm, "_resolve_latency_reference_ms", lambda target_scene: 200.0)

    reward_terms = algorithm._resolve_reward_terms(
        scene=scene,
        avg_response_time_ms=240.0,
        success_rate=0.99,
        image_pull_cost=200.0,
        resource_cost=80.0,
        load_std=0.4,
    )

    assert reward_terms["latency_reference_ms"] == pytest.approx(200.0)
    assert reward_terms["latency_ratio"] == pytest.approx(1.2)
    assert reward_terms["success_sla_feasible"] == 0.0


def test_tsgatdql_incremental_phase1_reduces_from_heuristic_when_policy_reduces(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."), max_instances=5)
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)
    scene = _build_ablation_scene()
    users_by_service = algorithm._users_by_service(scene)
    interaction_matrix = torch.zeros((1, 1), dtype=torch.float32).numpy()
    service_ids = ("svc-a",)
    service_index = {"svc-a": 0}
    service_graph = algorithm._build_service_graph(
        scene,
        {},
        interaction_matrix,
        service_ids,
        service_index,
        users_by_service,
        algorithm._service_depth_ratios(scene),
        algorithm._service_job_type_coverage(scene),
    )
    node_graph = algorithm._build_node_graph(
        scene,
        {node.node_id: 0 for node in scene.edge_nodes},
        algorithm._empty_resource_loads(scene),
        {node.node_id: set() for node in scene.edge_nodes},
        {node.node_id: 0 for node in scene.edge_nodes},
        {0: len(scene.users)},
    )
    monkeypatch.setattr(algorithm, "_select_phase1_action", lambda *args, **kwargs: 0)

    resolved, transitions, diagnostics = algorithm._resolve_incremental_instance_count(
        scene,
        scene.services[0],
        service_graph=service_graph,
        node_graph=node_graph,
        users=users_by_service["svc-a"],
        node_loads={node.node_id: 0 for node in scene.edge_nodes},
        resource_loads=algorithm._empty_resource_loads(scene),
        planned_cache_layers={node.node_id: set() for node in scene.edge_nodes},
        planned_cache_bytes={node.node_id: 0 for node in scene.edge_nodes},
        max_path_delay=4.0,
        upper_bound=5,
    )

    heuristic = diagnostics["heuristic_demand"]
    assert resolved == max(1, heuristic - 1)
    assert len(transitions) == 1
    assert diagnostics["action"] == 0


def test_tsgatdql_incremental_phase1_adds_from_heuristic_when_policy_adds(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."), max_instances=5)
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)
    scene = _build_ablation_scene()
    users_by_service = algorithm._users_by_service(scene)
    interaction_matrix = torch.zeros((1, 1), dtype=torch.float32).numpy()
    service_ids = ("svc-a",)
    service_index = {"svc-a": 0}
    service_graph = algorithm._build_service_graph(
        scene,
        {},
        interaction_matrix,
        service_ids,
        service_index,
        users_by_service,
        algorithm._service_depth_ratios(scene),
        algorithm._service_job_type_coverage(scene),
    )
    node_graph = algorithm._build_node_graph(
        scene,
        {node.node_id: 0 for node in scene.edge_nodes},
        algorithm._empty_resource_loads(scene),
        {node.node_id: set() for node in scene.edge_nodes},
        {node.node_id: 0 for node in scene.edge_nodes},
        {0: len(scene.users)},
    )
    monkeypatch.setattr(algorithm, "_select_phase1_action", lambda *args, **kwargs: 2)

    resolved, transitions, diagnostics = algorithm._resolve_incremental_instance_count(
        scene,
        scene.services[0],
        service_graph=service_graph,
        node_graph=node_graph,
        users=users_by_service["svc-a"],
        node_loads={node.node_id: 0 for node in scene.edge_nodes},
        resource_loads=algorithm._empty_resource_loads(scene),
        planned_cache_layers={node.node_id: set() for node in scene.edge_nodes},
        planned_cache_bytes={node.node_id: 0 for node in scene.edge_nodes},
        max_path_delay=4.0,
        upper_bound=5,
    )

    heuristic = diagnostics["heuristic_demand"]
    assert resolved == min(5, heuristic + 1)
    assert len(transitions) == 1
    assert diagnostics["action"] == 2
    assert diagnostics["queue_pressure_mean"] > 0.0


def test_tsgatdql_collaborative_prewarm_prefers_high_reuse_layers_and_records_plan(monkeypatch):
    module = _load_algorithm_module(monkeypatch)
    config = Chapter3TSGATDQLConfig(dataset_root=Path("."), max_instances=4)
    algorithm = module.Chapter3TSGATDQLPlacementAlgorithm(config=config)
    scene = BuiltScene(
        spec=SceneSpec(dataset_root=Path("."), num_edge_servers=2, num_users=6, num_services=2, seed=1),
        edge_nodes=(
            EdgeNodeDefinition(
                node_id=0,
                coordinate=Coordinate(x=0, y=0),
                coverage=100,
                max_containers=4,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=8,
                memory_capacity_mb=8000,
                storage_capacity_mb=4000,
                cache_capacity_bytes=200_000_000,
            ),
            EdgeNodeDefinition(
                node_id=1,
                coordinate=Coordinate(x=10, y=0),
                coverage=100,
                max_containers=4,
                frequency_hz=1_000_000_000,
                cpu_capacity_units=8,
                memory_capacity_mb=8000,
                storage_capacity_mb=4000,
                cache_capacity_bytes=200_000_000,
            ),
        ),
        users=tuple(
            UserDefinition(
                user_id=index,
                coordinate=Coordinate(x=10, y=0),
                start_ms=0,
                interval_ms=300,
                closest_node_id=1,
                job_type_id="job-1",
            )
            for index in range(6)
        ),
        services=(
            ServiceDefinition(
                service_id="svc-a",
                original_id="svc-a",
                total_calls=20,
                image_layers=(
                    ImageLayer(layer_id="L_BASE_OS", size_bytes=80_000_000),
                    ImageLayer(layer_id="L_RT_PYTHON", size_bytes=55_000_000),
                    ImageLayer(layer_id="L_APP_svc-a", size_bytes=12_000_000),
                ),
                cpu_units=2,
                memory_mb=2000,
                storage_mb=2000,
            ),
            ServiceDefinition(
                service_id="svc-b",
                original_id="svc-b",
                total_calls=20,
                image_layers=(
                    ImageLayer(layer_id="L_BASE_OS", size_bytes=80_000_000),
                    ImageLayer(layer_id="L_RT_PYTHON", size_bytes=55_000_000),
                    ImageLayer(layer_id="L_APP_svc-b", size_bytes=12_000_000),
                ),
                cpu_units=2,
                memory_mb=2000,
                storage_mb=2000,
            ),
        ),
        job_types=(
            JobTypeDefinition(
                job_type_id="job-1",
                tasks=(
                    JobTaskDefinition(task_id="task_0", service_id="svc-a"),
                    JobTaskDefinition(task_id="task_1", service_id="svc-b"),
                ),
                stage_task_ids=(("task_0",), ("task_1",)),
                timeout_ms=500.0,
                frequency=1,
                avg_response_time_ms=0.0,
            ),
        ),
        topology=NetworkTopology(
            adjacency={0: (1,), 1: (0,)},
            edge_metrics={(0, 1): {"wired_delay_ms": 12.0, "bandwidth_mbps": 80.0}},
        ),
        cloud=CloudNodeDefinition(),
    )
    placements = {"svc-a": (0,), "svc-b": (1,)}
    users_by_service = algorithm._users_by_service(scene)
    planned_cache_layers = {0: {"L_BASE_OS"}, 1: set()}
    planned_cache_bytes = {0: 80_000_000, 1: 0}

    prewarm_plan = algorithm._build_collaborative_prewarm_plan(
        scene,
        placements=placements,
        users_by_service=users_by_service,
        planned_cache_layers=planned_cache_layers,
        planned_cache_bytes=planned_cache_bytes,
    )

    assert 1 in prewarm_plan
    assert "L_BASE_OS" in prewarm_plan[1]
    assert "L_RT_PYTHON" in prewarm_plan[1]
    total_bytes = 80_000_000 + 55_000_000
    assert total_bytes <= next(node.cache_capacity_bytes for node in scene.edge_nodes if node.node_id == 1)
