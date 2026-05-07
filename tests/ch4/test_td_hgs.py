"""Tests for TD-HGS migration algorithm."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from ch4.algorithms.td_hgs.candidates import get_migration_candidates
from ch4.algorithms.td_hgs.fitness import compute_fitness
from ch4.algorithms.td_hgs.hgs import solve_migration_plan
from ch4.algorithms.td_hgs.policy import TrajectoryDependencyHGSPolicy


def test_get_migration_candidates_empty():
    """Test candidates extraction with empty state."""
    state = MagicMock()
    state.migration_actor_obs_batch = {}
    state.migration_candidate_map = {}
    state.snapshot = None

    context = MagicMock()
    candidates = get_migration_candidates(state, context)
    assert candidates == []


def test_get_migration_candidates_basic():
    """Test candidates extraction with mock data."""
    state = MagicMock()
    state.migration_actor_obs_batch = {1: (0.1, 0.2, 0.3), 2: (0.4, 0.5, 0.6)}
    state.migration_candidate_map = {1: (10, 11, 12), 2: (20, 21)}
    state.snapshot = MagicMock()
    state.snapshot.instances = {
        1: MagicMock(node_id=5, queue_length=10),
        2: MagicMock(node_id=6, queue_length=5),
    }

    context = MagicMock()
    candidates = get_migration_candidates(state, context, max_candidates=10)
    assert len(candidates) == 2
    assert candidates[0][0] in (1, 2)  # instance_id
    assert candidates[0][1] in (5, 6)  # source_node_id
    assert len(candidates[0][2]) > 0  # target_node_ids


def test_compute_fitness_empty_plan():
    """Test fitness computation with no migrations."""
    state = MagicMock()
    state.snapshot = MagicMock()
    state.snapshot.recent_avg_response_time_ms = 100.0
    state.snapshot.backlog_pressure = 0.1
    state.snapshot.instances = {}
    state.node_resources = {}
    state.node_container_counts = {}

    context = MagicMock()
    context.runtime = MagicMock()
    context.runtime.scene = MagicMock()
    context.runtime.scene.services = []
    context.runtime.edge_nodes = []

    plan = {}
    fitness = compute_fitness(state, context, plan)
    assert isinstance(fitness, float)
    assert fitness >= 0.0


def test_compute_fitness_with_migration():
    """Test fitness computation with a migration plan."""
    state = MagicMock()
    state.snapshot = MagicMock()
    state.snapshot.recent_avg_response_time_ms = 100.0
    state.snapshot.backlog_pressure = 0.1
    state.snapshot.instances = {
        1: MagicMock(service_id="svc1", node_id=5),
    }
    state.node_resources = {
        5: {"cpu_util": 0.5, "mem_util": 0.6, "max_containers": 10},
        10: {"cpu_util": 0.3, "mem_util": 0.4, "max_containers": 10},
    }
    state.node_container_counts = {5: 5, 10: 3}

    service = MagicMock()
    service.service_id = "svc1"
    service.image_layers = []

    context = MagicMock()
    context.runtime = MagicMock()
    context.runtime.scene = MagicMock()
    context.runtime.scene.services = [service]
    context.runtime.edge_nodes = [
        MagicMock(node_id=5, has_cached_layer=lambda _: True),
        MagicMock(node_id=10, has_cached_layer=lambda _: False),
    ]
    context.runtime.shortest_path_delay_ms = lambda a, b: 10.0

    plan = {1: 10}  # Migrate instance 1 to node 10
    fitness = compute_fitness(state, context, plan)
    assert isinstance(fitness, float)
    assert fitness >= 0.0


def test_hgs_solve_empty_candidates():
    """Test HGS with empty candidates."""
    state = MagicMock()
    context = MagicMock()
    candidates = []
    plan = solve_migration_plan(candidates, state, context)
    assert plan == {}


def test_hgs_solve_basic():
    """Test HGS with basic candidates."""
    state = MagicMock()
    state.snapshot = MagicMock()
    state.snapshot.recent_avg_response_time_ms = 100.0
    state.snapshot.backlog_pressure = 0.1
    state.snapshot.instances = {
        1: MagicMock(service_id="svc1", node_id=5),
    }
    state.node_resources = {
        5: {"cpu_util": 0.5, "mem_util": 0.6, "max_containers": 10},
        10: {"cpu_util": 0.3, "mem_util": 0.4, "max_containers": 10},
    }
    state.node_container_counts = {5: 5, 10: 3}

    service = MagicMock()
    service.service_id = "svc1"
    service.image_layers = []

    context = MagicMock()
    context.runtime = MagicMock()
    context.runtime.scene = MagicMock()
    context.runtime.scene.services = [service]
    context.runtime.edge_nodes = [
        MagicMock(node_id=5, has_cached_layer=lambda _: True),
        MagicMock(node_id=10, has_cached_layer=lambda _: False),
    ]
    context.runtime.shortest_path_delay_ms = lambda a, b: 10.0

    candidates = [(1, 5, (10,))]  # instance 1 from node 5 to node 10
    plan = solve_migration_plan(candidates, state, context, population_size=5, max_iterations=5, seed=42)
    assert isinstance(plan, dict)
    assert 1 in plan  # Instance 1 should be in plan


def test_policy_decide_empty():
    """Test policy decide with no candidates."""
    policy = TrajectoryDependencyHGSPolicy()
    state = MagicMock()
    state.migration_actor_obs_batch = {}
    state.migration_candidate_map = {}
    state.snapshot = None

    context = MagicMock()
    actions = policy.decide(state, context)
    assert actions == ()


def test_policy_interface():
    """Test policy interface methods."""
    policy = TrajectoryDependencyHGSPolicy()
    assert policy.name == "trajectory_dependency_hgs"

    policy.reset()
    policy.set_eval_mode(True)
    assert policy.evaluation_mode is True

    policy.load_model(None)
    policy.save_model(None)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
