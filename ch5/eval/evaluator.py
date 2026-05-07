"""Chapter 5 analytic fault-tolerance evaluator.

Builds a ``RobustLayerProblem`` from a ``BuiltScene`` (foundation layer)
and runs DR-SLG, RDMO-Cache, and baseline methods.
"""

from __future__ import annotations

import csv
import logging
import random
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from ch5.algorithms.rdmo_cache import RDMOCacheOptimizer
from ch5.algorithms.robust_layer_game import (
    AnalyticNode,
    AnalyticRobustnessEvaluator,
    AnalyticService,
    RobustLayerProblem,
    build_baseline_plan,
)
from ch5.algorithms.stackelberg_cache import StackelbergCacheSolver

if TYPE_CHECKING:
    from foundation.scenes.builder import BuiltScene

LOGGER = logging.getLogger("ch5_analytic")


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ScenarioSpec:
    name: str
    risk_scale: float
    push_budget_ratio: float
    recovery_budget_ratio: float
    cache_capacity_scale: float = 1.0
    initial_cache_fill_ratio: float = 0.45
    stale_layer_ratio: float = 0.35


def build_scenarios(kind: str) -> list[ScenarioSpec]:
    if kind == "smoke":
        return [
            ScenarioSpec(
                name="balanced",
                risk_scale=1.0,
                push_budget_ratio=0.22,
                recovery_budget_ratio=0.30,
                cache_capacity_scale=0.85,
                initial_cache_fill_ratio=0.50,
                stale_layer_ratio=0.25,
            )
        ]
    return [
        ScenarioSpec(
            name="budget_tight",
            risk_scale=1.0,
            push_budget_ratio=0.10,
            recovery_budget_ratio=0.18,
            cache_capacity_scale=0.75,
            initial_cache_fill_ratio=0.50,
            stale_layer_ratio=0.40,
        ),
        ScenarioSpec(
            name="balanced",
            risk_scale=1.0,
            push_budget_ratio=0.22,
            recovery_budget_ratio=0.30,
            cache_capacity_scale=0.85,
            initial_cache_fill_ratio=0.50,
            stale_layer_ratio=0.25,
        ),
        ScenarioSpec(
            name="high_risk",
            risk_scale=2.0,
            push_budget_ratio=0.25,
            recovery_budget_ratio=0.35,
            cache_capacity_scale=0.80,
            initial_cache_fill_ratio=0.55,
            stale_layer_ratio=0.25,
        ),
        ScenarioSpec(
            name="cache_stress",
            risk_scale=1.3,
            push_budget_ratio=0.14,
            recovery_budget_ratio=0.22,
            cache_capacity_scale=0.55,
            initial_cache_fill_ratio=0.70,
            stale_layer_ratio=0.50,
        ),
        ScenarioSpec(
            name="contentious",
            risk_scale=1.8,
            push_budget_ratio=0.18,
            recovery_budget_ratio=0.25,
            cache_capacity_scale=0.60,
            initial_cache_fill_ratio=0.65,
            stale_layer_ratio=0.45,
        ),
    ]


# ---------------------------------------------------------------------------
# Entity mapping helpers (BuiltScene -> analytic models)
# ---------------------------------------------------------------------------


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _normalize_mapping(values: Mapping[str, float]) -> Dict[str, float]:
    if not values:
        return {}
    max_v = max(values.values())
    min_v = min(values.values())
    if max_v <= min_v:
        return {k: 1.0 for k in values}
    scale = max_v - min_v
    return {k: (v - min_v) / scale for k, v in values.items()}


def _estimate_service_popularity(scene: BuiltScene) -> Dict[str, float]:
    popularity: Dict[str, float] = {svc.service_id: 0.0 for svc in scene.services}
    for user in scene.users:
        for jt in scene.job_types:
            if jt.job_type_id != user.job_type_id:
                continue
            visited: Set[str] = set()
            for task in jt.tasks:
                if task.service_id not in visited:
                    popularity[task.service_id] = popularity.get(task.service_id, 0.0) + 1.0
                    visited.add(task.service_id)
    return popularity


def _estimate_dependency_centrality(scene: BuiltScene) -> Dict[str, float]:
    centrality: Dict[str, float] = {svc.service_id: 0.0 for svc in scene.services}
    for jt in scene.job_types:
        for task in jt.tasks:
            in_degree = len(task.predecessors)
            out_degree = sum(1 for t in jt.tasks if task.task_id in t.predecessors)
            centrality[task.service_id] = centrality.get(task.service_id, 0.0) + in_degree + out_degree
    return centrality


def _estimate_layer_reuse(scene: BuiltScene) -> Dict[str, float]:
    layer_to_services: Dict[str, Set[str]] = {}
    for svc in scene.services:
        for layer in svc.image_layers:
            layer_to_services.setdefault(layer.layer_id, set()).add(svc.service_id)
    reuse: Dict[str, float] = {svc.service_id: 0.0 for svc in scene.services}
    for svc in scene.services:
        score = 0.0
        for layer in svc.image_layers:
            score += max(0, len(layer_to_services.get(layer.layer_id, set())) - 1)
        reuse[svc.service_id] = score
    return reuse


def estimate_service_weights(scene: BuiltScene) -> Dict[str, Dict[str, float]]:
    popularity = _estimate_service_popularity(scene)
    dependency = _estimate_dependency_centrality(scene)
    reuse = _estimate_layer_reuse(scene)
    pop_norm = _normalize_mapping(popularity)
    dep_norm = _normalize_mapping(dependency)
    reuse_norm = _normalize_mapping(reuse)
    weights: Dict[str, Dict[str, float]] = {}
    for svc in scene.services:
        sid = svc.service_id
        criticality = (
            0.45 * pop_norm.get(sid, 0.0)
            + 0.35 * dep_norm.get(sid, 0.0)
            + 0.20 * reuse_norm.get(sid, 0.0)
        )
        weights[sid] = {
            "weight": 0.2 + 0.8 * criticality,
            "popularity": popularity.get(sid, 0.0),
            "dependency": dependency.get(sid, 0.0),
            "reuse": reuse.get(sid, 0.0),
            "criticality": criticality,
        }
    return weights


# ---------------------------------------------------------------------------
# Primary snapshot construction
# ---------------------------------------------------------------------------


def build_primary_snapshot(
    scene: BuiltScene,
    service_stats: Mapping[str, Mapping[str, float]],
    seed: int = 42,
) -> Tuple[Dict[str, int], Dict[int, Set[str]], Dict[int, Dict[str, float]]]:
    rng = random.Random(seed + 11)
    node_users: Dict[int, float] = {node.node_id: 0.0 for node in scene.edge_nodes}
    for user in scene.users:
        node_users[user.closest_node_id] = node_users.get(user.closest_node_id, 0.0) + 1.0
    max_users = max(node_users.values()) if node_users else 1.0

    layer_sizes: Dict[str, int] = {}
    for svc in scene.services:
        for layer in svc.image_layers:
            layer_sizes[layer.layer_id] = layer.size_bytes

    usage: Dict[int, Dict[str, object]] = {
        node.node_id: {"cpu": 0.0, "memory": 0.0, "storage": 0.0, "layers": set()}
        for node in scene.edge_nodes
    }
    primary_nodes: Dict[str, int] = {}
    base_layers: Dict[int, Set[str]] = {node.node_id: set() for node in scene.edge_nodes}
    critical_node_counts: Dict[int, int] = {node.node_id: 0 for node in scene.edge_nodes}

    ranked_sids = sorted(
        [svc.service_id for svc in scene.services],
        key=lambda sid: (
            service_stats.get(sid, {}).get("criticality", 0.0),
            service_stats.get(sid, {}).get("weight", 0.0),
            sid,
        ),
        reverse=True,
    )
    critical_count = max(1, int(len(ranked_sids) * 0.30 + 0.9999)) if ranked_sids else 0
    critical_sids = set(ranked_sids[:critical_count])

    svc_by_id = {svc.service_id: svc for svc in scene.services}
    sorted_services = sorted(
        scene.services,
        key=lambda svc: (
            service_stats.get(svc.service_id, {}).get("weight", 0.0),
            len(svc.image_layers),
        ),
        reverse=True,
    )
    neighbors = scene.topology.adjacency

    for svc in sorted_services:
        best_node_id = None
        best_score = float("-inf")
        svc_layers = {layer.layer_id for layer in svc.image_layers}
        svc_image_bytes = sum(layer_sizes.get(lid, 0) for lid in svc_layers)
        candidate_scores: list[tuple[int, float]] = []

        for node in scene.edge_nodes:
            nid = node.node_id
            state = usage[nid]
            free_cpu = node.cpu_capacity_units - state["cpu"]
            free_mem = node.memory_capacity_mb - state["memory"]
            free_sto = node.storage_capacity_mb - state["storage"]
            if free_cpu < svc.cpu_units or free_mem < svc.memory_mb or free_sto < svc.storage_mb:
                continue

            layer_reuse_bytes = sum(
                layer_sizes.get(lid, 0) for lid in svc_layers.intersection(state["layers"])
            )
            layer_reuse_ratio = layer_reuse_bytes / max(svc_image_bytes, 1)
            user_affinity = node_users.get(nid, 0.0) / max(max_users, 1.0)
            cpu_headroom = free_cpu / max(svc.cpu_units, 1)
            mem_headroom = free_mem / max(svc.memory_mb, 1)
            sto_headroom = free_sto / max(svc.storage_mb, 1)
            headroom = min(cpu_headroom, mem_headroom, sto_headroom)
            connectivity = len(neighbors.get(nid, ()))

            score = (
                0.45 * user_affinity
                + 0.30 * layer_reuse_ratio
                + 0.15 * min(headroom / 4.0, 1.0)
                + 0.10 * min(connectivity / 6.0, 1.0)
            )
            candidate_scores.append((nid, score))
            if score > best_score:
                best_score = score
                best_node_id = nid

        if svc.service_id in critical_sids and candidate_scores:
            candidate_scores.sort(key=lambda item: (item[1], item[0]), reverse=True)
            top = candidate_scores[: min(4, len(candidate_scores))]
            adjusted = []
            for nid, sc in top:
                penalty = 0.22 * critical_node_counts[nid]
                adjusted.append((nid, sc - penalty))
            min_adj = min(s for _, s in adjusted)
            weights = [max(0.0, s - min_adj) + 0.05 for _, s in adjusted]
            best_node_id = rng.choices([n for n, _ in adjusted], weights=weights, k=1)[0]

        if best_node_id is None:
            best_node_id = max(
                scene.edge_nodes,
                key=lambda n: (
                    n.cpu_capacity_units - usage[n.node_id]["cpu"],
                    n.memory_capacity_mb - usage[n.node_id]["memory"],
                    n.storage_capacity_mb - usage[n.node_id]["storage"],
                ),
            ).node_id

        primary_nodes[svc.service_id] = best_node_id
        usage[best_node_id]["cpu"] += svc.cpu_units
        usage[best_node_id]["memory"] += svc.memory_mb
        usage[best_node_id]["storage"] += svc.storage_mb
        usage[best_node_id]["layers"].update(svc_layers)
        base_layers[best_node_id].update(svc_layers)
        if svc.service_id in critical_sids:
            critical_node_counts[best_node_id] += 1

    return primary_nodes, base_layers, usage


# ---------------------------------------------------------------------------
# Edge transfer costs
# ---------------------------------------------------------------------------


def build_edge_transfer_costs(scene: BuiltScene) -> Dict[Tuple[int, int], float]:
    costs: Dict[Tuple[int, int], float] = {}
    for src in scene.edge_nodes:
        for tgt in scene.edge_nodes:
            if src.node_id == tgt.node_id:
                continue
            delay = scene.topology.shortest_path_delay_ms(src.node_id, tgt.node_id)
            if delay == float("inf"):
                continue
            costs[(src.node_id, tgt.node_id)] = 1.0 + delay
    return costs


# ---------------------------------------------------------------------------
# Enriched 6-type layer synthesis with version constraints
#
# Layer sizes are calibrated from Docker Hub manifest data and academic
# studies: "Large-Scale Analysis of Docker Images" (IEEE TSE 2021),
# "An Empirical Study of Docker Image Ecosystem" (MSR 2017), and
# "Understanding Container Image Bloat" (ESEC/FSE 2019).
#
# Each "OS base layer" represents the distribution base image plus core
# system libraries (not the bare kernel): e.g. alpine + musl-libc + busybox
# ≈ 45-50 MB, ubuntu:24.04 + apt essentials ≈ 120-160 MB.
# ---------------------------------------------------------------------------

_MB = 1024 * 1024

_OS_BASE_LAYERS = {
    "os-alpine-3.18": 45 * _MB,
    "os-alpine-3.19": 50 * _MB,
    "os-ubuntu-22.04": 125 * _MB,
    "os-ubuntu-24.04": 135 * _MB,
    "os-debian-12": 115 * _MB,
}

_RUNTIME_LAYERS = {
    "rt-python-3.10": 65 * _MB,
    "rt-python-3.12": 70 * _MB,
    "rt-node-18": 55 * _MB,
    "rt-node-20": 58 * _MB,
    "rt-jdk-17": 80 * _MB,
    "rt-jdk-21": 85 * _MB,
    "rt-golang-1.21": 50 * _MB,
    "rt-golang-1.22": 52 * _MB,
}

_FRAMEWORK_LAYERS = {
    "fw-flask-2.x": 32 * _MB,
    "fw-flask-3.x": 34 * _MB,
    "fw-django-4.x": 48 * _MB,
    "fw-django-5.x": 50 * _MB,
    "fw-fastapi-0.10": 28 * _MB,
    "fw-spring-3.x": 65 * _MB,
    "fw-spring-4.x": 68 * _MB,
    "fw-express-4.x": 22 * _MB,
    "fw-gin-1.x": 18 * _MB,
    "fw-netty-4.x": 45 * _MB,
}

_MIDDLEWARE_LAYERS = {
    "mw-grpc-1.50": 35 * _MB,
    "mw-grpc-1.60": 37 * _MB,
    "mw-redis-cli-7": 12 * _MB,
    "mw-kafka-cli-3": 25 * _MB,
    "mw-rabbitmq-cli": 20 * _MB,
    "mw-mongodb-drv": 18 * _MB,
    "mw-postgres-drv": 15 * _MB,
    "mw-mysql-drv": 14 * _MB,
    "mw-prometheus-cli": 10 * _MB,
    "mw-opentelemetry": 16 * _MB,
}

_APPLIB_LAYERS = {
    "lib-ml-inference-v1": 40 * _MB,
    "lib-ml-inference-v2": 45 * _MB,
    "lib-auth-sdk-v1": 15 * _MB,
    "lib-auth-sdk-v2": 18 * _MB,
    "lib-payment-sdk": 22 * _MB,
    "lib-geo-utils": 12 * _MB,
    "lib-media-proc": 35 * _MB,
    "lib-nlp-tokenizer": 30 * _MB,
}

_VERSION_CONFLICTS: Dict[str, Set[str]] = {
    "rt-python-3.10": {"rt-python-3.12"},
    "rt-python-3.12": {"rt-python-3.10"},
    "rt-node-18": {"rt-node-20"},
    "rt-node-20": {"rt-node-18"},
    "rt-jdk-17": {"rt-jdk-21"},
    "rt-jdk-21": {"rt-jdk-17"},
    "rt-golang-1.21": {"rt-golang-1.22"},
    "rt-golang-1.22": {"rt-golang-1.21"},
    "fw-flask-2.x": {"fw-flask-3.x"},
    "fw-flask-3.x": {"fw-flask-2.x"},
    "fw-django-4.x": {"fw-django-5.x"},
    "fw-django-5.x": {"fw-django-4.x"},
    "fw-spring-3.x": {"fw-spring-4.x"},
    "fw-spring-4.x": {"fw-spring-3.x"},
    "mw-grpc-1.50": {"mw-grpc-1.60"},
    "mw-grpc-1.60": {"mw-grpc-1.50"},
    "lib-ml-inference-v1": {"lib-ml-inference-v2"},
    "lib-ml-inference-v2": {"lib-ml-inference-v1"},
    "lib-auth-sdk-v1": {"lib-auth-sdk-v2"},
    "lib-auth-sdk-v2": {"lib-auth-sdk-v1"},
}

_NUM_GROUPS = 10

_GROUP_STACK: List[Dict[str, object]] = [
    {"os": "os-alpine-3.18", "rt": "rt-python-3.10", "fw": ["fw-flask-2.x"],
     "mw": ["mw-grpc-1.50", "mw-redis-cli-7"], "lib": ["lib-auth-sdk-v1"]},
    {"os": "os-alpine-3.19", "rt": "rt-python-3.12", "fw": ["fw-flask-3.x"],
     "mw": ["mw-grpc-1.60", "mw-postgres-drv"], "lib": ["lib-ml-inference-v2"]},
    {"os": "os-ubuntu-22.04", "rt": "rt-python-3.10", "fw": ["fw-django-4.x"],
     "mw": ["mw-kafka-cli-3", "mw-redis-cli-7", "mw-prometheus-cli"], "lib": ["lib-auth-sdk-v2"]},
    {"os": "os-ubuntu-24.04", "rt": "rt-python-3.12", "fw": ["fw-fastapi-0.10"],
     "mw": ["mw-mongodb-drv", "mw-opentelemetry"], "lib": ["lib-ml-inference-v1", "lib-geo-utils"]},
    {"os": "os-ubuntu-22.04", "rt": "rt-node-18", "fw": ["fw-express-4.x"],
     "mw": ["mw-redis-cli-7", "mw-rabbitmq-cli"], "lib": ["lib-payment-sdk"]},
    {"os": "os-debian-12", "rt": "rt-node-20", "fw": ["fw-express-4.x"],
     "mw": ["mw-grpc-1.60", "mw-kafka-cli-3"], "lib": ["lib-media-proc"]},
    {"os": "os-ubuntu-22.04", "rt": "rt-jdk-17", "fw": ["fw-spring-3.x", "fw-netty-4.x"],
     "mw": ["mw-kafka-cli-3", "mw-mysql-drv", "mw-prometheus-cli"], "lib": ["lib-auth-sdk-v1"]},
    {"os": "os-ubuntu-24.04", "rt": "rt-jdk-21", "fw": ["fw-spring-4.x"],
     "mw": ["mw-grpc-1.60", "mw-postgres-drv", "mw-opentelemetry"], "lib": ["lib-payment-sdk"]},
    {"os": "os-alpine-3.18", "rt": "rt-golang-1.21", "fw": ["fw-gin-1.x"],
     "mw": ["mw-grpc-1.50", "mw-redis-cli-7", "mw-prometheus-cli"], "lib": ["lib-geo-utils"]},
    {"os": "os-debian-12", "rt": "rt-golang-1.22", "fw": ["fw-gin-1.x"],
     "mw": ["mw-kafka-cli-3", "mw-mongodb-drv"], "lib": ["lib-nlp-tokenizer"]},
]


def synthesize_enriched_layers(
    scene: BuiltScene, seed: int = 42, target_services: int = 20,
) -> Tuple[Dict[str, List[Dict[str, object]]], Dict[str, int]]:
    """Create enriched 6-type layer structure with version constraints.

    Layer hierarchy (each service uses 5-7 layers):
      OS-base -> Runtime -> Framework -> Middleware -> App-lib -> App

    Version conflicts: e.g. rt-python-3.10 conflicts with rt-python-3.12.
    Services in different groups may share OS and middleware but differ in
    runtime/framework versions, creating rich sharing topology and conflict
    constraints that require layer-aware reasoning.

    Returns:
    - service_layers: dict mapping service_id -> list of layer descriptors
    - all_layer_sizes: dict mapping layer_id -> size_bytes
    """
    rng = random.Random(seed)
    all_layer_sizes: Dict[str, int] = {}
    all_layer_sizes.update(_OS_BASE_LAYERS)
    all_layer_sizes.update(_RUNTIME_LAYERS)
    all_layer_sizes.update(_FRAMEWORK_LAYERS)
    all_layer_sizes.update(_MIDDLEWARE_LAYERS)
    all_layer_sizes.update(_APPLIB_LAYERS)

    svc_ids = [svc.service_id for svc in scene.services]
    while len(svc_ids) < target_services:
        svc_ids.append(f"S{len(svc_ids):02d}")

    service_layers: Dict[str, List[Dict[str, object]]] = {}

    for idx, sid in enumerate(svc_ids):
        group = idx % _NUM_GROUPS
        stack = _GROUP_STACK[group]
        layers: List[Dict[str, object]] = []

        os_id = stack["os"]
        layers.append({"layer_id": os_id, "size_bytes": _OS_BASE_LAYERS[os_id], "layer_type": "os_base"})

        rt_id = stack["rt"]
        layers.append({"layer_id": rt_id, "size_bytes": _RUNTIME_LAYERS[rt_id], "layer_type": "runtime"})

        for fw_id in stack["fw"]:
            layers.append({"layer_id": fw_id, "size_bytes": _FRAMEWORK_LAYERS[fw_id], "layer_type": "framework"})

        for mw_id in stack["mw"]:
            layers.append({"layer_id": mw_id, "size_bytes": _MIDDLEWARE_LAYERS[mw_id], "layer_type": "middleware"})

        for lib_id in stack["lib"]:
            layers.append({"layer_id": lib_id, "size_bytes": _APPLIB_LAYERS[lib_id], "layer_type": "applib"})

        app_v1_id = f"app-{sid}-v1"
        app_v1_size = rng.randint(10 * _MB, 25 * _MB)
        layers.append({"layer_id": app_v1_id, "size_bytes": app_v1_size, "layer_type": "app"})
        all_layer_sizes[app_v1_id] = app_v1_size

        if rng.random() < 0.35:
            app_v2_id = f"app-{sid}-v2"
            app_v2_size = rng.randint(8 * _MB, 18 * _MB)
            layers.append({"layer_id": app_v2_id, "size_bytes": app_v2_size, "layer_type": "app"})
            all_layer_sizes[app_v2_id] = app_v2_size

        service_layers[sid] = layers

    return service_layers, all_layer_sizes


def get_version_conflicts() -> Dict[str, Set[str]]:
    """Return the global version conflict map for layer placement validation."""
    return {k: set(v) for k, v in _VERSION_CONFLICTS.items()}


# ---------------------------------------------------------------------------
# Layer priority and initial cache snapshot
# ---------------------------------------------------------------------------


def _estimate_layer_priority(
    scene: BuiltScene,
    service_stats: Mapping[str, Mapping[str, float]],
) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for svc in scene.services:
        w = service_stats.get(svc.service_id, {}).get("weight", 0.0)
        for layer in svc.image_layers:
            scores[layer.layer_id] = scores.get(layer.layer_id, 0.0) + w
    return scores


def build_initial_cache_snapshot(
    scene: BuiltScene,
    primary_nodes: Mapping[str, int],
    resident_layers: Mapping[int, Set[str]],
    service_stats: Mapping[str, Mapping[str, float]],
    cache_capacities: Mapping[int, int],
    scenario: ScenarioSpec,
    seed: int,
    layer_sizes: Mapping[str, int] | None = None,
    conflict_layers: Mapping[str, Set[str]] | None = None,
) -> Dict[int, Set[str]]:
    rng = random.Random(seed + 17)
    layer_priority = _estimate_layer_priority(scene, service_stats)
    _conflicts: Mapping[str, Set[str]] = conflict_layers or {}

    def _has_conflict(lid: str, existing: Set[str]) -> bool:
        return bool(_conflicts.get(lid, set()) & existing)

    if layer_sizes is None:
        layer_sizes_local: Dict[str, int] = {}
        for svc in scene.services:
            for layer in svc.image_layers:
                layer_sizes_local[layer.layer_id] = layer.size_bytes
    else:
        layer_sizes_local = dict(layer_sizes)

    all_layers = set(layer_sizes_local)

    neighbors = scene.topology.adjacency
    node_to_useful: Dict[int, Set[str]] = {node.node_id: set() for node in scene.edge_nodes}
    for svc in scene.services:
        pnid = primary_nodes.get(svc.service_id)
        if pnid is None:
            continue
        for neighbor_id in neighbors.get(pnid, ()):
            node_to_useful[neighbor_id].update(layer.layer_id for layer in svc.image_layers)

    for lid in layer_sizes_local:
        if lid not in all_layers:
            continue
        for nid in node_to_useful:
            if lid.startswith(("base-", "mw-")):
                node_to_useful[nid].add(lid)

    initial_cached: Dict[int, Set[str]] = {node.node_id: set() for node in scene.edge_nodes}
    for node in scene.edge_nodes:
        nid = node.node_id
        capacity = cache_capacities[nid]
        fill_target = int(capacity * scenario.initial_cache_fill_ratio)
        if fill_target <= 0:
            continue

        useful_budget = int(fill_target * (1.0 - scenario.stale_layer_ratio))
        chosen: Set[str] = set()
        chosen_bytes = 0

        useful_candidates = sorted(
            node_to_useful.get(nid, set()) - resident_layers.get(nid, set()),
            key=lambda lid: (
                layer_priority.get(lid, 0.0) / max(layer_sizes_local.get(lid, 1), 1),
                lid,
            ),
            reverse=True,
        )
        for lid in useful_candidates:
            sz = layer_sizes_local.get(lid, 0)
            if sz <= 0 or chosen_bytes + sz > useful_budget:
                continue
            if _has_conflict(lid, chosen | resident_layers.get(nid, set())):
                continue
            chosen.add(lid)
            chosen_bytes += sz

        stale_candidates = list(all_layers - chosen - resident_layers.get(nid, set()))
        stale_candidates.sort(key=lambda lid: (layer_priority.get(lid, 0.0), lid))
        rng.shuffle(stale_candidates)
        stale_candidates.sort(key=lambda lid: (layer_priority.get(lid, 0.0), rng.random()))
        for lid in stale_candidates:
            sz = layer_sizes_local.get(lid, 0)
            if sz <= 0 or chosen_bytes + sz > fill_target:
                continue
            if _has_conflict(lid, chosen | resident_layers.get(nid, set())):
                continue
            chosen.add(lid)
            chosen_bytes += sz

        initial_cached[nid] = chosen

    return initial_cached


# ---------------------------------------------------------------------------
# Risk-sensitive candidate structure injection
# ---------------------------------------------------------------------------


def _inject_risk_sensitive_candidate_structure(
    problem_nodes: Dict[int, AnalyticNode],
    problem_services: Dict[str, AnalyticService],
    layer_sizes: Mapping[str, int],
    scenario: ScenarioSpec,
) -> None:
    for service in problem_services.values():
        if not service.is_critical:
            continue
        primary = problem_nodes[service.primary_node_id]
        if len(primary.neighbors) < 2:
            continue

        candidate_ids = sorted(primary.neighbors, key=lambda nid: problem_nodes[nid].failure_prob)
        safe_id = candidate_ids[0]
        risky_id = candidate_ids[-1]
        safe_node = problem_nodes[safe_id]
        risky_node = problem_nodes[risky_id]

        safe_node.guard_slots = max(safe_node.guard_slots, 2)
        risky_node.guard_slots = max(risky_node.guard_slots, 2)

        safe_node.free_cpu = max(safe_node.free_cpu, service.cpu_required)
        safe_node.free_memory = max(safe_node.free_memory, service.memory_required)
        safe_node.free_storage = max(safe_node.free_storage, service.storage_required)
        risky_node.free_cpu = max(risky_node.free_cpu, service.cpu_required)
        risky_node.free_memory = max(risky_node.free_memory, service.memory_required)
        risky_node.free_storage = max(risky_node.free_storage, service.storage_required)

        sorted_layers = sorted(service.required_layers, key=lambda lid: (layer_sizes.get(lid, 0), lid))
        safe_layers = set(sorted_layers[:1])
        risky_support = max(1, len(sorted_layers) // 3)
        risky_layers = set(sorted_layers[:risky_support])

        safe_node.initial_cached_layers.update(safe_layers - safe_node.resident_layers)
        risky_node.initial_cached_layers.update(risky_layers - risky_node.resident_layers)

        svc_bytes = sum(layer_sizes.get(lid, 0) for lid in service.required_layers)
        safe_cached_bytes = sum(
            layer_sizes.get(lid, 0) for lid in (safe_node.initial_cached_layers | safe_node.resident_layers)
        )
        risky_cached_bytes = sum(
            layer_sizes.get(lid, 0) for lid in (risky_node.initial_cached_layers | risky_node.resident_layers)
        )
        safe_node.cache_capacity = max(safe_node.cache_capacity, safe_cached_bytes + svc_bytes)
        risky_node.cache_capacity = max(risky_node.cache_capacity, risky_cached_bytes + int(0.6 * svc_bytes))
        safe_node.recovery_budget = max(safe_node.recovery_budget, int(0.8 * svc_bytes))
        risky_node.recovery_budget = max(risky_node.recovery_budget, int(0.8 * svc_bytes))

        safe_node.failure_prob = _clip(min(safe_node.failure_prob, 0.05 + 0.03 * scenario.risk_scale), 0.02, 0.15)
        risky_node.failure_prob = _clip(
            max(risky_node.failure_prob, primary.failure_prob * 0.90 + 0.08 * scenario.risk_scale),
            0.18,
            0.65,
        )
        safe_node.risk_score = safe_node.failure_prob
        risky_node.risk_score = risky_node.failure_prob

        primary_group = f"corr-primary-{primary.node_id}"
        primary.correlated_risk_group = primary_group
        risky_node.correlated_risk_group = primary_group
        safe_node.correlated_risk_group = f"corr-safe-{safe_node.node_id}"


# ---------------------------------------------------------------------------
# Service dependency chain construction
# ---------------------------------------------------------------------------


def _build_service_dependency_chains(
    scene: BuiltScene,
    analytic_services: Dict[str, AnalyticService],
    seed: int,
) -> Dict[str, List[str]]:
    """Build microservice dependency chains from scene job types.

    Extracts predecessor relationships from task definitions, then generates
    synthetic chains for remaining services to ensure ~60% of services
    participate in at least one dependency chain (2-4 services per chain).
    """
    task_to_service: Dict[str, str] = {}
    svc_deps: Dict[str, Set[str]] = {sid: set() for sid in analytic_services}

    for jt in scene.job_types:
        for task in jt.tasks:
            task_to_service[task.task_id] = task.service_id

    for jt in scene.job_types:
        for task in jt.tasks:
            for pred_id in task.predecessors:
                pred_svc = task_to_service.get(pred_id)
                if pred_svc and pred_svc != task.service_id:
                    if pred_svc in analytic_services:
                        svc_deps.setdefault(task.service_id, set()).add(pred_svc)

    def _has_cycle(graph: Dict[str, Set[str]], start: str, target: str) -> bool:
        visited: Set[str] = set()
        stack = [start]
        while stack:
            node = stack.pop()
            if node == target:
                return True
            if node in visited:
                continue
            visited.add(node)
            stack.extend(graph.get(node, set()))
        return False

    cleaned: Dict[str, Set[str]] = {}
    for sid, deps in svc_deps.items():
        safe_deps: Set[str] = set()
        for dep in deps:
            if not _has_cycle({**cleaned, sid: safe_deps | {dep}}, dep, sid):
                safe_deps.add(dep)
        if safe_deps:
            cleaned[sid] = safe_deps
    svc_deps = {sid: cleaned.get(sid, set()) for sid in analytic_services}

    rng = random.Random(seed + 41)
    svc_ids = sorted(analytic_services.keys())
    has_dep = {sid for sid in svc_ids if svc_deps.get(sid)}
    has_dep |= {dep for deps in svc_deps.values() for dep in deps}
    no_dep = [sid for sid in svc_ids if sid not in has_dep]
    rng.shuffle(no_dep)

    target_chains = max(2, len(svc_ids) // 5)
    chain_idx = 0
    while no_dep and chain_idx < target_chains:
        chain_len = min(rng.randint(2, 4), len(no_dep))
        if chain_len < 2:
            break
        chain = no_dep[:chain_len]
        no_dep = no_dep[chain_len:]
        for i in range(1, len(chain)):
            svc_deps.setdefault(chain[i], set()).add(chain[i - 1])
        chain_idx += 1

    return {sid: sorted(deps) for sid, deps in svc_deps.items() if deps}


# ---------------------------------------------------------------------------
# Problem construction
# ---------------------------------------------------------------------------


def build_problem_from_scene(
    scene: BuiltScene,
    scenario: ScenarioSpec,
    seed: int = 42,
    guard_ratio: float = 0.20,
    node_type_ratios: Optional[Tuple[float, float, float]] = None,
) -> RobustLayerProblem:
    raw_layer_sizes: Dict[str, int] = {}
    for svc in scene.services:
        for layer in svc.image_layers:
            raw_layer_sizes[layer.layer_id] = layer.size_bytes

    service_stats = estimate_service_weights(scene)
    primary_nodes, resident_layers, usage = build_primary_snapshot(scene, service_stats, seed=seed)
    neighbors = scene.topology.adjacency

    target_svc_count = max(len(scene.services), 20)
    enriched_layers, enriched_sizes = synthesize_enriched_layers(
        scene, seed=seed, target_services=target_svc_count,
    )
    layer_sizes = enriched_sizes

    rng_synth = random.Random(seed + 7)
    edge_node_ids = [n.node_id for n in scene.edge_nodes]
    for sid in enriched_layers:
        if sid not in primary_nodes:
            primary_nodes[sid] = rng_synth.choice(edge_node_ids)

    enriched_resident: Dict[int, Set[str]] = {node.node_id: set() for node in scene.edge_nodes}
    for sid, pnid in primary_nodes.items():
        for item in enriched_layers.get(sid, []):
            enriched_resident.setdefault(pnid, set()).add(item["layer_id"])
    resident_layers = enriched_resident

    svc_image_sizes = [
        sum(item["size_bytes"] for item in items)
        for items in enriched_layers.values()
    ]
    median_bytes = statistics.median(svc_image_sizes) if svc_image_sizes else 64 * 1024 * 1024
    anchor_capacity = max(int(median_bytes * 2.0), 128 * 1024 * 1024)
    resident_bytes = {
        nid: sum(layer_sizes.get(lid, 0) for lid in resident_layers.get(nid, set()))
        for nid in resident_layers
    }
    cache_capacities = {
        node.node_id: max(1, int(anchor_capacity * scenario.cache_capacity_scale))
        for node in scene.edge_nodes
    }
    initial_cached = build_initial_cache_snapshot(
        scene=scene,
        primary_nodes=primary_nodes,
        resident_layers=resident_layers,
        service_stats=service_stats,
        cache_capacities=cache_capacities,
        scenario=scenario,
        seed=seed,
        layer_sizes=layer_sizes,
        conflict_layers=get_version_conflicts(),
    )
    edge_costs = build_edge_transfer_costs(scene)

    analytic_nodes: Dict[int, AnalyticNode] = {}
    total_extra_capacity = 0

    _NODE_TYPE_CONFIG = {
        "edge_compute": {"cache_scale": 0.7, "alpha": 1.2},
        "edge_storage": {"cache_scale": 1.5, "alpha": 0.25},
        "standard":     {"cache_scale": 1.0, "alpha": 0.6},
    }
    r_compute, r_storage, _ = node_type_ratios or (0.20, 0.25, 0.55)
    rng_ntype = random.Random(seed + 31)
    sorted_node_ids = sorted(n.node_id for n in scene.edge_nodes)
    node_type_map: Dict[int, str] = {}
    for nid in sorted_node_ids:
        r = rng_ntype.random()
        if r < r_compute:
            node_type_map[nid] = "edge_compute"
        elif r < r_compute + r_storage:
            node_type_map[nid] = "edge_storage"
        else:
            node_type_map[nid] = "standard"

    for node in scene.edge_nodes:
        nid = node.node_id
        u = usage[nid]
        cpu_util = u["cpu"] / max(node.cpu_capacity_units, 1)
        mem_util = u["memory"] / max(node.memory_capacity_mb, 1)
        sto_util = u["storage"] / max(node.storage_capacity_mb, 1)
        ntype = node_type_map[nid]
        ntype_cfg = _NODE_TYPE_CONFIG[ntype]
        cap = int(cache_capacities[nid] * ntype_cfg["cache_scale"])
        rec_budget = int(cap * scenario.recovery_budget_ratio)
        connectivity_penalty = 1.0 / max(len(neighbors.get(nid, ())) + 1, 1)
        fail_prob = _clip(
            0.04 * scenario.risk_scale
            + 0.22 * max(cpu_util, mem_util, sto_util)
            + 0.06 * connectivity_penalty,
            0.02,
            0.65,
        )

        analytic_nodes[nid] = AnalyticNode(
            node_id=nid,
            neighbors=set(neighbors.get(nid, ())),
            cache_capacity=cap,
            failure_prob=fail_prob,
            recovery_budget=rec_budget,
            resident_layers=resident_layers.get(nid, set()),
            initial_cached_layers=initial_cached.get(nid, set()),
            free_cpu=max(node.cpu_capacity_units - u["cpu"], 0.0),
            free_memory=max(node.memory_capacity_mb - u["memory"], 0.0),
            free_storage=max(node.storage_capacity_mb - u["storage"], 0.0),
            risk_score=fail_prob,
            guard_slots=1 if neighbors.get(nid, ()) else 0,
            correlated_risk_group="high-risk" if fail_prob >= 0.18 else "normal-risk",
            node_type=ntype,
            alpha=ntype_cfg["alpha"],
        )
        total_extra_capacity += cap

    analytic_services: Dict[str, AnalyticService] = {}
    real_svc_ids = {svc.service_id for svc in scene.services}
    for svc in scene.services:
        stats = service_stats[svc.service_id]
        svc_enriched = enriched_layers.get(svc.service_id, [])
        required = {item["layer_id"] for item in svc_enriched}
        analytic_services[svc.service_id] = AnalyticService(
            service_id=svc.service_id,
            required_layers=required,
            primary_node_id=primary_nodes[svc.service_id],
            weight=stats["weight"],
            cpu_required=svc.cpu_units,
            memory_required=svc.memory_mb,
            storage_required=svc.storage_mb,
            popularity=stats["popularity"],
            criticality=stats["criticality"],
        )
    for sid, items in enriched_layers.items():
        if sid in real_svc_ids:
            continue
        required = {item["layer_id"] for item in items}
        pnid = primary_nodes[sid]
        analytic_services[sid] = AnalyticService(
            service_id=sid,
            required_layers=required,
            primary_node_id=pnid,
            weight=rng_synth.uniform(0.3, 0.9),
            cpu_required=rng_synth.randint(1, 4),
            memory_required=rng_synth.randint(512, 4096),
            storage_required=rng_synth.randint(300, 3000),
            popularity=rng_synth.uniform(0.2, 0.8),
            criticality=rng_synth.uniform(0.3, 0.9),
        )

    service_deps = _build_service_dependency_chains(scene, analytic_services, seed)
    for sid, deps in service_deps.items():
        if sid in analytic_services:
            analytic_services[sid].dependencies = deps

    ranked = sorted(
        analytic_services.values(),
        key=lambda s: (
            s.criticality * analytic_nodes[s.primary_node_id].failure_prob,
            s.criticality,
        ),
        reverse=True,
    )
    crit_count = max(1, int(len(ranked) * 0.30 + 0.9999)) if ranked else 0
    crit_ids = {s.service_id for s in ranked[:crit_count]}
    for svc in analytic_services.values():
        svc.is_critical = svc.service_id in crit_ids

    _inject_risk_sensitive_candidate_structure(
        problem_nodes=analytic_nodes,
        problem_services=analytic_services,
        layer_sizes=layer_sizes,
        scenario=scenario,
    )

    push_budget = int(total_extra_capacity * scenario.push_budget_ratio)
    return RobustLayerProblem(
        layer_sizes=layer_sizes,
        nodes=analytic_nodes,
        services=analytic_services,
        push_budget=push_budget,
        cloud_assist_beta=0.6,
        storage_penalty_weight=0.12,
        push_penalty_weight=0.12,
        recovery_penalty_weight=0.40,
        edge_transfer_costs=edge_costs,
        cloud_push_cost_weight=1.0,
        edge_transfer_cost_weight=0.35,
        eviction_cost_weight=0.03,
        guard_budget_count=(
            max(1, int(len(analytic_services) * guard_ratio + 0.9999)) if analytic_services else 0
        ),
        conflict_layers=get_version_conflicts(),
        service_dependencies=service_deps,
    )


# ---------------------------------------------------------------------------
# Method evaluation
# ---------------------------------------------------------------------------


def _build_plan(
    problem: RobustLayerProblem,
    method: str,
    seed: int,
    solver_kwargs: Mapping[str, object],
) -> "LayerPlan":
    normalized = method.strip().lower()
    if normalized == "dr_slg_cache":
        return StackelbergCacheSolver(
            problem, seed=seed, use_dr=True, **solver_kwargs,
        ).solve()
    elif normalized == "slg_cache":
        return StackelbergCacheSolver(
            problem, seed=seed, use_dr=False,
        ).solve()
    elif normalized == "rdmo_cache":
        return RDMOCacheOptimizer(problem, seed=seed).solve()
    else:
        return build_baseline_plan(problem, method, seed=seed)


def evaluate_methods(
    problem: RobustLayerProblem,
    methods: Sequence[str],
    seed: int,
    dr_solver_kwargs: Mapping[str, object] | None = None,
) -> List[Dict[str, float]]:
    evaluator = AnalyticRobustnessEvaluator(problem)
    results: List[Dict[str, float]] = []
    solver_kwargs = dict(dr_solver_kwargs or {})

    for offset, method in enumerate(methods):
        plan = _build_plan(problem, method, seed + offset, solver_kwargs)
        result = evaluator.compute_robustness_cost(plan)
        results.append(result)

    return results


def evaluate_methods_with_plans(
    problem: RobustLayerProblem,
    methods: Sequence[str],
    seed: int,
    dr_solver_kwargs: Mapping[str, object] | None = None,
) -> List[tuple["LayerPlan", Dict[str, float]]]:
    """Like evaluate_methods but also returns the plan objects."""
    evaluator = AnalyticRobustnessEvaluator(problem)
    results: List[tuple] = []
    solver_kwargs = dict(dr_solver_kwargs or {})

    for offset, method in enumerate(methods):
        plan = _build_plan(problem, method, seed + offset, solver_kwargs)
        result = evaluator.compute_robustness_cost(plan)
        results.append((plan, result))

    return results


# ---------------------------------------------------------------------------
# Pareto sweep evaluation
# ---------------------------------------------------------------------------


def evaluate_pareto_sweep(
    problem: RobustLayerProblem,
    methods: Sequence[str],
    lambda_values: Sequence[float],
    seed: int,
    dr_solver_kwargs: Mapping[str, object] | None = None,
) -> List[Dict[str, float]]:
    """Evaluate methods across a range of lambda tradeoff values.

    Returns list of dicts with method, lambda, robustness, cost, tradeoff_score.
    """
    evaluator = AnalyticRobustnessEvaluator(problem)
    results: List[Dict[str, float]] = []
    solver_kwargs = dict(dr_solver_kwargs or {})
    for lam in lambda_values:
        for offset, method in enumerate(methods):
            normalized = method.strip().lower()
            if normalized == "dr_slg_cache":
                plan = StackelbergCacheSolver(
                    problem, seed=seed + offset, lambda_tradeoff=lam,
                    use_dr=True, **solver_kwargs,
                ).solve()
            elif normalized == "slg_cache":
                plan = StackelbergCacheSolver(
                    problem, seed=seed + offset, lambda_tradeoff=lam, use_dr=False,
                ).solve()
            elif normalized == "rdmo_cache":
                plan = RDMOCacheOptimizer(problem, seed=seed + offset).solve()
            else:
                plan = build_baseline_plan(problem, method, seed=seed + offset)
            metrics = evaluator.compute_robustness_cost(plan, lambda_tradeoff=lam)
            metrics["lambda"] = lam
            results.append(metrics)
    return results


# ---------------------------------------------------------------------------
# Results I/O
# ---------------------------------------------------------------------------

RESULT_FIELDNAMES = (
    "scenario",
    "guard_ratio",
    "method",
    "recoverable_ratio",
    "layer_ready_ratio",
    "neighbor_recovery_ratio",
    "cloud_assisted_recovery_ratio",
    "guard_coverage_ratio",
    "critical_ready_ratio",
    "risk_weighted_ready_ratio",
    "critical_service_survivability",
    "robustness_benefit",
    "expected_recovery_cost",
    "storage_cost",
    "push_cost",
    "cloud_pull_cost",
    "edge_transfer_cost",
    "eviction_cost",
    "reconfiguration_cost",
    "state_reuse_ratio",
    "edge_reuse_ratio",
    "cloud_pull_ratio",
    "eviction_ratio",
    "capacity_violation_bytes",
    "robustness_cost_score",
    "wc_robustness_cost_score",
    "robustness",
    "cost",
    "tradeoff_score",
)


def write_results(rows: Sequence[Mapping[str, float]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(RESULT_FIELDNAMES))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in RESULT_FIELDNAMES})


def print_summary(rows: Sequence[Mapping[str, float]]) -> None:
    if not rows:
        return
    print("\nChapter 5 analytic evaluation summary")
    print("-" * 110)
    print(
        f"{'scenario':<16} {'method':<20} {'score':>8} "
        f"{'robust':>8} {'cost':>8} {'tradeoff':>9} "
        f"{'ready':>8} {'guard':>8} {'crit':>8} {'recover':>9}"
    )
    print("-" * 110)
    for row in rows:
        print(
            f"{str(row.get('scenario', '')):<16} {str(row.get('method', '')):<20} "
            f"{float(row.get('robustness_cost_score', 0)):>8.3f} "
            f"{float(row.get('robustness', 0)):>8.3f} "
            f"{float(row.get('cost', 0)):>8.3f} "
            f"{float(row.get('tradeoff_score', 0)):>9.3f} "
            f"{float(row.get('layer_ready_ratio', 0)):>8.3f} "
            f"{float(row.get('guard_coverage_ratio', 0)):>8.3f} "
            f"{float(row.get('critical_ready_ratio', 0)):>8.3f} "
            f"{float(row.get('recoverable_ratio', 0)):>9.3f}"
        )


def resolve_methods(raw_methods: Sequence[str], defaults: Sequence[str] = ()) -> list[str]:
    if not defaults:
        from ch5.configs.default import DEFAULT_METHODS
        defaults = DEFAULT_METHODS
    if not raw_methods:
        return list(defaults)
    if len(raw_methods) == 1 and raw_methods[0].strip().lower() == "all":
        return list(defaults)
    return list(raw_methods)
