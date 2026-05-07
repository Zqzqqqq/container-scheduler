from __future__ import annotations

from dataclasses import dataclass, field
import heapq
from math import inf
from typing import Iterable

from foundation.entities.models import EdgeNodeDefinition


@dataclass(frozen=True, slots=True)
class NetworkTopology:
    adjacency: dict[int, tuple[int, ...]]
    edge_metrics: dict[tuple[int, int], dict[str, float]] = field(default_factory=dict)

    def neighbors(self, node_id: int) -> tuple[int, ...]:
        return self.adjacency.get(node_id, ())

    @staticmethod
    def _edge_key(left: int, right: int) -> tuple[int, int]:
        return (left, right) if left <= right else (right, left)

    def shortest_hops(self, start: int, end: int) -> int:
        if start == end:
            return 0
        seen = {start}
        frontier = [(start, 0)]
        while frontier:
            node_id, hops = frontier.pop(0)
            for neighbor in self.neighbors(node_id):
                if neighbor == end:
                    return hops + 1
                if neighbor not in seen:
                    seen.add(neighbor)
                    frontier.append((neighbor, hops + 1))
        return int(inf)

    def link_delay_ms(self, start: int, end: int) -> float:
        metric = self.edge_metrics.get(self._edge_key(start, end))
        if metric is not None:
            return float(metric["wired_delay_ms"])
        if end in self.neighbors(start):
            return 2.0
        return float("inf")

    def link_bandwidth_mbps(self, start: int, end: int) -> float:
        metric = self.edge_metrics.get(self._edge_key(start, end))
        if metric is not None:
            return float(metric["bandwidth_mbps"])
        if end in self.neighbors(start):
            return 100.0
        return 0.0

    def shortest_path_delay_ms(self, start: int, end: int) -> float:
        if start == end:
            return 0.0
        frontier: list[tuple[float, int]] = [(0.0, start)]
        best = {start: 0.0}
        while frontier:
            total_delay, node_id = heapq.heappop(frontier)
            if node_id == end:
                return total_delay
            if total_delay > best.get(node_id, float("inf")):
                continue
            for neighbor in self.neighbors(node_id):
                candidate = total_delay + self.link_delay_ms(node_id, neighbor)
                if candidate < best.get(neighbor, float("inf")):
                    best[neighbor] = candidate
                    heapq.heappush(frontier, (candidate, neighbor))
        return float("inf")


def build_connected_topology(
    edge_nodes: Iterable[EdgeNodeDefinition],
    rng,
    density: float,
    *,
    base_wired_delay_ms: float = 2.0,
    distance_delay_scale: float = 50.0,
    base_bandwidth_mbps: float = 100.0,
    distance_bandwidth_scale: float = 100.0,
) -> NetworkTopology:
    nodes = list(edge_nodes)
    if len(nodes) <= 1:
        return NetworkTopology(adjacency={node.node_id: tuple() for node in nodes}, edge_metrics={})

    all_edges: list[tuple[int, int, float]] = []
    for idx, left in enumerate(nodes):
        for jdx in range(idx + 1, len(nodes)):
            right = nodes[jdx]
            all_edges.append((left.node_id, right.node_id, left.distance_to(right)))
    all_edges.sort(key=lambda item: item[2])

    parent = {node.node_id: node.node_id for node in nodes}

    def find(node_id: int) -> int:
        while parent[node_id] != node_id:
            parent[node_id] = parent[parent[node_id]]
            node_id = parent[node_id]
        return node_id

    def union(left_id: int, right_id: int) -> bool:
        left_root = find(left_id)
        right_root = find(right_id)
        if left_root == right_root:
            return False
        parent[right_root] = left_root
        return True

    selected: set[tuple[int, int]] = set()
    for left_id, right_id, _ in all_edges:
        if union(left_id, right_id):
            selected.add(tuple(sorted((left_id, right_id))))
        if len(selected) == len(nodes) - 1:
            break

    target_edges = max(len(nodes) - 1, int(len(all_edges) * density))
    remaining = [tuple(sorted((left_id, right_id))) for left_id, right_id, _ in all_edges if tuple(sorted((left_id, right_id))) not in selected]
    if remaining and len(selected) < target_edges:
        extras = rng.sample(remaining, min(target_edges - len(selected), len(remaining)))
        selected.update(extras)

    adjacency: dict[int, list[int]] = {node.node_id: [] for node in nodes}
    node_by_id = {node.node_id: node for node in nodes}
    edge_metrics: dict[tuple[int, int], dict[str, float]] = {}
    for left_id, right_id in selected:
        adjacency[left_id].append(right_id)
        adjacency[right_id].append(left_id)
        distance = node_by_id[left_id].distance_to(node_by_id[right_id])
        edge_metrics[(left_id, right_id)] = {
            "wired_delay_ms": float(base_wired_delay_ms + distance / max(distance_delay_scale, 1e-6)),
            "bandwidth_mbps": float(
                max(
                    base_bandwidth_mbps * 0.1,
                    base_bandwidth_mbps / (1.0 + distance / max(distance_bandwidth_scale, 1e-6)),
                )
            ),
        }

    return NetworkTopology(
        adjacency={node_id: tuple(sorted(neighbors)) for node_id, neighbors in adjacency.items()},
        edge_metrics=edge_metrics,
    )
