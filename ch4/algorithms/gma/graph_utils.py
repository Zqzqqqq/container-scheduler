"""Build graph (A, D, L, L_tilde) from Ch4 runtime context for GMA ECCN."""
from __future__ import annotations

from typing import Any

import numpy as np


def get_node_order(context: Any) -> list[int]:
    """Return a consistent ordering of edge node ids (for rows/cols of A, x)."""
    return sorted(int(n.node_id) for n in context.runtime.edge_nodes)

def build_adjacency_matrix(context: Any, *, zero_overloaded: bool = False, state: Any = None) -> np.ndarray:
    """
    Build NxN adjacency matrix from scene topology.
    Optionally zero out edges to node j when j is overloaded (paper: workload >= remaining resources).
    """
    node_ids = get_node_order(context)
    n = len(node_ids)
    n2id = {i: node_ids[i] for i in range(n)}
    id2n = {node_ids[i]: i for i in range(n)}
    topology = getattr(context.runtime.scene, "topology", None)
    if topology is None or not hasattr(topology, "adjacency"):
        # Fully connected fallback
        A = np.ones((n, n), dtype=np.float32) - np.eye(n, dtype=np.float32)
    else:
        adj = topology.adjacency
        A = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            nid = n2id[i]
            for neighbor_id in adj.get(int(nid), ()):
                j = id2n.get(int(neighbor_id))
                if j is not None:
                    A[i, j] = 1.0
        # Symmetrize (undirected)
        A = np.maximum(A, A.T)
    if zero_overloaded and state is not None and n > 0:
        node_resources = getattr(state, "node_resources", {}) or {}
        for j in range(n):
            nid = n2id[j]
            res = node_resources.get(nid, {})
            cpu_avail = float(res.get("cpu_avail", 0.0) or 0.0)
            mem_avail = float(res.get("mem_avail", 0.0) or 0.0)
            if cpu_avail <= 0.0 and mem_avail <= 0.0:
                A[:, j] = 0.0
    return A


def build_degree_matrix(A: np.ndarray) -> np.ndarray:
    """D_ii = degree of node i (sum of row i)."""
    d = np.sum(A, axis=1)
    return np.diag(d.astype(np.float32))


def normalized_laplacian(A: np.ndarray, D: np.ndarray) -> np.ndarray:
    """L = I - D^{-1/2} A D^{-1/2} (symmetric normalized Laplacian)."""
    n = A.shape[0]
    d_inv_sqrt = np.zeros_like(D)
    for i in range(n):
        deg = max(float(D[i, i]), 1e-8)
        d_inv_sqrt[i, i] = 1.0 / (deg ** 0.5)
    L = np.eye(n, dtype=np.float32) - (d_inv_sqrt @ A @ d_inv_sqrt)
    return L.astype(np.float32)


def chebyshev_transform(L: np.ndarray) -> tuple[np.ndarray, float]:
    """
    L_tilde = 2*L / lambda_max - I for Chebyshev polynomials.
    Returns (L_tilde, lambda_max).
    """
    eigs = np.linalg.eigvalsh(L)
    lambda_max = float(np.max(eigs))
    if lambda_max < 1e-8:
        lambda_max = 1.0
    n = L.shape[0]
    L_tilde = (2.0 / lambda_max) * L - np.eye(n, dtype=np.float32)
    return L_tilde.astype(np.float32), lambda_max


def build_graph(context: Any, *, zero_overloaded: bool = False, state: Any = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Returns (A, D, L, L_tilde, lambda_max) and consistent node order via get_node_order(context).
    """
    A = build_adjacency_matrix(context, zero_overloaded=zero_overloaded, state=state)
    D = build_degree_matrix(A)
    L = normalized_laplacian(A, D)
    L_tilde, lambda_max = chebyshev_transform(L)
    return A, D, L, L_tilde, lambda_max
