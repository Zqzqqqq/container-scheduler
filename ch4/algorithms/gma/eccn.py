"""Edge-Cloud Convolution Network (ECCN): Chebyshev GCN for soft information sync."""
from __future__ import annotations

from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    TORCH_AVAILABLE = False


def _chebyshev_recurse(L_tilde: "torch.Tensor", x: "torch.Tensor", K: int) -> list["torch.Tensor"]:
    """Compute T_0(L_tilde)x, T_1(L_tilde)x, ..., T_{K-1}(L_tilde)x. x: (N, F). Returns list of (N, F) tensors."""
    out = []
    # T_0(L)x = x
    out.append(x)
    if K <= 1:
        return out
    # T_1(L)x = L_tilde @ x
    t1 = torch.mm(L_tilde, x)
    out.append(t1)
    for k in range(2, K):
        # T_k = 2 * L_tilde @ T_{k-1} - T_{k-2}
        t_next = 2.0 * torch.mm(L_tilde, out[-1]) - out[-2]
        out.append(t_next)
    return out


class ChebyshevGCN(nn.Module):
    """One layer of Chebyshev GCN: y = sum_{k=0}^{K-1} W_k T_k(L_tilde) x."""

    def __init__(self, in_dim: int, out_dim: int, K: int = 3):
        super().__init__()
        self.K = K
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.weight = nn.ParameterList([
            nn.Parameter(torch.empty(in_dim, out_dim))
            for _ in range(K)
        ])
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for w in self.weight:
            nn.init.xavier_uniform_(w)

    def forward(self, x: "torch.Tensor", L_tilde: "torch.Tensor") -> "torch.Tensor":
        # x: (N, in_dim), L_tilde: (N, N)
        terms = _chebyshev_recurse(L_tilde, x, self.K)
        out = torch.mm(terms[0], self.weight[0])
        for k in range(1, len(terms)):
            out = out + torch.mm(terms[k], self.weight[k])
        return out


class ECCN(nn.Module):
    """
    ECCN: multiple Chebyshev GCN layers + final MLP.
    Input: x (N, F), L_tilde (N, N)
    Output: (N, hidden_dim) embedding per node.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        output_dim: int = 32,
        K: int = 3,
        num_layers: int = 2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.num_layers = num_layers
        self.gcn_layers = nn.ModuleList()
        dim = input_dim
        for _ in range(num_layers):
            self.gcn_layers.append(ChebyshevGCN(dim, hidden_dim, K=K))
            dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, x: "torch.Tensor", L_tilde: "torch.Tensor") -> "torch.Tensor":
        # x: (N, F), L_tilde: (N, N)
        h = x
        for gcn in self.gcn_layers:
            h = gcn(h, L_tilde)
            h = torch.relu(h)
        return self.mlp(h)  # (N, output_dim)
