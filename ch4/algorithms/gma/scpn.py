"""Servers Collaboration Policy Network (SCPN): per-node Actor + centralized Critic, Gumbel-Softmax, replay."""
from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    nn = None
    F = None
    TORCH_AVAILABLE = False


@dataclass(slots=True)
class SCPNTransition:
    s_global: np.ndarray
    s_all: np.ndarray  # (N, per_node_dim)
    a_all: np.ndarray  # (N,) int
    r: float
    s_global_next: np.ndarray
    s_all_next: np.ndarray
    done: bool


def gumbel_softmax_sample(logits: "torch.Tensor", mask: "torch.Tensor", tau: float = 1.0) -> "torch.Tensor":
    """Sample discrete action: logits (N, C), mask (N, C). Returns one-hot (N, C)."""
    if logits is None or not TORCH_AVAILABLE:
        return None
    logits = logits.float()
    logits = torch.where(mask > 0.5, logits, torch.full_like(logits, -1e9))
    gumbel = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
    y = F.softmax((logits + gumbel) / max(tau, 1e-4), dim=-1)
    return y


def gumbel_softmax_hard(y_soft: "torch.Tensor") -> "torch.Tensor":
    """Argmax one-hot from soft sample."""
    idx = y_soft.argmax(dim=-1, keepdim=True)
    return torch.zeros_like(y_soft).scatter_(-1, idx, 1.0)


class SCPN(nn.Module if TORCH_AVAILABLE else object):
    """
    SCPN: one shared Actor (per-node obs -> action logits), one Critic (s_global, a_global -> Q).
    Replay buffer and train step with soft target update.
    """

    def __init__(
        self,
        per_node_obs_dim: int,
        action_dim: int,
        hidden_dim: int = 128,
        max_nodes: int = 64,
        gamma: float = 0.95,
        lambda_reward: float = 1.0,
        tau_soft: float = 0.01,
        lr_actor: float = 1e-4,
        lr_critic: float = 1e-3,
        replay_capacity: int = 10000,
        batch_size: int = 64,
    ):
        if not TORCH_AVAILABLE:
            return
        super().__init__()
        self.per_node_obs_dim = per_node_obs_dim
        self.action_dim = action_dim
        self.max_nodes = max_nodes
        self.gamma = gamma
        self.lambda_reward = lambda_reward
        self.tau_soft = tau_soft
        self.batch_size = batch_size
        self.replay_buffer: deque[SCPNTransition] = deque(maxlen=replay_capacity)

        # s_global for critic = mean(s_all), so dim = per_node_obs_dim. a_global = flatten one-hot (max_nodes * action_dim)
        self.critic_input_dim = per_node_obs_dim + max_nodes * action_dim
        self.actor = nn.Sequential(
            nn.Linear(per_node_obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic = nn.Sequential(
            nn.Linear(self.critic_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.actor_target = nn.Sequential(
            nn.Linear(per_node_obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.critic_target = nn.Sequential(
            nn.Linear(self.critic_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr_critic)

    def actor_forward(self, s_all: "torch.Tensor") -> "torch.Tensor":
        """s_all: (N, per_node_obs_dim). Returns logits (N, action_dim)."""
        return self.actor(s_all)

    def critic_forward(self, s_global: "torch.Tensor", a_onehot: "torch.Tensor") -> "torch.Tensor":
        """s_global: (B, per_node_obs_dim), a_onehot: (B, max_nodes*action_dim). Returns (B, 1)."""
        x = torch.cat([s_global, a_onehot], dim=-1)
        return self.critic(x)

    def store(self, t: SCPNTransition) -> None:
        self.replay_buffer.append(t)

    def _make_s_global(self, s_all: np.ndarray) -> np.ndarray:
        """(N, D) -> (D,) mean over nodes."""
        if s_all.size == 0:
            return np.zeros(self.per_node_obs_dim, dtype=np.float32)
        return np.mean(s_all, axis=0).astype(np.float32)

    def _a_all_to_onehot_padded(self, a_all: np.ndarray, n: int) -> np.ndarray:
        """a_all (n,) -> (max_nodes * action_dim,) padded with zeros."""
        out = np.zeros(self.max_nodes * self.action_dim, dtype=np.float32)
        for i in range(min(n, self.max_nodes)):
            idx = int(a_all[i])
            if 0 <= idx < self.action_dim:
                out[i * self.action_dim + idx] = 1.0
        return out

    def can_train(self) -> bool:
        return len(self.replay_buffer) >= self.batch_size

    def train_step(self, device: Any = None) -> dict[str, float]:
        if not TORCH_AVAILABLE or not self.can_train():
            return {}
        device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        batch = random.sample(list(self.replay_buffer), self.batch_size)
        s_global = torch.as_tensor(
            np.stack([self._make_s_global(t.s_all) for t in batch]),
            dtype=torch.float32,
            device=device,
        )
        s_all_list = [t.s_all for t in batch]
        max_n = max(s.shape[0] for s in s_all_list)
        per_node_dim = self.per_node_obs_dim
        s_all_padded = np.zeros((self.batch_size, self.max_nodes, per_node_dim), dtype=np.float32)
        for b, s in enumerate(s_all_list):
            n = s.shape[0]
            s_all_padded[b, :n] = s
        a_onehot_list = []
        for t in batch:
            aoh = self._a_all_to_onehot_padded(t.a_all, t.s_all.shape[0])
            a_onehot_list.append(aoh)
        a_onehot = torch.as_tensor(np.stack(a_onehot_list), dtype=torch.float32, device=device)
        r = torch.as_tensor([t.r for t in batch], dtype=torch.float32, device=device).unsqueeze(1)
        s_global_next = torch.as_tensor(
            np.stack([self._make_s_global(t.s_all_next) for t in batch]),
            dtype=torch.float32,
            device=device,
        )
        s_all_next_padded = np.zeros((self.batch_size, self.max_nodes, per_node_dim), dtype=np.float32)
        for b, s in enumerate([t.s_all_next for t in batch]):
            n = s.shape[0]
            s_all_next_padded[b, :n] = s
        done = torch.as_tensor([float(t.done) for t in batch], dtype=torch.float32, device=device).unsqueeze(1)

        with torch.no_grad():
            s_next = torch.as_tensor(s_all_next_padded, dtype=torch.float32, device=device)
            a_next_logits = self.actor_target(s_next.view(-1, per_node_dim)).view(self.batch_size, self.max_nodes, self.action_dim)
            a_next_mask = torch.ones_like(a_next_logits, device=device)
            a_next_soft = gumbel_softmax_sample(a_next_logits.view(-1, self.action_dim), a_next_mask.view(-1, self.action_dim), tau=0.5)
            if a_next_soft is not None:
                a_next_soft = a_next_soft.view(self.batch_size, self.max_nodes, self.action_dim)
                a_next_flat = a_next_soft.view(self.batch_size, -1)
                q_next = self.critic_target(torch.cat([s_global_next, a_next_flat], dim=-1))
            else:
                q_next = torch.zeros(self.batch_size, 1, device=device)
            y = self.lambda_reward * r + self.gamma * (1.0 - done) * q_next

        q = self.critic(torch.cat([s_global, a_onehot], dim=-1))
        critic_loss = F.mse_loss(q, y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        s_all_t = torch.as_tensor(s_all_padded, dtype=torch.float32, device=device)
        s_flat = s_all_t.view(-1, per_node_dim)
        a_logits = self.actor(s_flat)
        a_soft = gumbel_softmax_sample(a_logits, torch.ones_like(a_logits, device=device), tau=0.5)
        if a_soft is None:
            actor_loss = torch.tensor(0.0, device=device)
        else:
            a_soft = a_soft.view(self.batch_size, self.max_nodes, self.action_dim)
            a_flat = a_soft.view(self.batch_size, -1)
            q_actor = self.critic(torch.cat([s_global, a_flat], dim=-1))
            actor_loss = -q_actor.mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

        for target, src in [(self.actor_target, self.actor), (self.critic_target, self.critic)]:
            for tp, sp in zip(target.parameters(), src.parameters()):
                tp.data.copy_(self.tau_soft * sp.data + (1.0 - self.tau_soft) * tp.data)

        return {"scpn_critic_loss": float(critic_loss.item()), "scpn_actor_loss": float(actor_loss.item())}

    def sample_actions(
        self,
        s_all: np.ndarray,
        mask_all: np.ndarray,
        device: Any = None,
        eval_mode: bool = False,
        tau: float = 0.5,
    ) -> np.ndarray:
        """s_all (N, D), mask_all (N, action_dim). Returns a_all (N,) int indices."""
        if not TORCH_AVAILABLE or s_all.size == 0:
            return np.zeros(s_all.shape[0], dtype=np.int64)
        device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        s_t = torch.as_tensor(s_all, dtype=torch.float32, device=device)
        mask_t = torch.as_tensor(mask_all, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = self.actor(s_t)
            if eval_mode:
                logits = torch.where(mask_t > 0.5, logits, torch.full_like(logits, -1e9))
                a_idx = logits.argmax(dim=-1)
            else:
                y = gumbel_softmax_sample(logits, mask_t, tau=tau)
                if y is not None:
                    a_idx = y.argmax(dim=-1)
                else:
                    a_idx = logits.argmax(dim=-1)
        return a_idx.cpu().numpy().astype(np.int64)

    def reset_buffer(self) -> None:
        self.replay_buffer.clear()
