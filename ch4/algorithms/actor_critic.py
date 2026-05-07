from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

try:
    import torch
    import torch.nn as nn
    from torch.distributions import Categorical

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency
    torch = None
    nn = None
    Categorical = None
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:
    class MLP(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Linear(hidden_dim // 2, output_dim),
            )

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.net(inputs)


@dataclass(slots=True)
class RolloutTransition:
    actor_obs: np.ndarray
    critic_obs: np.ndarray
    action: np.ndarray
    log_prob: np.ndarray
    value: np.ndarray
    reward: float
    done: bool
    action_mask: np.ndarray
    tick_id: float = 0.0


@dataclass(slots=True)
class RolloutBuffer:
    transitions: list[RolloutTransition] = field(default_factory=list)

    def append(self, transition: RolloutTransition) -> None:
        self.transitions.append(transition)

    def clear(self) -> None:
        self.transitions.clear()

    def __len__(self) -> int:
        return len(self.transitions)

    def as_batch(self) -> dict[str, np.ndarray]:
        if not self.transitions:
            return {
                "actor_obs": np.empty((0,), dtype=np.float32),
                "critic_obs": np.empty((0,), dtype=np.float32),
                "action": np.empty((0,), dtype=np.int64),
                "log_prob": np.empty((0,), dtype=np.float32),
                "value": np.empty((0,), dtype=np.float32),
                "reward": np.empty((0,), dtype=np.float32),
                "done": np.empty((0,), dtype=np.float32),
                "action_mask": np.empty((0,), dtype=np.float32),
                "tick_id": np.empty((0,), dtype=np.float32),
            }
        return {
            "actor_obs": np.stack([step.actor_obs for step in self.transitions]).astype(np.float32),
            "critic_obs": np.stack([step.critic_obs for step in self.transitions]).astype(np.float32),
            "action": np.stack([step.action for step in self.transitions]).astype(np.int64),
            "log_prob": np.stack([step.log_prob for step in self.transitions]).astype(np.float32),
            "value": np.stack([step.value for step in self.transitions]).astype(np.float32),
            "reward": np.asarray([step.reward for step in self.transitions], dtype=np.float32),
            "done": np.asarray([float(step.done) for step in self.transitions], dtype=np.float32),
            "action_mask": np.stack([step.action_mask for step in self.transitions]).astype(np.float32),
            "tick_id": np.asarray([float(step.tick_id) for step in self.transitions], dtype=np.float32),
        }

    def minibatch_indices(self, num_minibatches: int) -> Iterator[np.ndarray]:
        if not self.transitions:
            return
        total = len(self.transitions)
        num_minibatches = max(1, min(int(num_minibatches), total))
        indices = np.arange(total)
        np.random.shuffle(indices)
        for batch in np.array_split(indices, num_minibatches):
            if len(batch) > 0:
                yield batch


def compute_gae(
    *,
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    dones = np.asarray(dones, dtype=np.float32).reshape(-1)
    advantages = np.zeros_like(rewards, dtype=np.float32)
    returns = np.zeros_like(rewards, dtype=np.float32)
    gae = 0.0
    next_value = float(last_value)
    for index in range(len(rewards) - 1, -1, -1):
        done_mask = 1.0 - float(dones[index])
        delta = float(rewards[index]) + float(gamma) * next_value * done_mask - float(values[index])
        gae = delta + float(gamma) * float(gae_lambda) * done_mask * gae
        advantages[index] = gae
        returns[index] = gae + float(values[index])
        next_value = float(values[index])
    return returns.astype(np.float32), advantages.astype(np.float32)


def compute_gae_grouped(
    *,
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    tick_ids: np.ndarray,
    last_value: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """GAE that respects tick boundaries.

    Multiple transitions within the same tick are independent (same s, s')
    and must not bootstrap from each other. Only tick-level boundaries
    propagate temporal structure.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    dones = np.asarray(dones, dtype=np.float32).reshape(-1)
    tick_ids = np.asarray(tick_ids, dtype=np.float32).reshape(-1)
    n = len(rewards)
    advantages = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)

    gae_carry = 0.0
    next_tick_value = float(last_value)

    i = n - 1
    while i >= 0:
        current_tick = float(tick_ids[i])
        group_end = i
        while i >= 0 and float(tick_ids[i]) == current_tick:
            i -= 1
        group_start = i + 1

        if group_end == n - 1:
            bootstrap_value = float(last_value)
        else:
            bootstrap_value = next_tick_value

        for j in range(group_start, group_end + 1):
            done_mask = 1.0 - float(dones[j])
            delta = float(rewards[j]) + float(gamma) * bootstrap_value * done_mask - float(values[j])
            advantages[j] = delta + float(gamma) * float(gae_lambda) * done_mask * gae_carry
            returns[j] = advantages[j] + float(values[j])

        gae_carry = float(np.mean(advantages[group_start:group_end + 1]))
        next_tick_value = float(np.mean(values[group_start:group_end + 1]))

    return returns.astype(np.float32), advantages.astype(np.float32)


class RunningRewardNormalizer:
    """EMA-RMS reward scaler that preserves reward direction."""

    def __init__(self, clip: float = 5.0, alpha: float = 0.005, warmup: int = 50):
        self._ema_sq = 1.0
        self._count = 0
        self._clip = float(clip)
        self._alpha = float(alpha)
        self._warmup = max(int(warmup), 0)

    def update(self, value: float) -> None:
        self._count += 1
        squared = float(value) * float(value)
        if self._count == 1:
            self._ema_sq = max(squared, 1e-6)
            return
        self._ema_sq += self._alpha * (squared - self._ema_sq)

    def normalize(self, value: float) -> float:
        if self._count < self._warmup:
            normed = float(value)
        else:
            rms = max(self._ema_sq ** 0.5, 1e-6)
            normed = float(value) / rms
        return max(-self._clip, min(self._clip, normed))


def masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> Categorical:
    masked_logits = logits.masked_fill(mask <= 0, -1e9)
    return Categorical(logits=masked_logits)
