from __future__ import annotations

import os
import random

import numpy as np


def resolve_episode_seed(seed_list: tuple[int, ...] | list[int], episode_index: int) -> int:
    seeds = tuple(int(seed) for seed in seed_list)
    if not seeds:
        raise ValueError("seed_list must not be empty")
    return seeds[int(episode_index) % len(seeds)]


def build_seed_usage_counts(seed_list: tuple[int, ...] | list[int], episode_count: int) -> dict[int, int]:
    seeds = tuple(int(seed) for seed in seed_list)
    counts = {seed: 0 for seed in seeds}
    for episode_index in range(int(episode_count)):
        counts[resolve_episode_seed(seeds, episode_index)] += 1
    return counts


def resolve_training_episode_seed(seed_list: tuple[int, ...] | list[int], episode_index: int, *, fallback_seed: int) -> int:
    seeds = tuple(int(seed) for seed in seed_list)
    if episode_index < len(seeds):
        return seeds[int(episode_index)]
    return int(fallback_seed) + int(episode_index)


def build_training_episode_seeds(seed_list: tuple[int, ...] | list[int], episode_count: int, *, fallback_seed: int) -> tuple[int, ...]:
    return tuple(
        resolve_training_episode_seed(seed_list, episode_index, fallback_seed=fallback_seed)
        for episode_index in range(int(episode_count))
    )


def seed_everything(seed: int) -> None:
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(int(seed))
    np.random.seed(int(seed))
    os.environ["PYTHONHASHSEED"] = str(int(seed))
    try:
        import torch

        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))
        torch.use_deterministic_algorithms(True, warn_only=True)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        return


__all__ = [
    "build_seed_usage_counts",
    "build_training_episode_seeds",
    "resolve_episode_seed",
    "resolve_training_episode_seed",
    "seed_everything",
]
