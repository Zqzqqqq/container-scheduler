"""Hunger Games Search (HGS) algorithm for container migration optimization."""
from __future__ import annotations

import math
import random
from typing import Any

import numpy as np

from ch4.algorithms.td_hgs.fitness import compute_fitness


def solve_migration_plan(
    candidates: list[tuple[int, int, tuple[int, ...]]],
    state: Any,
    context: Any,
    *,
    alpha: float = 1.0,
    beta: float = 4.0,
    gamma: float = 1.0,
    population_size: int = 10,
    max_iterations: int = 20,
    b: float = 0.3,
    seed: int | None = None,
) -> dict[int, int | None]:
    """
    Solve migration plan using Hunger Games Search (HGS).

    Args:
        candidates: List of (instance_id, source_node_id, target_node_ids) tuples
        state: Current Chapter4RuntimeState
        context: Runtime context
        alpha: Weight for delay term
        beta: Weight for load balance term
        gamma: Weight for migration cost term
        population_size: Number of individuals (Q in paper)
        max_iterations: Maximum iterations (A in paper)
        b: Constant parameter (b in paper, default 0.3)
        seed: Random seed

    Returns:
        Best migration plan: dict[instance_id -> target_node_id | None]
    """
    if not candidates:
        return {}

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    num_candidates = len(candidates)
    # Each individual: vector of length num_candidates, each element in [0, K] where K = num_targets
    # 0 means no migration, 1..K means migrate to target index (j-1)

    # Initialize population: half biased toward migration, half uniform
    population: list[np.ndarray] = []
    for p_idx in range(population_size):
        individual = np.zeros(num_candidates, dtype=np.float32)
        for i, (_, _, target_node_ids) in enumerate(candidates):
            K = float(len(target_node_ids))
            if p_idx < population_size // 2:
                individual[i] = random.uniform(0.5, K)
            else:
                individual[i] = random.uniform(0.0, K)
        population.append(individual)

    # Track best solution
    best_fitness = float("inf")
    best_plan: dict[int, int | None] = {}
    best_individual: np.ndarray | None = None

    # Main loop
    for iteration in range(max_iterations):
        # Evaluate fitness for all individuals
        fitness_values: list[float] = []
        plans: list[dict[int, int | None]] = []

        for individual in population:
            plan = _decode_individual(individual, candidates)
            fitness = compute_fitness(state, context, plan, alpha=alpha, beta=beta, gamma=gamma)
            fitness_values.append(fitness)
            plans.append(plan)

            if fitness < best_fitness:
                best_fitness = fitness
                best_plan = plan
                best_individual = individual.copy()

        if best_individual is None:
            continue

        # Find worst and best fitness in current iteration
        worst_fitness = max(fitness_values)
        best_iter_fitness = min(fitness_values)
        best_iter_idx = fitness_values.index(best_iter_fitness)
        X_star = population[best_iter_idx].copy()

        # Calculate hunger degree (HG) for each individual
        HG_list: list[float] = []
        SH = 0.0
        for i, fitness in enumerate(fitness_values):
            if fitness == best_iter_fitness:
                HG = 0.0
            else:
                # Calculate TH (paper eq. 48)
                UB = float(len(candidates[0][2]) if candidates else 1.0)
                LB = 0.0
                r7 = random.random()
                if worst_fitness == best_iter_fitness:
                    TH = 0.0
                else:
                    TH = 2.0 * r7 * (fitness - best_iter_fitness) / (worst_fitness - best_iter_fitness) * (UB - LB)
                LH = 0.0  # Lower bound of H (can be tuned)
                H = max(LH, TH)
                HG = fitness + H
            HG_list.append(HG)
            SH += HG

        # Update positions
        v = 2.0 * (1.0 - float(iteration) / float(max_iterations))  # Paper eq. 43

        for i, individual in enumerate(population):
            r1 = random.random()
            r2 = random.random()
            r3 = random.random()
            r4 = random.random()
            r5 = random.random()
            r6 = random.random()

            # Calculate W1 (paper eq. 44)
            if r4 < b:
                W1 = HG_list[i] * (float(population_size) / max(SH, 1e-8)) * r5
            else:
                W1 = 1.0

            # Calculate W2 (paper eq. 45)
            W2 = 2.0 * r6 * (1.0 - math.exp(-abs(HG_list[i] - SH)))

            # Calculate E (paper eq. 40) — sech; clamp to avoid overflow
            diff = abs(fitness_values[i] - best_iter_fitness)
            x = min(float(diff), 700.0)
            E = 2.0 / (math.exp(x) + math.exp(-x))

            # Calculate R (paper eq. 42)
            R = 2.0 * v * r3 - v

            # Update position (paper eq. 39)
            if r1 < b:
                # Random walk
                randn_val = random.gauss(0.0, 1.0)
                individual[:] = individual * (1.0 + randn_val)
            else:
                if r2 > E:
                    individual[:] = W1 * X_star + R * W2 * np.abs(X_star - individual)
                else:
                    individual[:] = W1 * X_star - R * W2 * np.abs(X_star - individual)

            # Clamp to valid range
            for j, (_, _, target_node_ids) in enumerate(candidates):
                individual[j] = max(0.0, min(individual[j], float(len(target_node_ids))))

    return best_plan


def _decode_individual(individual: np.ndarray, candidates: list[tuple[int, int, tuple[int, ...]]]) -> dict[int, int | None]:
    """
    Decode continuous individual to discrete migration plan.

    Args:
        individual: Continuous vector [0, K] for each candidate
        candidates: List of (instance_id, source_node_id, target_node_ids)

    Returns:
        Migration plan: dict[instance_id -> target_node_id | None]
    """
    plan: dict[int, int | None] = {}

    for i, (instance_id, _, target_node_ids) in enumerate(candidates):
        value = float(individual[i])
        # Round to nearest integer: 0 = no migration, 1..K = target index (j-1)
        choice = int(round(value))
        if choice == 0 or choice > len(target_node_ids):
            plan[instance_id] = None
        else:
            # choice is 1-indexed, convert to 0-indexed
            target_idx = choice - 1
            if 0 <= target_idx < len(target_node_ids):
                plan[instance_id] = target_node_ids[target_idx]
            else:
                plan[instance_id] = None

    return plan
