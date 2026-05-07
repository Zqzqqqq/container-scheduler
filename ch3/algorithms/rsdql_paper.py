from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ch3.objectives import build_interaction_matrix, collect_episode_metrics, summary_is_better
from ch3.train.seeding import seed_everything
from foundation.contracts.algorithm import DeploymentPlan

TORCH_AVAILABLE = False
IMPORT_ERROR: Exception | None = None
torch = None
nn = None
F = None
optim = None

try:
    import os

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim

    TORCH_AVAILABLE = True
except Exception as exc:  # pragma: no cover
    IMPORT_ERROR = exc


def compute_paper_reward(*, episode_index: int, cost: float, min_cost: float, reward_anchor: float, is_valid: bool) -> dict[str, float]:
    if episode_index == 0:
        return {
            "reward": 0.0,
            "next_min_cost": cost if is_valid else min_cost,
            "next_reward_anchor": reward_anchor,
        }
    if not is_valid:
        return {"reward": -100.0, "next_min_cost": min_cost, "next_reward_anchor": reward_anchor}
    if cost < min_cost:
        next_reward_anchor = reward_anchor + 10.0
        return {"reward": next_reward_anchor, "next_min_cost": cost, "next_reward_anchor": next_reward_anchor}
    if math.isclose(cost, min_cost, rel_tol=1e-9, abs_tol=1e-9):
        return {"reward": reward_anchor, "next_min_cost": min_cost, "next_reward_anchor": reward_anchor}
    return {"reward": min_cost - cost, "next_min_cost": min_cost, "next_reward_anchor": reward_anchor}


def calculate_joint_cost(*, scene, deployment_plan: DeploymentPlan, beta: float, resource_weights: tuple[float, ...]) -> dict[str, float]:
    interaction_matrix, service_ids = build_interaction_matrix(scene)
    communication_cost = _communication_cost(scene, deployment_plan, interaction_matrix, service_ids)
    usage_variance = _usage_variance(scene, deployment_plan, resource_weights)
    normalized_communication = _normalize_cost_component(communication_cost)
    normalized_usage_variance = _normalize_cost_component(usage_variance)
    joint_cost = beta * normalized_communication + (1.0 - beta) * normalized_usage_variance
    return {
        "communication_cost": communication_cost,
        "usage_variance": usage_variance,
        "normalized_communication": normalized_communication,
        "normalized_usage_variance": normalized_usage_variance,
        "joint_cost": joint_cost,
    }


def _normalize_cost_component(value: float) -> float:
    value = max(float(value), 0.0)
    return value / (1.0 + value)


def _communication_cost(scene, deployment_plan: DeploymentPlan, matrix: np.ndarray, service_ids: tuple[str, ...]) -> float:
    undirected = matrix + matrix.T
    total = 0.0
    for src_idx, src_service_id in enumerate(service_ids):
        left = deployment_plan.placements.get(src_service_id, ())
        if not left:
            continue
        for dst_idx in range(src_idx + 1, len(service_ids)):
            dst_service_id = service_ids[dst_idx]
            right = deployment_plan.placements.get(dst_service_id, ())
            if not right:
                continue
            weight = undirected[src_idx, dst_idx]
            if weight <= 0:
                continue
            pair_weight = weight / max(len(left) * len(right), 1)
            for left_node in left:
                for right_node in right:
                    if left_node == right_node:
                        continue
                    total += pair_weight * scene.topology.shortest_hops(left_node, right_node)
    return float(total)


def _usage_variance(scene, deployment_plan: DeploymentPlan, resource_weights: tuple[float, ...]) -> float:
    services_by_id = {service.service_id: service for service in scene.services}
    max_cpu_per_slot = max((service.cpu_units for service in scene.services), default=1)
    max_memory_per_slot = max((service.memory_mb for service in scene.services), default=1)
    cpu_usages = []
    memory_usages = []
    for node in scene.edge_nodes:
        placed_service_ids = [
            service_id
            for service_id, node_ids in deployment_plan.placements.items()
            for deployed_node_id in node_ids
            if deployed_node_id == node.node_id
        ]
        used_cpu = sum(services_by_id[service_id].cpu_units for service_id in placed_service_ids)
        used_memory = sum(services_by_id[service_id].memory_mb for service_id in placed_service_ids)
        cpu_capacity = max(node.max_containers * max_cpu_per_slot, 1)
        memory_capacity = max(node.max_containers * max_memory_per_slot, 1)
        cpu_usages.append(used_cpu / cpu_capacity)
        memory_usages.append(used_memory / memory_capacity)
    weights = tuple(resource_weights) or (0.5, 0.5)
    cpu_variance = float(np.var(cpu_usages or [0.0]))
    memory_variance = float(np.var(memory_usages or [0.0]))
    return weights[0] * cpu_variance + (weights[1] * memory_variance if len(weights) > 1 else 0.0)


if TORCH_AVAILABLE:
    class NodeSelectionDQN(nn.Module):
        def __init__(self, node_dim: int, service_dim: int, global_dim: int, hidden_dim: int):
            super().__init__()
            self.node_encoder = nn.Sequential(
                nn.Linear(node_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.context_encoder = nn.Sequential(
                nn.Linear(service_dim + global_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, node_x, service_context, global_context, valid_mask=None):
            node_hidden = self.node_encoder(node_x)
            context_hidden = self.context_encoder(torch.cat([service_context, global_context], dim=-1))
            context_hidden = context_hidden.unsqueeze(0).expand(node_hidden.size(0), -1)
            q_values = self.head(torch.cat([node_hidden, context_hidden], dim=-1)).squeeze(-1)
            if valid_mask is not None:
                q_values = q_values.masked_fill(valid_mask == 0, -1e9)
            return q_values


class Chapter3RSDQLPaperPlacementAlgorithm:
    algorithm_version = "rsdql_paper_v1"

    def __init__(self, *, config, model_path: str | Path | None = None, name: str = "rsdql_paper"):
        self.name = name
        self.config = config
        self.model_path = Path(model_path) if model_path is not None else None
        self.training_mode = False
        self.current_episode_seed: int | None = None
        self.current_episode_index = 0
        self.instance_network = None
        self.node_network = None
        self.optimizer = None
        self.buffer = deque(maxlen=self.config.replay_capacity)
        self.model_loaded = False
        self.epsilon = self.config.epsilon_start
        self.best_eval_runtime_objective = float("inf")
        self.best_eval_summary: dict[str, Any] | None = None
        self.last_training_summary: dict[str, Any] | None = None
        self.last_eval_summary: dict[str, Any] | None = None
        self.min_cost = float("inf")
        self.reward_anchor = 0.0
        self._pending_plan: DeploymentPlan | None = None
        self._pending_scene = None
        self._pending_transitions: list[dict[str, Any]] = []
        self._replay_rng = np.random.default_rng(self.config.seed + 10_000)
        self._exploration_rng = np.random.default_rng(self.config.seed + 20_000)

    def prepare_episode(self, *, scene_seed: int, training: bool, episode_index: int = 0) -> None:
        self.training_mode = training
        self.current_episode_seed = int(scene_seed)
        self.current_episode_index = int(episode_index)
        seed_everything(int(scene_seed))
        self._exploration_rng = np.random.default_rng(int(scene_seed) + 20_000)

    def plan(self, scene) -> DeploymentPlan:
        if self.current_episode_seed is None:
            self.prepare_episode(scene_seed=scene.spec.seed, training=False, episode_index=0)
        if self.model_path is not None and TORCH_AVAILABLE and not self.model_loaded:
            self.load_checkpoint(self.model_path)
        if TORCH_AVAILABLE:
            self._ensure_network()

        fixed_counts = self._fixed_container_counts(scene)
        interaction_matrix, service_ids = build_interaction_matrix(scene)
        users_by_service = self._users_by_service(scene)
        node_allocations = {node.node_id: [] for node in scene.edge_nodes}
        placements: dict[str, list[int]] = {service.service_id: [] for service in scene.services}
        queue = self._container_queue(scene, fixed_counts)
        transitions: list[dict[str, Any]] = []

        for step_index, service_id in enumerate(queue):
            state = self._build_step_state(
                scene=scene,
                service_id=service_id,
                fixed_counts=fixed_counts,
                placements=placements,
                node_allocations=node_allocations,
                step_index=step_index,
                total_steps=len(queue),
                interaction_matrix=interaction_matrix,
                service_ids=service_ids,
                users_by_service=users_by_service,
            )
            valid_nodes = [node.node_id for node in scene.edge_nodes if len(node_allocations[node.node_id]) < node.max_containers]
            if not valid_nodes:
                valid_nodes = [min(scene.edge_nodes, key=lambda node: (len(node_allocations[node.node_id]), node.node_id)).node_id]
            selected_node_id = self._select_node(
                scene=scene,
                service_id=service_id,
                state=state,
                valid_nodes=valid_nodes,
                placements=placements,
                node_allocations=node_allocations,
            )
            placements[service_id].append(selected_node_id)
            node_allocations[selected_node_id].append(service_id)
            next_state = self._build_step_state(
                scene=scene,
                service_id=service_id,
                fixed_counts=fixed_counts,
                placements=placements,
                node_allocations=node_allocations,
                step_index=step_index + 1,
                total_steps=len(queue),
                interaction_matrix=interaction_matrix,
                service_ids=service_ids,
                users_by_service=users_by_service,
            )
            transitions.append(
                {
                    "node_features": state["node_features"],
                    "service_context": state["service_context"],
                    "global_context": state["global_context"],
                    "valid_nodes": tuple(valid_nodes),
                    "action": selected_node_id,
                    "next_node_features": next_state["node_features"],
                    "next_service_context": next_state["service_context"],
                    "next_global_context": next_state["global_context"],
                    "next_valid_nodes": tuple(
                        node.node_id for node in scene.edge_nodes if len(node_allocations[node.node_id]) < node.max_containers
                    ) or tuple(valid_nodes),
                    "done": step_index == len(queue) - 1,
                }
            )

        plan = DeploymentPlan(
            placements={service_id: tuple(node_ids) for service_id, node_ids in placements.items() if node_ids},
            metadata={
                "strategy": self.name,
                "scene_fingerprint": scene.fingerprint(),
                "scene_seed": scene.spec.seed,
                "algorithm_version": self.algorithm_version,
            },
        )
        self._pending_plan = plan
        self._pending_scene = scene
        self._pending_transitions = transitions
        return plan

    def on_episode_end(self, context, metrics) -> None:
        if not self.training_mode or self._pending_plan is None or self._pending_scene is None:
            self._clear_pending()
            return
        joint_cost = calculate_joint_cost(
            scene=self._pending_scene,
            deployment_plan=self._pending_plan,
            beta=self.config.beta,
            resource_weights=self.config.resource_weights,
        )
        reward_payload = compute_paper_reward(
            episode_index=self.current_episode_index,
            cost=joint_cost["joint_cost"],
            min_cost=self.min_cost,
            reward_anchor=self.reward_anchor,
            is_valid=self._is_valid_plan(self._pending_scene, self._pending_plan),
        )
        self.min_cost = reward_payload["next_min_cost"]
        self.reward_anchor = reward_payload["next_reward_anchor"]
        self._apply_shared_reward(reward_payload["reward"])
        for transition in self._pending_transitions:
            self.buffer.append(transition)
        warmup_active = (self.current_episode_index + 1) <= self.config.warmup_episodes
        loss = 0.0
        if not warmup_active and TORCH_AVAILABLE:
            loss = self._update_network()
            self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)
        episode_metrics = collect_episode_metrics(
            scene=self._pending_scene,
            deployment_plan=self._pending_plan,
            runtime_metrics=metrics,
            episode=self.current_episode_index + 1,
            deployment_accounting=context.deployment_accounting,
        )
        self.last_training_summary = {
            "scene_seed": self.current_episode_seed,
            "scene_fingerprint": self._pending_scene.fingerprint(),
            "episode_reward": reward_payload["reward"],
            "joint_cost": joint_cost["joint_cost"],
            "communication_cost": joint_cost["communication_cost"],
            "usage_variance": joint_cost["usage_variance"],
            "runtime_objective": episode_metrics["runtime_objective"],
            "success_rate": metrics.success_rate,
            "avg_response_time_ms": metrics.avg_response_time_ms,
            "image_pull_cost": episode_metrics["image_pull_cost"],
            "resource_cost": episode_metrics["resource_cost"],
            "epsilon": self.epsilon,
            "loss": loss,
            "warmup_active": warmup_active,
            "buffer_size": len(self.buffer),
            "algorithm_version": self.algorithm_version,
        }
        self._clear_pending()

    def save_checkpoint(self, path: str | Path) -> Path:
        self._require_dependencies()
        self._ensure_network()
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm_version": self.algorithm_version,
                "config": asdict(self.config),
                "node_network": self.node_network.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "min_cost": self.min_cost,
                "reward_anchor": self.reward_anchor,
                "best_eval_runtime_objective": self.best_eval_runtime_objective,
                "best_eval_summary": self.best_eval_summary,
            },
            checkpoint_path,
        )
        return checkpoint_path

    def load_checkpoint(self, path: str | Path) -> None:
        self._require_dependencies()
        self._ensure_network()
        checkpoint = torch.load(Path(path), map_location=self._device(), weights_only=False)
        self.node_network.load_state_dict(checkpoint["node_network"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
        self.min_cost = float(checkpoint.get("min_cost", self.min_cost))
        self.reward_anchor = float(checkpoint.get("reward_anchor", self.reward_anchor))
        self.best_eval_runtime_objective = float(
            checkpoint.get("best_eval_runtime_objective", self.best_eval_runtime_objective)
        )
        self.best_eval_summary = checkpoint.get("best_eval_summary")
        self.model_loaded = True

    def record_eval_summary(self, summary: dict[str, Any]) -> None:
        self.last_eval_summary = summary
        if summary_is_better(summary, self.best_eval_summary):
            self.best_eval_summary = dict(summary)
            self.best_eval_runtime_objective = float(summary.get("runtime_objective", self.best_eval_runtime_objective))

    def _require_dependencies(self) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError(f"RSDQL paper baseline requires torch to train or load checkpoints: {IMPORT_ERROR}")

    def _ensure_network(self) -> None:
        if not TORCH_AVAILABLE or self.node_network is not None:
            return
        self.node_network = NodeSelectionDQN(node_dim=7, service_dim=6, global_dim=4, hidden_dim=self.config.hidden_dim).to(self._device())
        self.optimizer = optim.Adam(self.node_network.parameters(), lr=self.config.learning_rate)

    def _device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _fixed_container_counts(self, scene) -> dict[str, int]:
        users_by_service = self._users_by_service(scene)
        counts: dict[str, int] = {}
        for service in scene.services:
            counts[service.service_id] = max(
                1,
                min(self.config.max_instances, self._heuristic_demand(scene, service, users_by_service.get(service.service_id, []))),
            )
        return counts

    def _users_by_service(self, scene) -> dict[str, list]:
        job_types = {job.job_type_id: job for job in scene.job_types}
        service_users: dict[str, list] = {service.service_id: [] for service in scene.services}
        for user in scene.users:
            seen = set()
            for task in job_types[user.job_type_id].tasks:
                if task.service_id in seen:
                    continue
                seen.add(task.service_id)
                service_users.setdefault(task.service_id, []).append(user)
        return service_users

    def _heuristic_demand(self, scene, service, users) -> int:
        if not users:
            return 1
        avg_interval = sum(user.interval_ms for user in users) / max(len(users), 1)
        avg_alpha = self._service_alpha(scene, service.service_id)
        arrival_rate = len(users) / max(avg_interval, 1.0)
        processing_ms = 8.0 + service.cpu_units * 4.0 * avg_alpha
        service_rate = 1.0 / max(processing_ms, 1.0)
        demand = int(np.ceil(arrival_rate / max(service_rate * 0.75, 1e-9)))
        return max(1, min(self.config.max_instances, demand))

    def _service_alpha(self, scene, service_id: str) -> float:
        alphas = [task.alpha for job in scene.job_types for task in job.tasks if task.service_id == service_id]
        return float(sum(alphas) / len(alphas)) if alphas else 1.0

    def _container_queue(self, scene, fixed_counts: dict[str, int]) -> list[str]:
        queue: list[str] = []
        for service in scene.services:
            queue.extend([service.service_id] * fixed_counts[service.service_id])
        return queue

    def _build_step_state(
        self,
        *,
        scene,
        service_id: str,
        fixed_counts: dict[str, int],
        placements: dict[str, list[int]],
        node_allocations: dict[int, list[str]],
        step_index: int,
        total_steps: int,
        interaction_matrix: np.ndarray,
        service_ids: tuple[str, ...],
        users_by_service: dict[str, list],
    ) -> dict[str, np.ndarray]:
        services_by_id = {service.service_id: service for service in scene.services}
        service = services_by_id[service_id]
        max_cpu = max((candidate.cpu_units for candidate in scene.services), default=1)
        max_memory = max((candidate.memory_mb for candidate in scene.services), default=1)
        max_freq = max((candidate.frequency_hz for candidate in scene.edge_nodes), default=1)
        service_index = {identifier: idx for idx, identifier in enumerate(service_ids)}
        interaction_row = interaction_matrix[service_index[service_id]] if len(service_ids) else np.zeros(1)
        current_plan = DeploymentPlan(
            placements={identifier: tuple(node_ids) for identifier, node_ids in placements.items() if node_ids},
        )
        cost_snapshot = calculate_joint_cost(
            scene=scene,
            deployment_plan=current_plan,
            beta=self.config.beta,
            resource_weights=self.config.resource_weights,
        )
        user_nodes = [user.closest_node_id for user in users_by_service.get(service_id, [])]
        max_hops = max(len(scene.edge_nodes) - 1, 1)
        node_features = []
        for node in scene.edge_nodes:
            assigned = node_allocations[node.node_id]
            cpu_load = sum(services_by_id[assigned_service_id].cpu_units for assigned_service_id in assigned)
            memory_load = sum(services_by_id[assigned_service_id].memory_mb for assigned_service_id in assigned)
            avg_hops = (
                sum(scene.topology.shortest_hops(origin, node.node_id) for origin in user_nodes) / max(len(user_nodes), 1)
                if user_nodes
                else 0.0
            )
            node_features.append(
                [
                    len(assigned) / max(node.max_containers, 1),
                    (node.max_containers - len(assigned)) / max(node.max_containers, 1),
                    cpu_load / max(node.max_containers * max_cpu, 1),
                    memory_load / max(node.max_containers * max_memory, 1),
                    avg_hops / max_hops,
                    1.0 if service_id in assigned else 0.0,
                    node.frequency_hz / max_freq,
                ]
            )
        service_context = np.asarray(
            [
                service.cpu_units / max_cpu,
                service.memory_mb / max_memory,
                len(placements[service_id]) / max(fixed_counts[service_id], 1),
                (fixed_counts[service_id] - len(placements[service_id])) / max(fixed_counts[service_id], 1),
                float((interaction_row > 0).sum()) / max(len(service_ids) - 1, 1),
                len(users_by_service.get(service_id, [])) / max(len(scene.users), 1),
            ],
            dtype=np.float32,
        )
        global_context = np.asarray(
            [
                step_index / max(total_steps, 1),
                (total_steps - step_index) / max(total_steps, 1),
                cost_snapshot["normalized_communication"],
                cost_snapshot["normalized_usage_variance"],
            ],
            dtype=np.float32,
        )
        return {
            "node_features": np.asarray(node_features, dtype=np.float32),
            "service_context": service_context,
            "global_context": global_context,
        }

    def _select_node(self, *, scene, service_id: str, state: dict[str, np.ndarray], valid_nodes: list[int], placements: dict[str, list[int]], node_allocations: dict[int, list[str]]) -> int:
        if self.model_path is None or not TORCH_AVAILABLE:
            return self._select_node_fallback(scene=scene, service_id=service_id, valid_nodes=valid_nodes, placements=placements, node_allocations=node_allocations)
        node_x = torch.as_tensor(state["node_features"], dtype=torch.float32, device=self._device())
        service_context = torch.as_tensor(state["service_context"], dtype=torch.float32, device=self._device())
        global_context = torch.as_tensor(state["global_context"], dtype=torch.float32, device=self._device())
        valid_mask = torch.zeros(node_x.size(0), dtype=torch.float32, device=self._device())
        for node_id in valid_nodes:
            valid_mask[node_id] = 1.0
        if self.training_mode and self._exploration_rng.random() < self.epsilon:
            return int(valid_nodes[int(self._exploration_rng.integers(0, len(valid_nodes)))])
        self.node_network.eval()
        with torch.no_grad():
            q_values = self.node_network(node_x, service_context, global_context, valid_mask=valid_mask)
        self.node_network.train()
        return int(torch.argmax(q_values).item())

    def _select_node_fallback(self, *, scene, service_id: str, valid_nodes: list[int], placements: dict[str, list[int]], node_allocations: dict[int, list[str]]) -> int:
        best_node_id = valid_nodes[0]
        best_cost = float("inf")
        for node_id in valid_nodes:
            candidate_placements = {identifier: list(node_ids) for identifier, node_ids in placements.items()}
            candidate_placements[service_id].append(node_id)
            candidate_plan = DeploymentPlan(
                placements={identifier: tuple(node_ids) for identifier, node_ids in candidate_placements.items() if node_ids},
            )
            candidate_cost = calculate_joint_cost(
                scene=scene,
                deployment_plan=candidate_plan,
                beta=self.config.beta,
                resource_weights=self.config.resource_weights,
            )["joint_cost"]
            if candidate_cost < best_cost or (math.isclose(candidate_cost, best_cost) and node_id < best_node_id):
                best_cost = candidate_cost
                best_node_id = node_id
        return best_node_id

    def _apply_shared_reward(self, reward: float) -> None:
        for transition in self._pending_transitions:
            transition["reward"] = float(reward)

    def _is_valid_plan(self, scene, deployment_plan: DeploymentPlan) -> bool:
        node_counts = Counter(node_id for node_ids in deployment_plan.placements.values() for node_id in node_ids)
        capacities = {node.node_id: node.max_containers for node in scene.edge_nodes}
        if any(node_counts[node_id] > capacities.get(node_id, 0) for node_id in node_counts):
            return False
        return all(deployment_plan.placements.get(service.service_id) for service in scene.services)

    def _update_network(self) -> float:
        self._require_dependencies()
        if len(self.buffer) < self.config.batch_size:
            return 0.0
        batch_indices = self._replay_rng.choice(len(self.buffer), self.config.batch_size, replace=False)
        batch = [self.buffer[idx] for idx in batch_indices]
        self.optimizer.zero_grad()
        losses = []
        for transition in batch:
            node_x = torch.as_tensor(transition["node_features"], dtype=torch.float32, device=self._device())
            service_context = torch.as_tensor(transition["service_context"], dtype=torch.float32, device=self._device())
            global_context = torch.as_tensor(transition["global_context"], dtype=torch.float32, device=self._device())
            valid_mask = torch.zeros(node_x.size(0), dtype=torch.float32, device=self._device())
            valid_mask[list(transition["valid_nodes"])] = 1.0
            q_values = self.node_network(node_x, service_context, global_context, valid_mask=valid_mask)
            selected_q = q_values[transition["action"]]
            reward = torch.tensor(float(transition["reward"]), dtype=torch.float32, device=self._device())
            if transition["done"]:
                target = reward
            else:
                next_node_x = torch.as_tensor(transition["next_node_features"], dtype=torch.float32, device=self._device())
                next_service_context = torch.as_tensor(transition["next_service_context"], dtype=torch.float32, device=self._device())
                next_global_context = torch.as_tensor(transition["next_global_context"], dtype=torch.float32, device=self._device())
                next_valid_mask = torch.zeros(next_node_x.size(0), dtype=torch.float32, device=self._device())
                next_valid_mask[list(transition["next_valid_nodes"])] = 1.0
                with torch.no_grad():
                    next_q = self.node_network(next_node_x, next_service_context, next_global_context, valid_mask=next_valid_mask)
                target = reward + self.config.gamma * torch.max(next_q)
            losses.append(F.smooth_l1_loss(selected_q, target))
        loss = torch.stack(losses).mean()
        loss.backward()
        self.optimizer.step()
        return float(loss.detach().cpu().item())

    def _clear_pending(self) -> None:
        self._pending_plan = None
        self._pending_scene = None
        self._pending_transitions = []
