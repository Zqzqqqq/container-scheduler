from __future__ import annotations

import copy
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ch3.algorithms.tsgatdql_reward import (
    RewardWeights,
    compute_episode_reward,
    compute_phase1_reward,
    compute_phase2_reward,
)
from ch3.algorithms.baselines import Chapter3GreedyPlacementAlgorithm
from ch3.objectives import build_interaction_matrix, collect_episode_metrics, summary_is_better
from ch3.train.seeding import seed_everything
from foundation.contracts.algorithm import DeploymentPlan
from foundation.scenes import SceneBuilder
from foundation.simulator import SimulationRunner

TORCH_AVAILABLE = False
IMPORT_ERROR: Exception | None = None
torch = None
nn = None
F = None
optim = None
GATConv = None
GCNConv = None
PHASE1_REDUCE_ACTION = 0
PHASE1_KEEP_ACTION = 1
PHASE1_ADD_ACTION = 2
PHASE1_STATE_DIM = 12
POLICY_SEED_PRIME = 7919

try:
    import os

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch_geometric.nn import GATConv, GCNConv

    TORCH_AVAILABLE = True
except Exception as exc:  # pragma: no cover - exercised via runtime preflight
    IMPORT_ERROR = exc


if TORCH_AVAILABLE:
    class ServiceGraphEncoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_heads: int):
            super().__init__()
            self.gat = GATConv(input_dim, hidden_dim, heads=num_heads, concat=True, dropout=0.1)
            self.proj = nn.Linear(hidden_dim * num_heads, output_dim)

        def forward(self, x, edge_index):
            encoded = F.elu(self.gat(x, edge_index))
            return self.proj(encoded)


    class NodeGraphEncoder(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
            super().__init__()
            self.gcn = GCNConv(input_dim, hidden_dim)
            self.proj = nn.Linear(hidden_dim, output_dim)

        def forward(self, x, edge_index, edge_weight=None):
            encoded = F.relu(self.gcn(x, edge_index, edge_weight))
            return self.proj(encoded)


    class CrossGraphAttention(nn.Module):
        def __init__(self, embed_dim: int):
            super().__init__()
            self.query = nn.Linear(embed_dim, embed_dim)
            self.key = nn.Linear(embed_dim, embed_dim)
            self.value = nn.Linear(embed_dim, embed_dim)
            self.scale = embed_dim ** -0.5 if embed_dim > 0 else 1.0

        def forward(self, service_embedding, node_embeddings):
            query = self.query(service_embedding).unsqueeze(0)
            keys = self.key(node_embeddings)
            values = self.value(node_embeddings)
            scores = torch.matmul(query, keys.T) * self.scale
            weights = torch.softmax(scores, dim=-1)
            context = torch.matmul(weights, values).squeeze(0)
            return context, weights.squeeze(0)


    class InstanceCountNetwork(nn.Module):
        def __init__(self, service_dim: int, node_dim: int, hidden_dim: int, embed_dim: int, num_heads: int, *, disable_dueling: bool = False):
            super().__init__()
            self.disable_dueling = disable_dueling
            self.service_encoder = ServiceGraphEncoder(service_dim, hidden_dim, embed_dim, num_heads)
            self.node_encoder = NodeGraphEncoder(node_dim, hidden_dim, embed_dim)
            self.cross_attention = CrossGraphAttention(embed_dim)
            self.phase1_state = nn.Sequential(nn.Linear(PHASE1_STATE_DIM, embed_dim), nn.ReLU())
            self.fusion = nn.Sequential(nn.Linear(embed_dim * 4, hidden_dim), nn.ReLU())
            if disable_dueling:
                self.q_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 3))
            else:
                self.value_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
                self.advantage_head = nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, 3),
                )

        def forward(
            self,
            service_x,
            service_edge_index,
            node_x,
            node_edge_index,
            node_edge_weight,
            service_idx: int,
            phase1_state,
            action_mask=None,
        ):
            service_emb = self.service_encoder(service_x, service_edge_index)
            node_emb = self.node_encoder(node_x, node_edge_index, node_edge_weight)
            service_feature = service_emb[service_idx]
            context, _ = self.cross_attention(service_feature, node_emb)
            state_feature = self.phase1_state(phase1_state)
            hidden = self.fusion(torch.cat([service_feature, context, service_emb.mean(dim=0), state_feature], dim=-1))
            if self.disable_dueling:
                q_values = self.q_head(hidden)
            else:
                value = self.value_head(hidden)
                advantage = self.advantage_head(hidden)
                q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)
            if action_mask is not None:
                q_values = q_values.masked_fill(action_mask == 0, -1e9)
            return q_values.squeeze(0)


    class NodeSelectionNetwork(nn.Module):
        def __init__(self, service_dim: int, node_dim: int, hidden_dim: int, embed_dim: int, num_heads: int, *, disable_dueling: bool = False):
            super().__init__()
            self.disable_dueling = disable_dueling
            self.service_encoder = ServiceGraphEncoder(service_dim, hidden_dim, embed_dim, num_heads)
            self.node_encoder = NodeGraphEncoder(node_dim, hidden_dim, embed_dim)
            self.cross_attention = CrossGraphAttention(embed_dim)
            self.instance_embed = nn.Linear(2, embed_dim)
            self.node_fusion = nn.Sequential(nn.Linear(embed_dim * 4, hidden_dim), nn.ReLU())
            if disable_dueling:
                self.q_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
            else:
                self.global_fusion = nn.Sequential(nn.Linear(embed_dim * 3, hidden_dim), nn.ReLU())
                self.value_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))
                self.advantage_head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

        def forward(
            self,
            service_x,
            service_edge_index,
            node_x,
            node_edge_index,
            node_edge_weight,
            service_idx: int,
            instance_idx: int,
            max_instances: int,
            valid_mask=None,
        ):
            service_emb = self.service_encoder(service_x, service_edge_index)
            node_emb = self.node_encoder(node_x, node_edge_index, node_edge_weight)
            service_feature = service_emb[service_idx]
            context, _ = self.cross_attention(service_feature, node_emb)
            instance_context = torch.tensor(
                [instance_idx / max(max_instances, 1), (instance_idx + 1) / max(max_instances, 1)],
                dtype=service_x.dtype,
                device=service_x.device,
            )
            instance_feature = self.instance_embed(instance_context)
            per_node_hidden = self.node_fusion(
                torch.cat(
                    [
                        service_feature.unsqueeze(0).expand(node_emb.size(0), -1),
                        context.unsqueeze(0).expand(node_emb.size(0), -1),
                        node_emb,
                        instance_feature.unsqueeze(0).expand(node_emb.size(0), -1),
                    ],
                    dim=-1,
                )
            )
            if self.disable_dueling:
                q_values = self.q_head(per_node_hidden).squeeze(-1)
            else:
                global_hidden = self.global_fusion(torch.cat([service_feature, context, instance_feature], dim=-1))
                value = self.value_head(global_hidden).squeeze(-1)
                advantage = self.advantage_head(per_node_hidden).squeeze(-1)
                q_values = value + advantage - advantage.mean(dim=-1)
            if valid_mask is not None:
                q_values = q_values.masked_fill(valid_mask == 0, -1e9)
            return q_values


class Chapter3TSGATDQLPlacementAlgorithm:
    algorithm_version = "ts_gat_dql_v3"

    def __init__(self, *, config, model_path: str | Path | None = None, name: str = "ts_gat_dql"):
        self.name = name
        self.config = config
        self.model_path = Path(model_path) if model_path is not None else None
        self.training_mode = False
        self.current_episode_seed: int | None = None
        self.current_episode_index = 0
        self.instance_network = None
        self.node_network = None
        self.instance_target_network = None
        self.node_target_network = None
        self.instance_optimizer = None
        self.node_optimizer = None
        self.instance_buffer = deque(maxlen=self.config.replay_capacity)
        self.node_buffer = deque(maxlen=self.config.replay_capacity)
        self.model_loaded = False
        self.epsilon = self.config.epsilon_start
        self.best_eval_runtime_objective = float("inf")
        self.best_eval_summary: dict[str, Any] | None = None
        self.last_training_summary: dict[str, Any] | None = None
        self.last_eval_summary: dict[str, Any] | None = None
        self._latency_reference_cache: dict[str, float] = {}
        self._pending_plan: DeploymentPlan | None = None
        self._pending_scene = None
        self._pending_phase1: list[dict[str, Any]] = []
        self._pending_phase2: list[dict[str, Any]] = []
        self._pending_phase1_stats: dict[str, Any] = {}
        self._replay_rng = np.random.default_rng(self.config.seed + 10_000)
        self._exploration_rng = np.random.default_rng(self.config.seed + 20_000)

    def prepare_episode(self, *, scene_seed: int, training: bool, episode_index: int = 0) -> None:
        self.training_mode = training
        self.current_episode_seed = int(scene_seed)
        self.current_episode_index = int(episode_index)
        seed_everything(int(scene_seed))
        policy_seed = int(self.config.seed) + int(scene_seed) + int(episode_index) * POLICY_SEED_PRIME + 20_000
        self._exploration_rng = np.random.default_rng(policy_seed)

    def save_checkpoint(self, path: str | Path) -> Path:
        self._require_dependencies()
        self._ensure_networks()
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "algorithm_version": self.algorithm_version,
                "config": asdict(self.config),
                "instance_network": self.instance_network.state_dict(),
                "node_network": self.node_network.state_dict(),
                "instance_target_network": self.instance_target_network.state_dict(),
                "node_target_network": self.node_target_network.state_dict(),
                "instance_optimizer": self.instance_optimizer.state_dict(),
                "node_optimizer": self.node_optimizer.state_dict(),
                "epsilon": self.epsilon,
                "best_eval_runtime_objective": self.best_eval_runtime_objective,
                "best_eval_summary": self.best_eval_summary,
            },
            checkpoint_path,
        )
        return checkpoint_path

    def load_checkpoint(self, path: str | Path) -> None:
        self._require_dependencies()
        self._ensure_networks()
        checkpoint = torch.load(Path(path), map_location=self._device(), weights_only=False)
        checkpoint_config = checkpoint.get("config", {})
        runtime_fixed = self.config.fixed_instance_count_ablation
        if "fixed_instance_count_ablation" in checkpoint_config and not runtime_fixed:
            object.__setattr__(
                self.config,
                "fixed_instance_count_ablation",
                bool(checkpoint_config["fixed_instance_count_ablation"]),
            )
        checkpoint_version = checkpoint.get("algorithm_version")
        if checkpoint_version != self.algorithm_version:
            raise ValueError(
                f"Incompatible TS-GAT-DQL checkpoint version: expected {self.algorithm_version}, got {checkpoint_version}"
            )
        skip_instance_load = bool(checkpoint_config.get("fixed_instance_count_ablation", False))
        if not skip_instance_load:
            self.instance_network.load_state_dict(checkpoint["instance_network"])
            self.instance_target_network.load_state_dict(checkpoint["instance_target_network"])
            self.instance_optimizer.load_state_dict(checkpoint["instance_optimizer"])
        self.node_network.load_state_dict(checkpoint["node_network"])
        self.node_target_network.load_state_dict(checkpoint["node_target_network"])
        self.node_optimizer.load_state_dict(checkpoint["node_optimizer"])
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
        self.best_eval_runtime_objective = float(
            checkpoint.get("best_eval_runtime_objective", self.best_eval_runtime_objective)
        )
        self.best_eval_summary = checkpoint.get("best_eval_summary")
        self.model_loaded = True

    def _resolve_reward_terms(
        self,
        *,
        scene,
        avg_response_time_ms: float,
        success_rate: float,
        image_pull_cost: float,
        resource_cost: float,
        load_std: float,
    ) -> dict[str, float]:
        latency_reference_ms = self._resolve_latency_reference_ms(scene) * float(self.config.latency_reference_ratio)
        if not self.config.disable_unified_reward:
            return compute_episode_reward(
                avg_response_time_ms=avg_response_time_ms,
                success_rate=success_rate,
                image_pull_cost=image_pull_cost,
                resource_cost=resource_cost,
                load_std=load_std,
                weights=self.config.reward_weights,
                success_threshold=self.config.success_threshold,
                response_time_threshold_ms=latency_reference_ms,
            )

        weights = self.config.reward_weights
        latency_term = max(avg_response_time_ms, 0.0) / max(latency_reference_ms, 1e-8)
        image_term = max(image_pull_cost, 0.0) / 1000.0
        resource_term = max(resource_cost, 0.0) / 250.0
        balance_term = max(load_std, 0.0) / 2.0
        success_gap = max(0.0, float(self.config.success_threshold) - float(success_rate))
        latency_gap = max(0.0, float(avg_response_time_ms) - float(latency_reference_ms))
        qos_penalty = 0.0
        success_sla_feasible = 1.0 if success_gap == 0.0 and latency_gap == 0.0 else 0.0
        if success_gap > 0.0:
            qos_penalty += weights.qos_violation_weight * success_gap / max(1.0 - self.config.success_threshold, 1e-8)
        if latency_gap > 0.0:
            qos_penalty += weights.latency_violation_weight * (latency_gap / max(float(latency_reference_ms), 1e-8))
        secondary_objective_score = (
            weights.latency_cost_weight * latency_term
            + weights.image_cost_weight * image_term
            + weights.resource_cost_weight * resource_term
        )
        raw_reward = -(
            weights.image_cost_weight * image_term
            + weights.resource_cost_weight * resource_term
            + weights.balance_weight * balance_term
            + qos_penalty
        )
        reward = self._clip_reward(raw_reward)
        return {
            "latency_term": latency_term,
            "image_term": image_term,
            "resource_term": resource_term,
            "balance_term": balance_term,
            "success_gap": success_gap,
            "latency_gap": latency_gap,
            "latency_violation_rate": latency_gap / max(float(latency_reference_ms), 1e-8),
            "latency_reference_ms": float(latency_reference_ms),
            "latency_ratio": latency_term,
            "success_sla_feasible": success_sla_feasible,
            "qos_penalty": qos_penalty,
            "secondary_objective_score": secondary_objective_score,
            "raw_reward": raw_reward,
            "reward": reward,
        }

    def _resolve_latency_reference_ms(self, scene) -> float:
        scene_fingerprint = scene.fingerprint()
        if scene_fingerprint not in self._latency_reference_cache:
            self._latency_reference_cache[scene_fingerprint] = self._compute_latency_reference_ms(scene)
        return self._latency_reference_cache[scene_fingerprint]

    def _compute_latency_reference_ms(self, scene) -> float:
        baseline_scene = SceneBuilder(scene.spec.dataset_root).build(scene.spec)
        baseline_algorithm = Chapter3GreedyPlacementAlgorithm(max_instances_per_service=self.config.max_instances)
        baseline_metrics = SimulationRunner().run(baseline_scene, baseline_algorithm)
        return max(float(baseline_metrics.avg_response_time_ms), 1.0)

    def record_eval_summary(self, summary: dict[str, Any]) -> None:
        self.last_eval_summary = summary
        if summary_is_better(summary, self.best_eval_summary):
            self.best_eval_summary = dict(summary)
            self.best_eval_runtime_objective = float(summary.get("runtime_objective", self.best_eval_runtime_objective))

    def _clip_reward(self, value: float) -> float:
        return max(self.config.reward_weights.reward_clip_min, min(self.config.reward_weights.reward_clip_max, float(value)))

    def _compute_td_target(self, *, reward: float, next_q_values_target, next_q_values_online=None, done: bool) -> float:
        if done:
            return float(reward)
        if next_q_values_online is not None:
            best_action = int(next_q_values_online.argmax().item())
            next_value = float(next_q_values_target[best_action].item())
        else:
            next_value = float(next_q_values_target.max().item())
        return float(reward) + float(self.config.gamma) * next_value

    def _phase1_loss(self, *, selected_q, target_value: float) -> Any:
        return F.smooth_l1_loss(
            selected_q,
            torch.tensor(float(target_value), dtype=selected_q.dtype, device=selected_q.device),
        )

    def _require_dependencies(self) -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError(f"TS-GAT-DQL requires torch and torch_geometric: {IMPORT_ERROR}")

    def _ensure_networks(self) -> None:
        if self.instance_network is not None:
            return
        service_dim = 13
        node_dim = 18
        device = self._device()
        dueling_off = getattr(self.config, "disable_dueling", False)
        self.instance_network = InstanceCountNetwork(
            service_dim=service_dim,
            node_dim=node_dim,
            hidden_dim=self.config.hidden_dim,
            embed_dim=self.config.embed_dim,
            num_heads=self.config.num_heads,
            disable_dueling=dueling_off,
        ).to(device)
        self.node_network = NodeSelectionNetwork(
            service_dim=service_dim,
            node_dim=node_dim,
            hidden_dim=self.config.hidden_dim,
            embed_dim=self.config.embed_dim,
            num_heads=self.config.num_heads,
            disable_dueling=dueling_off,
        ).to(device)
        self.instance_target_network = copy.deepcopy(self.instance_network).to(device)
        self.node_target_network = copy.deepcopy(self.node_network).to(device)
        self.instance_optimizer = optim.Adam(self.instance_network.parameters(), lr=self.config.learning_rate)
        self.node_optimizer = optim.Adam(self.node_network.parameters(), lr=self.config.learning_rate)
        self._sync_target_networks(force=True)

    def _sync_target_networks(self, *, force: bool = False, tau: float = 0.005) -> None:
        if not force and (self.instance_target_network is None or self.node_target_network is None):
            return
        if force:
            self.instance_target_network.load_state_dict(self.instance_network.state_dict())
            self.node_target_network.load_state_dict(self.node_network.state_dict())
        else:
            for tp, op in zip(self.instance_target_network.parameters(), self.instance_network.parameters()):
                tp.data.copy_(tau * op.data + (1.0 - tau) * tp.data)
            for tp, op in zip(self.node_target_network.parameters(), self.node_network.parameters()):
                tp.data.copy_(tau * op.data + (1.0 - tau) * tp.data)

    def _device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _empty_resource_loads(scene) -> dict[int, dict[str, float]]:
        return {
            node.node_id: {"cpu": 0.0, "memory": 0.0, "storage": 0.0}
            for node in scene.edge_nodes
        }

    @staticmethod
    def _node_index(scene, node_id: int) -> int:
        return next(index for index, node in enumerate(scene.edge_nodes) if node.node_id == node_id)

    def _users_by_service(self, scene) -> dict[str, list]:
        job_types = {job.job_type_id: job for job in scene.job_types}
        service_users: dict[str, list] = {service.service_id: [] for service in scene.services}
        for user in scene.users:
            job = job_types[user.job_type_id]
            seen = set()
            for task in job.tasks:
                if task.service_id in seen:
                    continue
                seen.add(task.service_id)
                service_users.setdefault(task.service_id, []).append(user)
        return service_users

    def _service_depth_ratios(self, scene) -> dict[str, float]:
        parents: dict[str, set[str]] = {service.service_id: set() for service in scene.services}
        for job in scene.job_types:
            for task in job.tasks:
                for predecessor_id in task.predecessors:
                    parents[task.service_id].add(job.task_by_id(predecessor_id).service_id)

        depths: dict[str, int] = {}

        def depth(service_id: str) -> int:
            if service_id in depths:
                return depths[service_id]
            predecessors = tuple(parents.get(service_id, ()))
            if not predecessors:
                depths[service_id] = 0
            else:
                depths[service_id] = 1 + max(depth(parent_id) for parent_id in predecessors)
            return depths[service_id]

        for service in scene.services:
            depth(service.service_id)
        max_depth = max(depths.values(), default=0) or 1
        return {service_id: value / max_depth for service_id, value in depths.items()}

    def _service_job_type_coverage(self, scene) -> dict[str, float]:
        total_job_types = max(len(scene.job_types), 1)
        coverage = {service.service_id: 0 for service in scene.services}
        for job in scene.job_types:
            services_in_job = {task.service_id for task in job.tasks}
            for service_id in services_in_job:
                if service_id in coverage:
                    coverage[service_id] += 1
        return {service_id: count / total_job_types for service_id, count in coverage.items()}

    def _service_alpha(self, scene, service_id: str) -> float:
        alphas = [task.alpha for job in scene.job_types for task in job.tasks if task.service_id == service_id]
        return float(sum(alphas) / len(alphas)) if alphas else 1.0

    def _build_service_graph(
        self,
        scene,
        placements,
        interaction_matrix,
        service_ids,
        service_index,
        users_by_service,
        service_depth_ratios,
        coverage_ratios,
    ):
        max_total_calls = max(service.total_calls for service in scene.services) or 1
        max_cpu = max(service.cpu_units for service in scene.services) or 1
        max_memory = max(service.memory_mb for service in scene.services) or 1
        max_storage = max(service.storage_mb for service in scene.services) or 1
        max_image_mb = max(
            (sum(layer.size_bytes for layer in service.image_layers) / (1024 * 1024) for service in scene.services),
            default=1.0,
        ) or 1.0
        layer_usage_counts = Counter(
            layer.layer_id
            for service in scene.services
            for layer in service.image_layers
        )
        service_features = []
        for service in scene.services:
            idx = service_index[service.service_id]
            image_mb = sum(layer.size_bytes for layer in service.image_layers) / (1024 * 1024)
            users = users_by_service.get(service.service_id, [])
            deployed = placements.get(service.service_id, ())
            predicted_request_ratio = min(
                (len(users) * max(service.total_calls, 1)) / max(len(scene.users) * max_total_calls, 1),
                1.0,
            )
            shared_overlap = 0.0
            if not self.config.disable_layer_features:
                shared_overlap = sum(1 for layer in service.image_layers if layer_usage_counts[layer.layer_id] > 1) / max(
                    len(service.image_layers),
                    1,
                )
            colocated_neighbors = 0
            total_neighbors = 0
            for job in scene.job_types:
                service_ids_in_job = {task.service_id for task in job.tasks}
                if service.service_id not in service_ids_in_job:
                    continue
                for other_service_id in service_ids_in_job:
                    if other_service_id == service.service_id:
                        continue
                    total_neighbors += 1
                    if other_service_id in placements and deployed and set(placements[other_service_id]) & set(deployed):
                        colocated_neighbors += 1
            collocation_gain = colocated_neighbors / max(total_neighbors, 1)
            service_features.append(
                [
                    service.cpu_units / max_cpu,
                    service.memory_mb / max_memory,
                    service.storage_mb / max_storage,
                    min(image_mb / max_image_mb, 1.0),
                    min(service.total_calls / max_total_calls, 1.0),
                    float((interaction_matrix[idx] > 0).sum()) / max(len(service_ids) - 1, 1),
                    float((interaction_matrix[:, idx] > 0).sum()) / max(len(service_ids) - 1, 1),
                    predicted_request_ratio,
                    len(deployed) / max(self.config.max_instances, 1),
                    1.0 if deployed else 0.0,
                    shared_overlap,
                    collocation_gain + service_depth_ratios.get(service.service_id, 0.0) * 0.5,
                    coverage_ratios.get(service.service_id, 0.0),
                ]
            )
        edge_index = np.argwhere(interaction_matrix > 0).T
        if edge_index.size == 0:
            edge_index = np.array([[idx, idx] for idx in range(len(scene.services))], dtype=np.int64).T
        return np.asarray(service_features, dtype=np.float32), edge_index.astype(np.int64)

    def _build_node_graph(
        self,
        scene,
        node_loads,
        resource_loads,
        planned_cache_layers,
        planned_cache_bytes,
        node_user_counts,
    ):
        max_degree = max((len(scene.topology.neighbors(node.node_id)) for node in scene.edge_nodes), default=1)
        max_frequency = max(node.frequency_hz for node in scene.edge_nodes) or 1
        max_hosts = max(node.max_containers for node in scene.edge_nodes) or 1
        max_cpu = max((max(getattr(node, "cpu_capacity_units", 0), 1) for node in scene.edge_nodes), default=1)
        max_memory = max((max(getattr(node, "memory_capacity_mb", 0), 1) for node in scene.edge_nodes), default=1)
        max_storage = max((max(getattr(node, "storage_capacity_mb", 0), 1) for node in scene.edge_nodes), default=1)
        shared_layers = {
            layer.layer_id
            for service in scene.services
            for layer in service.image_layers
            if sum(1 for other_service in scene.services if any(other_layer.layer_id == layer.layer_id for other_layer in other_service.image_layers)) > 1
        }
        node_index = {node.node_id: idx for idx, node in enumerate(scene.edge_nodes)}
        node_features = []
        edge_index = []
        edge_weight = []
        raw_weights = []
        for node in scene.edge_nodes:
            cpu_limit = max(float(getattr(node, "cpu_capacity_units", 0)), 1.0)
            memory_limit = max(float(getattr(node, "memory_capacity_mb", 0)), 1.0)
            storage_limit = max(float(getattr(node, "storage_capacity_mb", 0)), 1.0)
            cache_limit = max(float(getattr(node, "cache_capacity_bytes", 0)), 1.0)
            cpu_load_ratio = resource_loads[node.node_id]["cpu"] / cpu_limit
            memory_load_ratio = resource_loads[node.node_id]["memory"] / memory_limit
            storage_load_ratio = resource_loads[node.node_id]["storage"] / storage_limit
            cache_ratio = planned_cache_bytes[node.node_id] / cache_limit
            remaining_cache_ratio = max(cache_limit - planned_cache_bytes[node.node_id], 0.0) / cache_limit
            cached_shared_ratio = len(shared_layers & planned_cache_layers[node.node_id]) / max(len(shared_layers), 1)
            if self.config.disable_layer_features:
                cache_ratio = 0.0
                remaining_cache_ratio = 0.0
                cached_shared_ratio = 0.0
            local_congestion_pressure = min(
                0.4 * (node_loads[node.node_id] / max(node.max_containers, 1))
                + 0.3 * cpu_load_ratio
                + 0.3 * (node_user_counts.get(node.node_id, 0) / max(len(scene.users), 1)),
                1.0,
            )
            node_features.append(
                [
                    node.max_containers / max_hosts,
                    float(getattr(node, "cpu_capacity_units", 0)) / max_cpu,
                    float(getattr(node, "memory_capacity_mb", 0)) / max_memory,
                    float(getattr(node, "storage_capacity_mb", 0)) / max_storage,
                    node_loads[node.node_id] / max(node.max_containers, 1),
                    cpu_load_ratio,
                    memory_load_ratio,
                    storage_load_ratio,
                    node_user_counts.get(node.node_id, 0) / max(len(scene.users), 1),
                    cache_ratio,
                    remaining_cache_ratio,
                    cached_shared_ratio,
                    len(scene.topology.neighbors(node.node_id)) / max(max_degree, 1),
                    node.frequency_hz / max_frequency,
                    max(node.max_containers - node_loads[node.node_id], 0) / max(node.max_containers, 1),
                    max(cpu_limit - resource_loads[node.node_id]["cpu"], 0.0) / cpu_limit,
                    max(memory_limit - resource_loads[node.node_id]["memory"], 0.0) / memory_limit,
                    local_congestion_pressure,
                ]
            )
            for neighbor_id in scene.topology.neighbors(node.node_id):
                edge_index.append((node_index[node.node_id], node_index[neighbor_id]))
                weight = 1.0 / max(scene.topology.link_delay_ms(node.node_id, neighbor_id), 1e-6)
                raw_weights.append(weight)
                edge_weight.append(weight)
        if not edge_index:
            edge_index = [(idx, idx) for idx in range(len(scene.edge_nodes))]
            edge_weight = [1.0 for _ in scene.edge_nodes]
        max_weight = max(raw_weights, default=1.0) or 1.0
        return (
            np.asarray(node_features, dtype=np.float32),
            np.asarray(edge_index, dtype=np.int64).T,
            np.asarray([weight / max_weight for weight in edge_weight], dtype=np.float32),
        )

    def _heuristic_demand(self, scene, service, users):
        if not users:
            return 1
        avg_interval = sum(user.interval_ms for user in users) / max(len(users), 1)
        avg_alpha = self._service_alpha(scene, service.service_id)
        arrival_rate = len(users) / max(avg_interval, 1.0)
        processing_ms = 8.0 + service.cpu_units * 4.0 * avg_alpha
        service_rate = 1.0 / max(processing_ms, 1.0)
        demand = int(np.ceil(arrival_rate / max(service_rate * 0.75, 1e-9)))
        lower_bound, upper_bound = self._service_instance_bounds(scene, service)
        return max(lower_bound, min(upper_bound, demand))

    def _service_instance_bounds(self, scene, service) -> tuple[int, int]:
        feasible_nodes = sum(
            1
            for node in scene.edge_nodes
            if self._node_can_host(
                node=node,
                service=service,
                node_loads={node.node_id: 0},
                resource_loads={node.node_id: {"cpu": 0.0, "memory": 0.0, "storage": 0.0}},
            )
        )
        return 1, max(1, min(self.config.max_instances, feasible_nodes))

    def _instance_action_mask(self, lower_bound: int, upper_bound: int) -> np.ndarray:
        mask = np.zeros(self.config.max_instances, dtype=np.float32)
        mask[max(lower_bound - 1, 0) : max(upper_bound, 1)] = 1.0
        if mask.sum() == 0:
            mask[0] = 1.0
        return mask

    @staticmethod
    def _phase1_action_mask(*, can_reduce: bool, can_add: bool) -> np.ndarray:
        return np.asarray(
            [1.0 if can_reduce else 0.0, 1.0, 1.0 if can_add else 0.0],
            dtype=np.float32,
        )

    def _node_can_host(self, *, node, service, node_loads, resource_loads) -> bool:
        node_load = node_loads.get(node.node_id, 0)
        if node_load + 1 > node.max_containers:
            return False
        resource_load = resource_loads.get(node.node_id, {"cpu": 0.0, "memory": 0.0, "storage": 0.0})
        limits = {
            "cpu": float(getattr(node, "cpu_capacity_units", 0)),
            "memory": float(getattr(node, "memory_capacity_mb", 0)),
            "storage": float(getattr(node, "storage_capacity_mb", 0)),
        }
        requirements = {
            "cpu": float(service.cpu_units),
            "memory": float(service.memory_mb),
            "storage": float(service.storage_mb),
        }
        return all(limits[key] <= 0.0 or resource_load[key] + requirements[key] <= limits[key] for key in limits)

    def _feasible_node_ids(self, scene, service, node_loads, resource_loads) -> list[int]:
        return [
            node.node_id
            for node in scene.edge_nodes
            if self._node_can_host(node=node, service=service, node_loads=node_loads, resource_loads=resource_loads)
        ]

    def _fallback_node_ids(self, scene, service, users, node_loads, resource_loads) -> list[int]:
        user_nodes = [user.closest_node_id for user in users] or [node.node_id for node in scene.edge_nodes]
        ranked = []
        for node in scene.edge_nodes:
            resource_load = resource_loads[node.node_id]
            cpu_limit = max(float(getattr(node, "cpu_capacity_units", 0)), 1.0)
            memory_limit = max(float(getattr(node, "memory_capacity_mb", 0)), 1.0)
            storage_limit = max(float(getattr(node, "storage_capacity_mb", 0)), 1.0)
            overflow = 0.0
            overflow += max(node_loads[node.node_id] + 1 - node.max_containers, 0) / max(node.max_containers, 1)
            overflow += max(resource_load["cpu"] + service.cpu_units - cpu_limit, 0.0) / cpu_limit
            overflow += max(resource_load["memory"] + service.memory_mb - memory_limit, 0.0) / memory_limit
            overflow += max(resource_load["storage"] + service.storage_mb - storage_limit, 0.0) / storage_limit
            avg_delay_ms = sum(scene.topology.shortest_path_delay_ms(origin, node.node_id) for origin in user_nodes) / max(len(user_nodes), 1)
            ranked.append((overflow, avg_delay_ms, node.node_id))
        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        return [node_id for _, _, node_id in ranked]

    def _apply_placement(self, service, node_id, node_loads, resource_loads, planned_cache_layers, planned_cache_bytes) -> None:
        node_loads[node_id] += 1
        resource_loads[node_id]["cpu"] += float(service.cpu_units)
        resource_loads[node_id]["memory"] += float(service.memory_mb)
        resource_loads[node_id]["storage"] += float(service.storage_mb)
        new_bytes = 0
        for layer in service.image_layers:
            if layer.layer_id in planned_cache_layers[node_id]:
                continue
            planned_cache_layers[node_id].add(layer.layer_id)
            new_bytes += int(layer.size_bytes)
        planned_cache_bytes[node_id] += new_bytes

    def _service_utilization(self, scene, service, users, *, instances: int) -> tuple[float, float]:
        if not users:
            return 0.0, 0.0
        avg_interval = sum(user.interval_ms for user in users) / max(len(users), 1)
        avg_alpha = self._service_alpha(scene, service.service_id)
        arrival_rate = len(users) / max(avg_interval, 1.0)
        processing_ms = 8.0 + service.cpu_units * 4.0 * avg_alpha
        service_rate = 1.0 / max(processing_ms, 1.0)
        total_service_rate = max(service_rate * max(instances, 1), 1e-9)
        return arrival_rate, arrival_rate / total_service_rate

    def _phase1_candidate_summary(
        self,
        scene,
        service,
        *,
        feasible_nodes: list[int],
        users,
        planned_cache_layers,
        max_path_delay: float,
    ) -> dict[str, float]:
        if not feasible_nodes:
            return {
                "feasible_ratio": 0.0,
                "image_cost_delta": 1.0,
                "resource_cost_delta": 1.0,
                "latency_proxy": 1.0,
                "cache_reuse_ratio": 0.0,
                "remaining_cache_ratio": 0.0,
                "collocation_gain": 0.0,
                "shared_layer_overlap": 0.0,
                "best_node_id": -1.0,
            }
        total_nodes = max(len(scene.edge_nodes), 1)
        max_cpu = max(service_item.cpu_units for service_item in scene.services) or 1
        max_memory = max(service_item.memory_mb for service_item in scene.services) or 1
        max_storage = max(service_item.storage_mb for service_item in scene.services) or 1
        service_layers = {layer.layer_id for layer in service.image_layers}
        shared_layers = {
            layer_id
            for other_service in scene.services
            if other_service.service_id != service.service_id
            for layer_id in {layer.layer_id for layer in other_service.image_layers}
        }
        user_nodes = [user.closest_node_id for user in users] or feasible_nodes
        resource_cost_delta = (
            float(service.cpu_units) / max_cpu
            + float(service.memory_mb) / max_memory
            + float(service.storage_mb) / max_storage
        ) / 3.0
        ranked: list[tuple[float, dict[str, float]]] = []
        for node_id in feasible_nodes:
            cached_layers = planned_cache_layers[node_id]
            cache_reuse_ratio = len(service_layers & cached_layers) / max(len(service_layers), 1)
            shared_layer_overlap = len(service_layers & shared_layers) / max(len(service_layers), 1)
            image_cost_delta = 1.0 - cache_reuse_ratio
            avg_delay_ms = sum(scene.topology.shortest_path_delay_ms(origin, node_id) for origin in user_nodes) / max(len(user_nodes), 1)
            latency_proxy = avg_delay_ms / max(max_path_delay, 1.0)
            node = next(candidate for candidate in scene.edge_nodes if candidate.node_id == node_id)
            cache_limit = max(float(getattr(node, "cache_capacity_bytes", 0)), 1.0)
            remaining_cache_ratio = max(cache_limit - sum(layer.size_bytes for layer in service.image_layers), 0.0) / cache_limit
            colocated_services = 0
            for other_service in scene.services:
                if other_service.service_id == service.service_id:
                    continue
                if layer_overlap := len(service_layers & {layer.layer_id for layer in other_service.image_layers}):
                    colocated_services += layer_overlap
            collocation_gain = colocated_services / max(len(scene.services) - 1, 1) / max(len(service_layers), 1)
            if self.config.disable_layer_features:
                cache_reuse_ratio = 0.0
                shared_layer_overlap = 0.0
                remaining_cache_ratio = 0.0
            score = image_cost_delta + resource_cost_delta + latency_proxy - 0.3 * shared_layer_overlap - 0.2 * remaining_cache_ratio
            ranked.append(
                (
                    score,
                    {
                        "feasible_ratio": len(feasible_nodes) / total_nodes,
                        "image_cost_delta": image_cost_delta,
                        "resource_cost_delta": resource_cost_delta,
                        "latency_proxy": latency_proxy,
                        "cache_reuse_ratio": cache_reuse_ratio,
                        "remaining_cache_ratio": remaining_cache_ratio,
                        "collocation_gain": collocation_gain,
                        "shared_layer_overlap": shared_layer_overlap,
                        "best_node_id": float(node_id),
                    },
                )
            )
        ranked.sort(key=lambda item: item[0])
        return ranked[0][1]

    def _build_phase1_state(
        self,
        scene,
        service,
        *,
        users,
        current_instances: int,
        upper_bound: int,
        feasible_nodes: list[int],
        planned_cache_layers,
        max_path_delay: float,
    ) -> tuple[np.ndarray, dict[str, float]]:
        heuristic_demand = self._heuristic_demand(scene, service, users)
        arrival_rate, utilization_before = self._service_utilization(scene, service, users, instances=current_instances)
        _, utilization_after = self._service_utilization(scene, service, users, instances=current_instances + 1)
        queue_pressure = float(np.tanh(utilization_before / 2.0))
        candidate = self._phase1_candidate_summary(
            scene,
            service,
            feasible_nodes=feasible_nodes,
            users=users,
            planned_cache_layers=planned_cache_layers,
            max_path_delay=max_path_delay,
        )
        heuristic_demand_norm = float(np.tanh(heuristic_demand / max(self.config.max_instances, 1)))
        phase1_state = np.asarray(
            [
                current_instances / max(self.config.max_instances, 1),
                max(upper_bound - current_instances, 0) / max(self.config.max_instances, 1),
                queue_pressure,
                candidate["feasible_ratio"],
                candidate["image_cost_delta"],
                candidate["resource_cost_delta"],
                candidate["latency_proxy"],
                heuristic_demand_norm,
                candidate["cache_reuse_ratio"],
                candidate["remaining_cache_ratio"],
                candidate["collocation_gain"],
                candidate["shared_layer_overlap"],
            ],
            dtype=np.float32,
        )
        phase1_summary = {
            "queue_pressure": queue_pressure,
            "arrival_rate": arrival_rate,
            "utilization_before": utilization_before,
            "utilization_after": utilization_after,
            "image_cost_delta": candidate["image_cost_delta"],
            "resource_cost_delta": candidate["resource_cost_delta"],
            "latency_proxy": candidate["latency_proxy"],
            "cache_reuse_ratio": candidate["cache_reuse_ratio"],
            "heuristic_demand": float(heuristic_demand),
            "best_node_id": candidate["best_node_id"],
        }
        return phase1_state, phase1_summary

    @staticmethod
    def _phase1_service_graph(service_graph, service_idx: int, current_instances: int, max_instances: int):
        service_features = np.array(service_graph[0], copy=True)
        service_features[service_idx, 8] = current_instances / max(max_instances, 1)
        service_features[service_idx, 9] = 1.0 if current_instances > 0 else 0.0
        return service_features, np.array(service_graph[1], copy=True)

    def _select_phase1_action(self, service_graph, node_graph, *, service_idx: int, phase1_state: np.ndarray, action_mask: np.ndarray) -> int:
        service_x = torch.as_tensor(service_graph[0], dtype=torch.float32, device=self._device())
        service_ei = torch.as_tensor(service_graph[1], dtype=torch.long, device=self._device())
        node_x = torch.as_tensor(node_graph[0], dtype=torch.float32, device=self._device())
        node_ei = torch.as_tensor(node_graph[1], dtype=torch.long, device=self._device())
        node_ew = torch.as_tensor(node_graph[2], dtype=torch.float32, device=self._device())
        valid_indices = np.flatnonzero(action_mask > 0)
        if self.training_mode and self._exploration_rng.random() < self.epsilon:
            return int(valid_indices[int(self._exploration_rng.integers(0, len(valid_indices)))])
        self.instance_network.eval()
        with torch.no_grad():
            q_values = self.instance_network(
                service_x,
                service_ei,
                node_x,
                node_ei,
                node_ew,
                service_idx,
                torch.as_tensor(phase1_state, dtype=torch.float32, device=self._device()),
                action_mask=torch.as_tensor(action_mask, dtype=torch.float32, device=self._device()),
            )
        self.instance_network.train()
        return int(torch.argmax(q_values).item())

    def _resolve_incremental_instance_count(
        self,
        scene,
        service,
        *,
        service_graph,
        node_graph,
        users,
        node_loads,
        resource_loads,
        planned_cache_layers,
        planned_cache_bytes,
        max_path_delay: float,
        upper_bound: int,
        placements: dict[str, tuple[int, ...]] | None = None,
    ) -> tuple[int, list[dict[str, Any]], dict[str, float | int]]:
        service_idx = next(index for index, item in enumerate(scene.services) if item.service_id == service.service_id)
        heuristic = self._heuristic_demand(scene, service, users)
        current_instances = max(1, min(upper_bound, heuristic))

        feasible_nodes = self._feasible_node_ids(scene, service, node_loads, resource_loads)
        can_add = current_instances < upper_bound and bool(feasible_nodes)
        can_reduce = current_instances > 1

        service_graph_current = self._phase1_service_graph(service_graph, service_idx, current_instances, self.config.max_instances)

        phase1_state, phase1_summary = self._build_phase1_state(
            scene,
            service,
            users=users,
            current_instances=current_instances,
            upper_bound=upper_bound,
            feasible_nodes=feasible_nodes,
            planned_cache_layers={node_id: set(layer_ids) for node_id, layer_ids in planned_cache_layers.items()},
            max_path_delay=max_path_delay,
        )
        action_mask = self._phase1_action_mask(can_reduce=can_reduce, can_add=can_add)

        action = self._select_phase1_action(
            service_graph_current,
            node_graph,
            service_idx=service_idx,
            phase1_state=phase1_state,
            action_mask=action_mask,
        )

        if action == PHASE1_REDUCE_ACTION and can_reduce:
            current_instances = max(1, current_instances - 1)
        elif action == PHASE1_ADD_ACTION and can_add:
            current_instances = min(upper_bound, current_instances + 1)

        transition = {
            "service_graph": service_graph_current,
            "node_graph": node_graph,
            "service_idx": service_idx,
            "action": int(action),
            "action_mask": action_mask,
            "phase1_state": phase1_state,
            "queue_pressure": phase1_summary["queue_pressure"],
            "utilization_before": phase1_summary["utilization_before"],
            "utilization_after": phase1_summary["utilization_after"],
            "image_cost_delta": phase1_summary["image_cost_delta"],
            "resource_cost_delta": phase1_summary["resource_cost_delta"],
            "latency_proxy": phase1_summary["latency_proxy"],
            "cache_reuse_ratio": phase1_summary["cache_reuse_ratio"],
            "next_service_graph": service_graph_current,
            "next_node_graph": node_graph,
            "next_service_idx": service_idx,
            "next_phase1_state": phase1_state,
            "next_action_mask": action_mask,
            "done": True,
        }

        diagnostics = {
            "heuristic_demand": heuristic,
            "final_instances": current_instances,
            "action": int(action),
            "queue_pressure_mean": float(phase1_summary["queue_pressure"]),
            "avg_image_delta": float(phase1_summary["image_cost_delta"]),
            "avg_resource_delta": float(phase1_summary["resource_cost_delta"]),
        }
        return current_instances, [transition], diagnostics

    def _resolve_instance_count(
        self,
        scene,
        service,
        *,
        service_graph,
        node_graph,
        service_idx: int,
        heuristic_demand: int,
        action_mask: np.ndarray,
    ) -> int:
        if self.config.fixed_instance_count_ablation:
            valid_indices = np.flatnonzero(action_mask > 0)
            if len(valid_indices) == 0:
                return 1
            clipped = max(int(valid_indices[0]) + 1, min(int(heuristic_demand), int(valid_indices[-1]) + 1))
            return int(clipped)
        return 1

    def _select_node(self, scene, service_graph, node_graph, *, service_idx: int, instance_idx: int, candidate_nodes: list[int]) -> int:
        valid_mask = torch.zeros(len(scene.edge_nodes), dtype=torch.float32, device=self._device())
        for node_id in candidate_nodes:
            valid_mask[self._node_index(scene, node_id)] = 1.0
        service_x = torch.as_tensor(service_graph[0], dtype=torch.float32, device=self._device())
        service_ei = torch.as_tensor(service_graph[1], dtype=torch.long, device=self._device())
        node_x = torch.as_tensor(node_graph[0], dtype=torch.float32, device=self._device())
        node_ei = torch.as_tensor(node_graph[1], dtype=torch.long, device=self._device())
        node_ew = torch.as_tensor(node_graph[2], dtype=torch.float32, device=self._device())
        if self.training_mode and self._exploration_rng.random() < self.epsilon:
            return int(candidate_nodes[int(self._exploration_rng.integers(0, len(candidate_nodes)))])
        self.node_network.eval()
        with torch.no_grad():
            q_values = self.node_network(
                service_x,
                service_ei,
                node_x,
                node_ei,
                node_ew,
                service_idx,
                instance_idx,
                self.config.max_instances,
                valid_mask=valid_mask,
            )
        self.node_network.train()
        return scene.edge_nodes[int(torch.argmax(q_values).item())].node_id

    def _max_path_delay(self, scene) -> float:
        max_delay = 0.0
        for left in scene.edge_nodes:
            for right in scene.edge_nodes:
                if left.node_id == right.node_id:
                    continue
                delay_ms = scene.topology.shortest_path_delay_ms(left.node_id, right.node_id)
                if np.isfinite(delay_ms):
                    max_delay = max(max_delay, float(delay_ms))
        return max_delay or 1.0

    def _build_collaborative_prewarm_plan(
        self,
        scene,
        *,
        placements: dict[str, tuple[int, ...]],
        users_by_service,
        planned_cache_layers,
        planned_cache_bytes,
    ) -> dict[int, tuple[str, ...]]:
        layer_catalog = {
            layer.layer_id: layer
            for service in scene.services
            for layer in service.image_layers
        }
        services_by_layer: dict[str, set[str]] = {}
        for service in scene.services:
            for layer in service.image_layers:
                services_by_layer.setdefault(layer.layer_id, set()).add(service.service_id)

        local_cache_layers = {node_id: set(layer_ids) for node_id, layer_ids in planned_cache_layers.items()}
        local_cache_bytes = {node_id: int(size_bytes) for node_id, size_bytes in planned_cache_bytes.items()}
        prewarm_plan: dict[int, list[str]] = {}

        if self.config.disable_collaborative_prewarm:
            return {}

        for layer_id, service_ids_using_layer in sorted(services_by_layer.items()):
            if len(service_ids_using_layer) < 2:
                continue
            layer = layer_catalog[layer_id]
            shared_reuse = len(service_ids_using_layer) - 1
            host_nodes = {
                target_node_id
                for service_id in service_ids_using_layer
                for target_node_id in placements.get(service_id, tuple())
            }
            if not host_nodes:
                continue
            for node in scene.edge_nodes:
                if node.node_id not in host_nodes:
                    continue
                if layer_id in local_cache_layers[node.node_id]:
                    continue
                if local_cache_bytes[node.node_id] + layer.size_bytes > int(getattr(node, "cache_capacity_bytes", 0) or 0):
                    continue
                predicted_request = sum(
                    len(users_by_service.get(service_id, ())) * max(
                        next(service.total_calls for service in scene.services if service.service_id == service_id),
                        1,
                    )
                    for service_id in service_ids_using_layer
                )
                delay_saving = 0.0
                if host_nodes:
                    avg_delay_to_hosts = sum(
                        scene.topology.shortest_path_delay_ms(node.node_id, host_node_id)
                        for host_node_id in host_nodes
                        if host_node_id != node.node_id
                    ) / max(len(host_nodes), 1)
                    delay_saving = max(25.0 - avg_delay_to_hosts, 0.0)
                cached_shared_ratio = len(local_cache_layers[node.node_id] & set(services_by_layer.keys())) / max(
                    len(services_by_layer),
                    1,
                )
                score = predicted_request * shared_reuse * (1.0 + delay_saving / 25.0) * (1.0 - cached_shared_ratio)
                if score <= 0.0:
                    continue
                prewarm_plan.setdefault(node.node_id, [])
                prewarm_plan[node.node_id].append((score, layer_id))

        resolved: dict[int, tuple[str, ...]] = {}
        for node_id, scored_layers in prewarm_plan.items():
            scored_layers.sort(key=lambda item: (-item[0], item[1]))
            selected_layers: list[str] = []
            for _, layer_id in scored_layers:
                layer = layer_catalog[layer_id]
                if layer_id in local_cache_layers[node_id]:
                    continue
                if local_cache_bytes[node_id] + layer.size_bytes > next(
                    int(getattr(node, "cache_capacity_bytes", 0) or 0)
                    for node in scene.edge_nodes
                    if node.node_id == node_id
                ):
                    continue
                local_cache_layers[node_id].add(layer_id)
                local_cache_bytes[node_id] += layer.size_bytes
                selected_layers.append(layer_id)
            if selected_layers:
                resolved[node_id] = tuple(selected_layers)
        return resolved

    def plan(self, scene) -> DeploymentPlan:
        self._require_dependencies()
        self._ensure_networks()
        if self.current_episode_seed is None:
            self.prepare_episode(scene_seed=scene.spec.seed, training=False, episode_index=0)
        if self.model_path is not None and not self.model_loaded:
            self.load_checkpoint(self.model_path)

        interaction_matrix, service_ids = build_interaction_matrix(scene)
        service_index = {service_id: idx for idx, service_id in enumerate(service_ids)}
        service_depth_ratios = self._service_depth_ratios(scene)
        coverage_ratios = self._service_job_type_coverage(scene)
        users_by_service = self._users_by_service(scene)
        node_user_counts = Counter(user.closest_node_id for user in scene.users)
        node_loads = {node.node_id: 0 for node in scene.edge_nodes}
        resource_loads = self._empty_resource_loads(scene)
        planned_cache_layers = {node.node_id: set() for node in scene.edge_nodes}
        planned_cache_bytes = {node.node_id: 0 for node in scene.edge_nodes}
        placements: dict[str, tuple[int, ...]] = {}
        phase1_transitions: list[dict[str, Any]] = []
        phase2_transitions: list[dict[str, Any]] = []
        phase2_prev: dict[str, Any] | None = None
        max_path_delay = self._max_path_delay(scene)
        self._clear_pending()
        phase1_stats = {
            "instance_counts": [],
            "heuristic_demands": [],
            "actions": [],
            "image_deltas": [],
            "resource_deltas": [],
            "queue_pressures": [],
        }

        for service in scene.services:
            service_graph = self._build_service_graph(
                scene,
                placements,
                interaction_matrix,
                service_ids,
                service_index,
                users_by_service,
                service_depth_ratios,
                coverage_ratios,
            )
            node_graph = self._build_node_graph(
                scene,
                node_loads,
                resource_loads,
                planned_cache_layers,
                planned_cache_bytes,
                node_user_counts,
            )
            service_idx = service_index[service.service_id]
            lower_bound, upper_bound = self._service_instance_bounds(scene, service)
            action_mask = self._instance_action_mask(lower_bound, upper_bound)

            heuristic_demand = self._heuristic_demand(scene, service, users_by_service.get(service.service_id, []))
            if self.config.fixed_instance_count_ablation:
                instances = self._resolve_instance_count(
                    scene,
                    service,
                    service_graph=service_graph,
                    node_graph=node_graph,
                    service_idx=service_idx,
                    heuristic_demand=heuristic_demand,
                    action_mask=action_mask,
                )
            else:
                instances, service_phase1_transitions, service_phase1_diagnostics = self._resolve_incremental_instance_count(
                    scene,
                    service,
                    service_graph=service_graph,
                    node_graph=node_graph,
                    users=users_by_service.get(service.service_id, []),
                    node_loads=node_loads,
                    resource_loads=resource_loads,
                    planned_cache_layers=planned_cache_layers,
                    planned_cache_bytes=planned_cache_bytes,
                    max_path_delay=max_path_delay,
                    upper_bound=upper_bound,
                    placements=placements,
                )
                phase1_transitions.extend(service_phase1_transitions)
                phase1_stats["instance_counts"].append(instances)
                phase1_stats["heuristic_demands"].append(int(service_phase1_diagnostics["heuristic_demand"]))
                phase1_stats["actions"].append(int(service_phase1_diagnostics["action"]))
                phase1_stats["queue_pressures"].append(float(service_phase1_diagnostics["queue_pressure_mean"]))
                phase1_stats["image_deltas"].append(float(service_phase1_diagnostics["avg_image_delta"]))
                phase1_stats["resource_deltas"].append(float(service_phase1_diagnostics["avg_resource_delta"]))

            selected_nodes: list[int] = []
            for instance_idx in range(instances):
                node_graph = self._build_node_graph(
                    scene,
                    node_loads,
                    resource_loads,
                    planned_cache_layers,
                    planned_cache_bytes,
                    node_user_counts,
                )
                valid_nodes = self._feasible_node_ids(scene, service, node_loads, resource_loads)
                candidate_nodes = valid_nodes or self._fallback_node_ids(
                    scene,
                    service,
                    users_by_service.get(service.service_id, []),
                    node_loads,
                    resource_loads,
                )

                if phase2_prev is not None:
                    phase2_prev["next_service_graph"] = service_graph
                    phase2_prev["next_node_graph"] = node_graph
                    phase2_prev["next_service_idx"] = service_idx
                    phase2_prev["next_instance_idx"] = instance_idx
                    phase2_prev["next_valid_nodes"] = [self._node_index(scene, node_id) for node_id in candidate_nodes]
                    phase2_prev["done"] = False

                chosen_node_id = self._select_node(
                    scene,
                    service_graph,
                    node_graph,
                    service_idx=service_idx,
                    instance_idx=instance_idx,
                    candidate_nodes=candidate_nodes,
                )
                user_nodes = [user.closest_node_id for user in users_by_service.get(service.service_id, [])] or [chosen_node_id]
                avg_delay_ms = sum(scene.topology.shortest_path_delay_ms(origin, chosen_node_id) for origin in user_nodes) / max(len(user_nodes), 1)
                service_layers = {layer.layer_id for layer in service.image_layers}
                cached_layers = planned_cache_layers[chosen_node_id]
                phase2_transition = {
                    "service_graph": service_graph,
                    "node_graph": node_graph,
                    "service_idx": service_idx,
                    "instance_idx": instance_idx,
                    "action": self._node_index(scene, chosen_node_id),
                    "valid_nodes": [self._node_index(scene, node_id) for node_id in candidate_nodes],
                    "normalized_hops": avg_delay_ms / max(max_path_delay, 1.0),
                    "projected_load_ratio": (node_loads[chosen_node_id] + 1) / max(
                        next(node.max_containers for node in scene.edge_nodes if node.node_id == chosen_node_id),
                        1,
                    ),
                    "cache_hit_ratio": len(service_layers & cached_layers) / max(len(service_layers), 1),
                    "done": True,
                }
                phase2_transitions.append(phase2_transition)
                phase2_prev = phase2_transition
                selected_nodes.append(chosen_node_id)
                self._apply_placement(
                    service,
                    chosen_node_id,
                    node_loads,
                    resource_loads,
                    planned_cache_layers,
                    planned_cache_bytes,
                )

            placements[service.service_id] = tuple(selected_nodes)

        if phase2_prev is not None:
            phase2_prev["next_service_graph"] = phase2_prev["service_graph"]
            phase2_prev["next_node_graph"] = phase2_prev["node_graph"]
            phase2_prev["next_service_idx"] = phase2_prev["service_idx"]
            phase2_prev["next_instance_idx"] = phase2_prev["instance_idx"]
            phase2_prev["next_valid_nodes"] = phase2_prev["valid_nodes"]
            phase2_prev["done"] = True

        prewarm_layers = self._build_collaborative_prewarm_plan(
            scene,
            placements=placements,
            users_by_service=users_by_service,
            planned_cache_layers=planned_cache_layers,
            planned_cache_bytes=planned_cache_bytes,
        )
        plan = DeploymentPlan(
            placements=placements,
            prewarm_layers=prewarm_layers,
            metadata={
                "strategy": self.name,
                "scene_fingerprint": scene.fingerprint(),
                "scene_seed": scene.spec.seed,
                "algorithm_version": self.algorithm_version,
            },
        )
        self._pending_plan = plan
        self._pending_scene = scene
        self._pending_phase1 = phase1_transitions
        self._pending_phase2 = phase2_transitions
        self._pending_phase1_stats = phase1_stats
        return plan

    def on_episode_end(self, context, metrics) -> None:
        if not self.training_mode or self._pending_plan is None or self._pending_scene is None:
            self._clear_pending()
            return

        episode_metrics = collect_episode_metrics(
            scene=self._pending_scene,
            deployment_plan=self._pending_plan,
            runtime_metrics=metrics,
            episode=self.current_episode_index + 1,
            deployment_accounting=context.deployment_accounting,
        )
        reward_terms = self._resolve_reward_terms(
            scene=self._pending_scene,
            avg_response_time_ms=metrics.avg_response_time_ms,
            success_rate=metrics.success_rate,
            image_pull_cost=episode_metrics["image_pull_cost"],
            resource_cost=episode_metrics["resource_cost"],
            load_std=episode_metrics["load_std"],
        )

        for transition in self._pending_phase1:
            transition["reward"] = compute_phase1_reward(
                global_reward=reward_terms["reward"],
                action=int(transition["action"]),
                qos_feasible=bool(reward_terms["success_sla_feasible"]),
                queue_pressure=float(transition["queue_pressure"]),
                utilization_before=float(transition["utilization_before"]),
                utilization_after=float(transition["utilization_after"]),
                image_cost_delta=float(transition["image_cost_delta"]),
                resource_cost_delta=float(transition["resource_cost_delta"]),
                latency_proxy=float(transition["latency_proxy"]),
                cache_reuse_ratio=float(transition["cache_reuse_ratio"]),
                weights=self.config.reward_weights,
            )
            self.instance_buffer.append(transition)

        for transition in self._pending_phase2:
            transition["reward"] = compute_phase2_reward(
                global_reward=reward_terms["reward"],
                normalized_hops=transition["normalized_hops"],
                projected_load_ratio=transition["projected_load_ratio"],
                cache_hit_ratio=transition["cache_hit_ratio"],
                weights=self.config.reward_weights,
            )
            self.node_buffer.append(transition)

        warmup_active = (self.current_episode_index + 1) <= self.config.warmup_episodes
        if warmup_active:
            instance_loss = 0.0
            node_loss = 0.0
        else:
            updates_per_episode = 4
            inst_losses = []
            node_losses = []
            for _ in range(updates_per_episode):
                if not self.config.fixed_instance_count_ablation:
                    inst_losses.append(self._update_instance_network())
                node_losses.append(self._update_node_network())
            instance_loss = float(np.mean(inst_losses)) if inst_losses else 0.0
            node_loss = float(np.mean(node_losses)) if node_losses else 0.0
            self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)
            self._sync_target_networks(force=False)
        self.last_training_summary = {
            "scene_seed": self.current_episode_seed,
            "scene_fingerprint": self._pending_scene.fingerprint(),
            "episode_reward": reward_terms["reward"],
            "success_sla_feasible": reward_terms["success_sla_feasible"],
            "secondary_objective_score": reward_terms["secondary_objective_score"],
            "runtime_objective": episode_metrics["runtime_objective"],
            "success_rate": metrics.success_rate,
            "avg_response_time_ms": metrics.avg_response_time_ms,
            "image_pull_cost": episode_metrics["image_pull_cost"],
            "resource_cost": episode_metrics["resource_cost"],
            "load_std": episode_metrics["load_std"],
            "latency_reference_ms": reward_terms["latency_reference_ms"],
            "latency_ratio": reward_terms["latency_ratio"],
            "instance_loss": instance_loss,
            "node_loss": node_loss,
            "epsilon": self.epsilon,
            "warmup_active": warmup_active,
            "phase1_buffer_size": len(self.instance_buffer),
            "phase2_buffer_size": len(self.node_buffer),
            "phase1_instance_counts": list(self._pending_phase1_stats.get("instance_counts", [])),
            "phase1_heuristic_demands": list(self._pending_phase1_stats.get("heuristic_demands", [])),
            "phase1_actions": list(self._pending_phase1_stats.get("actions", [])),
            "phase1_avg_image_delta": float(np.mean(self._pending_phase1_stats.get("image_deltas", [0.0]))),
            "phase1_avg_resource_delta": float(np.mean(self._pending_phase1_stats.get("resource_deltas", [0.0]))),
            "phase1_queue_pressure_mean": float(np.mean(self._pending_phase1_stats.get("queue_pressures", [0.0]))),
            "fixed_instance_count_ablation": self.config.fixed_instance_count_ablation,
            "disable_layer_features": self.config.disable_layer_features,
            "disable_collaborative_prewarm": self.config.disable_collaborative_prewarm,
            "disable_cloud_coordinator": self.config.disable_cloud_coordinator,
            "disable_unified_reward": self.config.disable_unified_reward,
            "algorithm_version": self.algorithm_version,
        }
        self._clear_pending()

    def _update_instance_network(self) -> float:
        if len(self.instance_buffer) < self.config.batch_size:
            return 0.0
        batch_indices = self._replay_rng.choice(len(self.instance_buffer), self.config.batch_size, replace=False)
        batch = [self.instance_buffer[idx] for idx in batch_indices]
        self.instance_optimizer.zero_grad()
        losses = []
        for transition in batch:
            service_x = torch.as_tensor(transition["service_graph"][0], dtype=torch.float32, device=self._device())
            service_ei = torch.as_tensor(transition["service_graph"][1], dtype=torch.long, device=self._device())
            node_x = torch.as_tensor(transition["node_graph"][0], dtype=torch.float32, device=self._device())
            node_ei = torch.as_tensor(transition["node_graph"][1], dtype=torch.long, device=self._device())
            node_ew = torch.as_tensor(transition["node_graph"][2], dtype=torch.float32, device=self._device())
            action_mask = torch.as_tensor(transition["action_mask"], dtype=torch.float32, device=self._device())
            phase1_state = torch.as_tensor(transition["phase1_state"], dtype=torch.float32, device=self._device())
            q_values = self.instance_network(
                service_x,
                service_ei,
                node_x,
                node_ei,
                node_ew,
                transition["service_idx"],
                phase1_state,
                action_mask=action_mask,
            )
            selected_q = q_values[transition["action"]]

            if transition["done"]:
                target_value = float(transition["reward"])
            else:
                next_service_x = torch.as_tensor(transition["next_service_graph"][0], dtype=torch.float32, device=self._device())
                next_service_ei = torch.as_tensor(transition["next_service_graph"][1], dtype=torch.long, device=self._device())
                next_node_x = torch.as_tensor(transition["next_node_graph"][0], dtype=torch.float32, device=self._device())
                next_node_ei = torch.as_tensor(transition["next_node_graph"][1], dtype=torch.long, device=self._device())
                next_node_ew = torch.as_tensor(transition["next_node_graph"][2], dtype=torch.float32, device=self._device())
                next_action_mask = torch.as_tensor(transition["next_action_mask"], dtype=torch.float32, device=self._device())
                next_phase1_state = torch.as_tensor(transition["next_phase1_state"], dtype=torch.float32, device=self._device())
                with torch.no_grad():
                    next_q_target = self.instance_target_network(
                        next_service_x,
                        next_service_ei,
                        next_node_x,
                        next_node_ei,
                        next_node_ew,
                        transition["next_service_idx"],
                        next_phase1_state,
                        action_mask=next_action_mask,
                    )
                    next_q_online = None
                    if not getattr(self.config, "disable_double_dqn", False):
                        next_q_online = self.instance_network(
                            next_service_x,
                            next_service_ei,
                            next_node_x,
                            next_node_ei,
                            next_node_ew,
                            transition["next_service_idx"],
                            next_phase1_state,
                            action_mask=next_action_mask,
                        )
                target_value = self._compute_td_target(
                    reward=float(transition["reward"]),
                    next_q_values_target=next_q_target,
                    next_q_values_online=next_q_online,
                    done=False,
                )
            losses.append(self._phase1_loss(selected_q=selected_q, target_value=target_value))
        loss = torch.stack(losses).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(self.instance_network.parameters(), max_norm=1.0)
        self.instance_optimizer.step()
        return float(loss.detach().cpu().item())

    def _update_node_network(self) -> float:
        if len(self.node_buffer) < self.config.batch_size:
            return 0.0
        batch_indices = self._replay_rng.choice(len(self.node_buffer), self.config.batch_size, replace=False)
        batch = [self.node_buffer[idx] for idx in batch_indices]
        self.node_optimizer.zero_grad()
        losses = []
        for transition in batch:
            service_x = torch.as_tensor(transition["service_graph"][0], dtype=torch.float32, device=self._device())
            service_ei = torch.as_tensor(transition["service_graph"][1], dtype=torch.long, device=self._device())
            node_x = torch.as_tensor(transition["node_graph"][0], dtype=torch.float32, device=self._device())
            node_ei = torch.as_tensor(transition["node_graph"][1], dtype=torch.long, device=self._device())
            node_ew = torch.as_tensor(transition["node_graph"][2], dtype=torch.float32, device=self._device())
            valid_mask = torch.zeros(node_x.size(0), dtype=torch.float32, device=self._device())
            valid_mask[transition["valid_nodes"]] = 1.0
            q_values = self.node_network(
                service_x,
                service_ei,
                node_x,
                node_ei,
                node_ew,
                transition["service_idx"],
                transition["instance_idx"],
                self.config.max_instances,
                valid_mask=valid_mask,
            )
            selected_q = q_values[transition["action"]]

            if transition["done"]:
                target_value = float(transition["reward"])
            else:
                next_service_x = torch.as_tensor(transition["next_service_graph"][0], dtype=torch.float32, device=self._device())
                next_service_ei = torch.as_tensor(transition["next_service_graph"][1], dtype=torch.long, device=self._device())
                next_node_x = torch.as_tensor(transition["next_node_graph"][0], dtype=torch.float32, device=self._device())
                next_node_ei = torch.as_tensor(transition["next_node_graph"][1], dtype=torch.long, device=self._device())
                next_node_ew = torch.as_tensor(transition["next_node_graph"][2], dtype=torch.float32, device=self._device())
                next_valid_mask = torch.zeros(next_node_x.size(0), dtype=torch.float32, device=self._device())
                next_valid_mask[transition["next_valid_nodes"]] = 1.0
                with torch.no_grad():
                    next_q_target = self.node_target_network(
                        next_service_x,
                        next_service_ei,
                        next_node_x,
                        next_node_ei,
                        next_node_ew,
                        transition["next_service_idx"],
                        transition["next_instance_idx"],
                        self.config.max_instances,
                        valid_mask=next_valid_mask,
                    )
                    next_q_online = None
                    if not getattr(self.config, "disable_double_dqn", False):
                        next_q_online = self.node_network(
                            next_service_x,
                            next_service_ei,
                            next_node_x,
                            next_node_ei,
                            next_node_ew,
                            transition["next_service_idx"],
                            transition["next_instance_idx"],
                            self.config.max_instances,
                            valid_mask=next_valid_mask,
                        )
                target_value = self._compute_td_target(
                    reward=float(transition["reward"]),
                    next_q_values_target=next_q_target,
                    next_q_values_online=next_q_online,
                    done=False,
                )
            losses.append(F.smooth_l1_loss(selected_q, torch.tensor(target_value, dtype=torch.float32, device=self._device())))
        loss = torch.stack(losses).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(self.node_network.parameters(), max_norm=1.0)
        self.node_optimizer.step()
        return float(loss.detach().cpu().item())

    def _clear_pending(self) -> None:
        self._pending_plan = None
        self._pending_scene = None
        self._pending_phase1 = []
        self._pending_phase2 = []
        self._pending_phase1_stats = {}
