from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from ch3.gnndrl_paper import Chapter3GNNDRLPaperAdapter, PaperEvalProblem, PaperMicroservice
from ch3.objectives import summary_is_better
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
except Exception as exc:  # pragma: no cover - exercised by runtime smoke
    IMPORT_ERROR = exc


def build_valid_node_mask(
    *,
    remaining_cpu: list[float],
    remaining_storage: list[float],
    required_cpu: float,
    required_storage: float,
    max_containers: list[int],
    placed_counts: list[int],
) -> list[int]:
    return [
        int(cpu >= required_cpu and storage >= required_storage and placed < capacity)
        for cpu, storage, capacity, placed in zip(
            remaining_cpu,
            remaining_storage,
            max_containers,
            placed_counts,
            strict=True,
        )
    ]


if TORCH_AVAILABLE:
    class MultiChannelDGCNEncoder(nn.Module):
        def __init__(self, node_feature_dim: int, hidden_dim: int, output_dim: int, num_channels: int):
            super().__init__()
            self.num_channels = num_channels
            self.first_proj = nn.ModuleList(nn.Linear(node_feature_dim, hidden_dim) for _ in range(num_channels))
            self.in_proj = nn.ModuleList(nn.Linear(node_feature_dim, hidden_dim) for _ in range(num_channels))
            self.out_proj = nn.ModuleList(nn.Linear(node_feature_dim, hidden_dim) for _ in range(num_channels))
            self.merge = nn.Linear(hidden_dim * 3 * num_channels, output_dim)

        def forward(self, node_features, forward_bandwidth, backward_bandwidth):
            outputs = []
            channels = [(forward_bandwidth + backward_bandwidth) / 2.0]
            for channel_index, bandwidth in enumerate(channels[: self.num_channels]):
                first_order = (bandwidth > 0).float()
                util = bandwidth / bandwidth.clamp_min(1.0).max()
                second_in = util.transpose(0, 1) @ util
                second_out = util @ util.transpose(0, 1)
                outputs.append(self._convolve(first_order, node_features, self.first_proj[channel_index]))
                outputs.append(self._convolve(second_in, node_features, self.in_proj[channel_index]))
                outputs.append(self._convolve(second_out, node_features, self.out_proj[channel_index]))
            return self.merge(torch.cat(outputs, dim=-1))

        @staticmethod
        def _convolve(adjacency, features, projector):
            adjacency = adjacency + torch.eye(adjacency.size(0), device=adjacency.device, dtype=adjacency.dtype)
            degree = adjacency.sum(dim=-1)
            inv_sqrt = degree.clamp_min(1e-6).pow(-0.5)
            norm = inv_sqrt.unsqueeze(1) * adjacency * inv_sqrt.unsqueeze(0)
            return F.relu(norm @ projector(features))


    class GraphAttentionServiceEncoder(nn.Module):
        def __init__(self, node_feature_dim: int, edge_feature_dim: int, hidden_dim: int, output_dim: int):
            super().__init__()
            self.node_proj = nn.Linear(node_feature_dim, hidden_dim)
            self.edge_proj = nn.Linear(edge_feature_dim, hidden_dim)
            self.att_src = nn.Parameter(torch.randn(hidden_dim))
            self.att_dst = nn.Parameter(torch.randn(hidden_dim))
            self.att_edge = nn.Parameter(torch.randn(hidden_dim))
            self.out_proj = nn.Linear(hidden_dim, output_dim)

        def forward(self, node_features, edge_index, edge_features):
            hidden = self.node_proj(node_features)
            num_nodes = hidden.size(0)
            src_index, dst_index = self._split_edge_index(edge_index)
            self_loops = torch.arange(num_nodes, device=hidden.device)
            src_index = torch.cat([src_index, self_loops], dim=0)
            dst_index = torch.cat([dst_index, self_loops], dim=0)
            loop_features = torch.ones((num_nodes, edge_features.size(-1)), device=edge_features.device, dtype=edge_features.dtype)
            projected_edges = self.edge_proj(torch.cat([edge_features, loop_features], dim=0))
            scores = (
                (hidden[src_index] * self.att_src).sum(dim=-1)
                + (hidden[dst_index] * self.att_dst).sum(dim=-1)
                + (projected_edges * self.att_edge).sum(dim=-1)
            )
            scores = F.leaky_relu(scores, negative_slope=0.2)
            attention = self._segment_softmax(scores, dst_index, num_nodes)
            aggregated = torch.zeros_like(hidden)
            aggregated.index_add_(0, dst_index, hidden[src_index] * attention.unsqueeze(-1))
            return self.out_proj(F.relu(aggregated))

        @staticmethod
        def _split_edge_index(edge_index):
            if edge_index.dim() == 2 and edge_index.size(0) == 2:
                return edge_index[0], edge_index[1]
            if edge_index.dim() == 2 and edge_index.size(1) == 2:
                return edge_index[:, 0], edge_index[:, 1]
            raise ValueError("edge_index must be shaped as [2, E] or [E, 2]")

        @staticmethod
        def _segment_softmax(scores, index, num_segments: int):
            result = torch.zeros_like(scores)
            for segment in range(num_segments):
                mask = index == segment
                if torch.any(mask):
                    result[mask] = torch.softmax(scores[mask], dim=0)
            return result


    class Seq2SeqActor(nn.Module):
        def __init__(self, system_feature_dim: int, service_feature_dim: int, hidden_dim: int, num_nodes: int):
            super().__init__()
            self.num_nodes = num_nodes
            self.system_encoder = nn.LSTM(system_feature_dim, hidden_dim, num_layers=2, batch_first=True)
            self.service_encoder = nn.LSTM(service_feature_dim, hidden_dim, num_layers=2, batch_first=True)
            self.decoder = nn.LSTM(hidden_dim, hidden_dim, num_layers=2, batch_first=True)
            self.prev_action_embed = nn.Embedding(num_nodes + 1, hidden_dim)
            self.attention_proj = nn.Linear(hidden_dim * 2, hidden_dim)
            self.attention_vector = nn.Linear(hidden_dim, 1, bias=False)
            self.lifetime_proj = nn.Linear(1, hidden_dim)
            self.output = nn.Linear(hidden_dim * 2, num_nodes)

        def forward(self, system_seq, service_seq, lifetime, previous_action_indices=None):
            system_batch = system_seq.unsqueeze(0)
            service_batch = service_seq.unsqueeze(0)
            _, (system_hidden, system_cell) = self.system_encoder(system_batch)
            encoded_service, _ = self.service_encoder(service_batch)
            hidden = system_hidden
            cell = system_cell
            outputs = []
            prev_action = self.num_nodes
            provided_actions = list(previous_action_indices or [])
            lifetime_hidden = self.lifetime_proj(lifetime.reshape(1, 1))
            for step in range(service_seq.size(0)):
                decoder_input = self.prev_action_embed(torch.tensor([[prev_action]], device=service_seq.device))
                decoder_output, (hidden, cell) = self.decoder(decoder_input + lifetime_hidden.unsqueeze(0), (hidden, cell))
                repeated_decoder = decoder_output.expand(-1, encoded_service.size(1), -1)
                attention_hidden = torch.tanh(self.attention_proj(torch.cat([encoded_service, repeated_decoder], dim=-1)))
                attention_scores = self.attention_vector(attention_hidden).squeeze(-1)
                attention_weights = torch.softmax(attention_scores, dim=-1)
                context = (attention_weights.unsqueeze(-1) * encoded_service).sum(dim=1)
                logits = self.output(torch.cat([decoder_output.squeeze(1), context], dim=-1)).squeeze(0)
                outputs.append(logits)
                prev_action = int(provided_actions[step]) if step < len(provided_actions) else int(torch.argmax(logits).item())
            return torch.stack(outputs, dim=0)


    class ValueCritic(nn.Module):
        def __init__(self, input_dim: int, hidden_dim: int):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 1),
            )

        def forward(self, state_vector):
            return self.layers(state_vector.reshape(1, -1)).reshape(-1)


class Chapter3GNNDRLPaperPlacementAlgorithm:
    algorithm_version = "gnndrl_paper_v1"

    def __init__(self, *, config, model_path: str | Path | None = None, name: str = "gnndrl_paper"):
        self.name = name
        self.config = config
        self.model_path = Path(model_path) if model_path is not None else None
        self.adapter = Chapter3GNNDRLPaperAdapter(config=config)
        self.training_mode = False
        self.current_episode_seed: int | None = None
        self.current_episode_index = 0
        self.actor = None
        self.critic = None
        self._system_encoder = None
        self._service_encoder = None
        self.model_loaded = False
        self.epsilon = self.config.epsilon_start
        self.best_eval_runtime_objective = float("inf")
        self.best_eval_summary: dict[str, Any] | None = None
        self.last_training_summary: dict[str, Any] | None = None
        self.last_eval_summary: dict[str, Any] | None = None
        self._exploration_rng = np.random.default_rng(self.config.seed + 20_000)

    def prepare_episode(self, *, scene_seed: int, training: bool, episode_index: int = 0) -> None:
        self.training_mode = training
        self.current_episode_seed = int(scene_seed)
        self.current_episode_index = int(episode_index)
        self._exploration_rng = np.random.default_rng(int(scene_seed) + 20_000)

    def record_eval_summary(self, summary: dict[str, Any]) -> None:
        self.last_eval_summary = summary
        if summary_is_better(summary, self.best_eval_summary):
            self.best_eval_summary = dict(summary)
            self.best_eval_runtime_objective = float(summary.get("runtime_objective", self.best_eval_runtime_objective))

    def save_checkpoint(self, path: str | Path, *, actor_state=None, critic_state=None, optimizer_state=None) -> Path:
        self._require_dependencies()
        self._ensure_networks(num_nodes=None)
        checkpoint_path = Path(path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "algorithm_version": self.algorithm_version,
            "config": asdict(self.config),
            "system_encoder": self._system_encoder.state_dict(),
            "service_encoder": self._service_encoder.state_dict(),
            "actor": actor_state or self.actor.state_dict(),
            "critic": critic_state or self.critic.state_dict(),
            "epsilon": self.epsilon,
            "best_eval_runtime_objective": self.best_eval_runtime_objective,
            "best_eval_summary": self.best_eval_summary,
        }
        if optimizer_state is not None:
            payload["optimizer"] = optimizer_state
        torch.save(payload, checkpoint_path)
        return checkpoint_path

    def load_checkpoint(self, path: str | Path) -> None:
        self._require_dependencies()
        checkpoint = torch.load(Path(path), map_location=self._device(), weights_only=False)
        num_nodes = int(checkpoint.get("config", {}).get("num_edge_servers", self.config.num_edge_servers))
        self._ensure_networks(num_nodes=num_nodes)
        self._system_encoder.load_state_dict(checkpoint["system_encoder"])
        self._service_encoder.load_state_dict(checkpoint["service_encoder"])
        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        self.epsilon = float(checkpoint.get("epsilon", self.epsilon))
        self.best_eval_runtime_objective = float(
            checkpoint.get("best_eval_runtime_objective", self.best_eval_runtime_objective)
        )
        self.best_eval_summary = checkpoint.get("best_eval_summary")
        self.model_loaded = True

    def plan(self, scene) -> DeploymentPlan:
        if self.current_episode_seed is None:
            self.prepare_episode(scene_seed=scene.spec.seed, training=False, episode_index=0)
        if self.model_path is not None and TORCH_AVAILABLE and not self.model_loaded:
            self.load_checkpoint(self.model_path)
        if TORCH_AVAILABLE:
            self._ensure_networks(num_nodes=len(scene.edge_nodes))

        problem = self.adapter.build_eval_problem(scene)
        placements: dict[str, list[int]] = defaultdict(list)
        remaining_cpu = {node.node_id: float(node.cpu_capacity) for node in problem.edge_nodes}
        remaining_storage = {node.node_id: float(node.storage_capacity) for node in problem.edge_nodes}
        placed_counts = Counter()
        remaining_bandwidth = self._build_bandwidth_state(problem)
        assigned_nodes: dict[str, int] = {}
        path_cache: dict[tuple[int, int], tuple[int, ...]] = {}
        instance_lookup = {instance.instance_id: instance for instance in problem.instance_microservices}

        for step_index, instance_id in enumerate(problem.decoder_order):
            instance = instance_lookup[instance_id]
            valid_mask = self._valid_mask(
                scene=scene,
                problem=problem,
                instance=instance,
                remaining_cpu=remaining_cpu,
                remaining_storage=remaining_storage,
                placed_counts=placed_counts,
                remaining_bandwidth=remaining_bandwidth,
                assigned_nodes=assigned_nodes,
                path_cache=path_cache,
            )
            if self.model_loaded and TORCH_AVAILABLE:
                candidate_node = self._select_with_actor(
                    scene=scene,
                    problem=problem,
                    remaining_cpu=remaining_cpu,
                    remaining_storage=remaining_storage,
                    remaining_bandwidth=remaining_bandwidth,
                    assigned_nodes=assigned_nodes,
                    valid_mask=valid_mask,
                )
            else:
                candidate_node = self._select_fallback(
                    scene=scene,
                    problem=problem,
                    instance=instance,
                    valid_mask=valid_mask,
                    assigned_nodes=assigned_nodes,
                    remaining_cpu=remaining_cpu,
                    remaining_storage=remaining_storage,
                    remaining_bandwidth=remaining_bandwidth,
                    path_cache=path_cache,
                )
            placements[instance.logical_service_id].append(candidate_node)
            self._apply_instance_placement(
                scene=scene,
                problem=problem,
                instance=instance,
                node_id=candidate_node,
                remaining_cpu=remaining_cpu,
                remaining_storage=remaining_storage,
                placed_counts=placed_counts,
                remaining_bandwidth=remaining_bandwidth,
                assigned_nodes=assigned_nodes,
                path_cache=path_cache,
            )

        return DeploymentPlan(
            placements={service_id: tuple(node_ids) for service_id, node_ids in placements.items()},
            metadata={
                "strategy": self.name,
                "scene_fingerprint": scene.fingerprint(),
                "scene_seed": scene.spec.seed,
                "algorithm_version": self.algorithm_version,
                "paper_problem_fingerprint": problem.fingerprint,
            },
        )

    @property
    def system_encoder(self):
        self._ensure_networks(num_nodes=None)
        return self._system_encoder

    @property
    def service_encoder(self):
        self._ensure_networks(num_nodes=None)
        return self._service_encoder

    def build_model_inputs(
        self,
        *,
        scene,
        problem: PaperEvalProblem,
        remaining_cpu: dict[int, float],
        remaining_storage: dict[int, float],
        remaining_bandwidth: dict[tuple[int, int], float],
        remaining_instances: list[PaperMicroservice],
        lifetime: float | None = None,
    ):
        self._ensure_networks(num_nodes=len(scene.edge_nodes))
        system_node_features = []
        node_count = len(problem.edge_nodes)
        forward_bandwidth = torch.zeros((node_count, node_count), dtype=torch.float32, device=self._device())
        backward_bandwidth = torch.zeros_like(forward_bandwidth)
        cpu_capacities = {node.node_id: node.cpu_capacity for node in problem.edge_nodes}
        storage_capacities = {node.node_id: node.storage_capacity for node in problem.edge_nodes}
        for node in problem.edge_nodes:
            system_node_features.append(
                [
                    float(remaining_cpu[node.node_id]) / max(cpu_capacities[node.node_id], 1),
                    float(remaining_storage[node.node_id]) / max(storage_capacities[node.node_id], 1),
                ]
            )
        for (src_node_id, dst_node_id), available_bandwidth in remaining_bandwidth.items():
            forward_bandwidth[src_node_id, dst_node_id] = float(available_bandwidth) / max(self.config.link_capacity_max, 1)
            backward_bandwidth[dst_node_id, src_node_id] = float(available_bandwidth) / max(self.config.link_capacity_max, 1)

        service_features = [
            [
                instance.cpu_demand / max(self.config.microservice_demand_max, 1),
                instance.storage_demand / max(self.config.microservice_demand_max, 1),
                1.0,
            ]
            for instance in remaining_instances
        ]
        remaining_ids = {instance.instance_id: idx for idx, instance in enumerate(remaining_instances)}
        edge_index: list[tuple[int, int]] = []
        edge_features: list[list[float]] = []
        for invocation in problem.invocations:
            if invocation.src_instance_id not in remaining_ids or invocation.dst_instance_id not in remaining_ids:
                continue
            edge_index.append((remaining_ids[invocation.src_instance_id], remaining_ids[invocation.dst_instance_id]))
            edge_features.append([invocation.bandwidth_demand / max(self.config.invocation_bandwidth_max, 1)])
        if not edge_index:
            edge_index = [(idx, idx) for idx in range(len(remaining_instances))]
            edge_features = [[1.0] for _ in remaining_instances]

        node_tensor = torch.as_tensor(system_node_features, dtype=torch.float32, device=self._device())
        service_tensor = torch.as_tensor(service_features, dtype=torch.float32, device=self._device())
        edge_index_tensor = torch.as_tensor(edge_index, dtype=torch.long, device=self._device()).T
        edge_feature_tensor = torch.as_tensor(edge_features, dtype=torch.float32, device=self._device())
        system_seq = self.system_encoder(node_tensor, forward_bandwidth, backward_bandwidth)
        service_seq = self.service_encoder(service_tensor, edge_index_tensor, edge_feature_tensor)
        lifetime_tensor = torch.tensor([float(self.config.lifetime_mu if lifetime is None else lifetime)], dtype=torch.float32, device=self._device())
        critic_input = torch.cat([system_seq.mean(dim=0), service_seq.mean(dim=0), lifetime_tensor], dim=0)
        return system_seq, service_seq, lifetime_tensor, critic_input

    def actor_rollout(
        self,
        *,
        scene,
        problem: PaperEvalProblem,
        remaining_cpu: dict[int, float],
        remaining_storage: dict[int, float],
        remaining_bandwidth: dict[tuple[int, int], float],
        remaining_instances: list[PaperMicroservice],
        lifetime: float,
    ):
        log_probs = []
        entropies = []
        chosen_nodes = []
        local_remaining_cpu = dict(remaining_cpu)
        local_remaining_storage = dict(remaining_storage)
        local_bandwidth = dict(remaining_bandwidth)
        placed_counts = Counter()
        assigned_nodes: dict[str, int] = {}
        path_cache: dict[tuple[int, int], tuple[int, ...]] = {}
        for step_index, instance in enumerate(remaining_instances):
            valid_mask = self._valid_mask(
                scene=scene,
                problem=problem,
                instance=instance,
                remaining_cpu=local_remaining_cpu,
                remaining_storage=local_remaining_storage,
                placed_counts=placed_counts,
                remaining_bandwidth=local_bandwidth,
                assigned_nodes=assigned_nodes,
                path_cache=path_cache,
            )
            system_seq, service_seq, lifetime_tensor, _ = self.build_model_inputs(
                scene=scene,
                problem=problem,
                remaining_cpu=local_remaining_cpu,
                remaining_storage=local_remaining_storage,
                remaining_bandwidth=local_bandwidth,
                remaining_instances=remaining_instances[step_index:],
                lifetime=lifetime,
            )
            logits = self.actor(system_seq, service_seq, lifetime_tensor)[0]
            masked_logits = logits.masked_fill(
                torch.as_tensor([value == 0 for value in valid_mask], dtype=torch.bool, device=self._device()),
                -1e9,
            )
            distribution = torch.distributions.Categorical(logits=masked_logits)
            if self.training_mode and self._exploration_rng.random() < self.epsilon:
                valid_choices = [idx for idx, allowed in enumerate(valid_mask) if allowed]
                action = int(valid_choices[int(self._exploration_rng.integers(0, len(valid_choices)))])
            else:
                action = int(distribution.sample().item())
            log_probs.append(distribution.log_prob(torch.tensor(action, device=self._device())))
            entropies.append(distribution.entropy())
            chosen_nodes.append(action)
            self._apply_instance_placement(
                scene=scene,
                problem=problem,
                instance=instance,
                node_id=action,
                remaining_cpu=local_remaining_cpu,
                remaining_storage=local_remaining_storage,
                placed_counts=placed_counts,
                remaining_bandwidth=local_bandwidth,
                assigned_nodes=assigned_nodes,
                path_cache=path_cache,
            )
        return {
            "actions": chosen_nodes,
            "log_prob": torch.stack(log_probs).sum() if log_probs else torch.tensor(0.0, device=self._device()),
            "entropy": torch.stack(entropies).mean() if entropies else torch.tensor(0.0, device=self._device()),
        }

    @staticmethod
    def _build_bandwidth_state(problem: PaperEvalProblem) -> dict[tuple[int, int], float]:
        return {(link.src_node_id, link.dst_node_id): float(link.bandwidth_capacity) for link in problem.directed_links}

    def _ensure_networks(self, *, num_nodes: int | None) -> None:
        if not TORCH_AVAILABLE:
            return
        target_nodes = int(num_nodes or self.config.num_edge_servers)
        if self.actor is not None and self.actor.num_nodes == target_nodes:
            return
        self._system_encoder = MultiChannelDGCNEncoder(
            node_feature_dim=2,
            hidden_dim=self.config.hidden_dim,
            output_dim=self.config.system_feature_dim,
            num_channels=1,
        ).to(self._device())
        self._service_encoder = GraphAttentionServiceEncoder(
            node_feature_dim=3,
            edge_feature_dim=1,
            hidden_dim=self.config.hidden_dim,
            output_dim=self.config.service_feature_dim,
        ).to(self._device())
        self.actor = Seq2SeqActor(
            system_feature_dim=self.config.system_feature_dim,
            service_feature_dim=self.config.service_feature_dim,
            hidden_dim=self.config.hidden_dim,
            num_nodes=target_nodes,
        ).to(self._device())
        self.critic = ValueCritic(
            input_dim=self.config.system_feature_dim + self.config.service_feature_dim + 1,
            hidden_dim=self.config.hidden_dim,
        ).to(self._device())

    def _select_with_actor(
        self,
        *,
        scene,
        problem,
        remaining_cpu: dict[int, float],
        remaining_storage: dict[int, float],
        remaining_bandwidth: dict[tuple[int, int], float],
        assigned_nodes: dict[str, int],
        valid_mask: list[int],
    ) -> int:
        remaining_instances = [
            instance for instance in problem.instance_microservices if instance.instance_id not in assigned_nodes
        ]
        system_seq, service_seq, lifetime_tensor, _ = self.build_model_inputs(
            scene=scene,
            problem=problem,
            remaining_cpu=remaining_cpu,
            remaining_storage=remaining_storage,
            remaining_bandwidth=remaining_bandwidth,
            remaining_instances=remaining_instances,
            lifetime=self.config.lifetime_mu,
        )
        logits = self.actor(system_seq, service_seq, lifetime_tensor)[0]
        masked = logits.masked_fill(
            torch.as_tensor([value == 0 for value in valid_mask], dtype=torch.bool, device=self._device()),
            -1e9,
        )
        return int(torch.argmax(masked).item())

    def _select_fallback(
        self,
        *,
        scene,
        problem,
        instance: PaperMicroservice,
        valid_mask: list[int],
        assigned_nodes: dict[str, int],
        remaining_cpu: dict[int, float],
        remaining_storage: dict[int, float],
        remaining_bandwidth: dict[tuple[int, int], float],
        path_cache: dict[tuple[int, int], tuple[int, ...]],
    ) -> int:
        best_score = float("inf")
        best_node_id = 0
        for node_id, allowed in enumerate(valid_mask):
            if not allowed:
                continue
            comm_cost = 0.0
            for invocation in problem.invocations:
                if invocation.src_instance_id == instance.instance_id and invocation.dst_instance_id in assigned_nodes:
                    comm_cost += self._path_hops(scene, node_id, assigned_nodes[invocation.dst_instance_id], path_cache)
                elif invocation.dst_instance_id == instance.instance_id and invocation.src_instance_id in assigned_nodes:
                    comm_cost += self._path_hops(scene, assigned_nodes[invocation.src_instance_id], node_id, path_cache)
            capacity_ratio = (
                remaining_cpu[node_id] / max(instance.cpu_demand, 1)
                + remaining_storage[node_id] / max(instance.storage_demand, 1)
            )
            score = comm_cost - 0.01 * capacity_ratio
            if score < best_score or (math.isclose(score, best_score) and node_id < best_node_id):
                best_score = score
                best_node_id = node_id
        return best_node_id

    def _valid_mask(
        self,
        *,
        scene,
        problem,
        instance: PaperMicroservice,
        remaining_cpu: dict[int, float],
        remaining_storage: dict[int, float],
        placed_counts: Counter,
        remaining_bandwidth: dict[tuple[int, int], float],
        assigned_nodes: dict[str, int],
        path_cache: dict[tuple[int, int], tuple[int, ...]],
    ) -> list[int]:
        mask = build_valid_node_mask(
            remaining_cpu=[remaining_cpu[node.node_id] for node in problem.edge_nodes],
            remaining_storage=[remaining_storage[node.node_id] for node in problem.edge_nodes],
            required_cpu=float(instance.cpu_demand),
            required_storage=float(instance.storage_demand),
            max_containers=[node.max_containers for node in scene.edge_nodes],
            placed_counts=[placed_counts[node.node_id] for node in scene.edge_nodes],
        )
        for node_index, allowed in enumerate(mask):
            if allowed and not self._bandwidth_feasible(
                scene=scene,
                problem=problem,
                instance=instance,
                node_id=node_index,
                remaining_bandwidth=remaining_bandwidth,
                assigned_nodes=assigned_nodes,
                path_cache=path_cache,
            ):
                mask[node_index] = 0
        if not any(mask):
            min_loaded = min(range(len(scene.edge_nodes)), key=lambda idx: (placed_counts[idx], idx))
            mask[min_loaded] = 1
        return mask

    def _bandwidth_feasible(
        self,
        *,
        scene,
        problem,
        instance: PaperMicroservice,
        node_id: int,
        remaining_bandwidth: dict[tuple[int, int], float],
        assigned_nodes: dict[str, int],
        path_cache: dict[tuple[int, int], tuple[int, ...]],
    ) -> bool:
        for invocation in problem.invocations:
            other_instance_id = None
            if invocation.src_instance_id == instance.instance_id and invocation.dst_instance_id in assigned_nodes:
                other_instance_id = invocation.dst_instance_id
            elif invocation.dst_instance_id == instance.instance_id and invocation.src_instance_id in assigned_nodes:
                other_instance_id = invocation.src_instance_id
            if other_instance_id is None:
                continue
            other_node_id = assigned_nodes[other_instance_id]
            if other_node_id == node_id:
                continue
            path = self._shortest_path(scene, node_id, other_node_id, path_cache)
            for left, right in zip(path[:-1], path[1:], strict=True):
                if remaining_bandwidth[(left, right)] < invocation.bandwidth_demand:
                    return False
        return True

    def _apply_instance_placement(
        self,
        *,
        scene,
        problem,
        instance: PaperMicroservice,
        node_id: int,
        remaining_cpu: dict[int, float],
        remaining_storage: dict[int, float],
        placed_counts: Counter,
        remaining_bandwidth: dict[tuple[int, int], float],
        assigned_nodes: dict[str, int],
        path_cache: dict[tuple[int, int], tuple[int, ...]],
    ) -> None:
        remaining_cpu[node_id] -= instance.cpu_demand
        remaining_storage[node_id] -= instance.storage_demand
        placed_counts[node_id] += 1
        assigned_nodes[instance.instance_id] = node_id
        for invocation in problem.invocations:
            other_instance_id = None
            if invocation.src_instance_id == instance.instance_id and invocation.dst_instance_id in assigned_nodes:
                other_instance_id = invocation.dst_instance_id
            elif invocation.dst_instance_id == instance.instance_id and invocation.src_instance_id in assigned_nodes:
                other_instance_id = invocation.src_instance_id
            if other_instance_id is None:
                continue
            other_node_id = assigned_nodes[other_instance_id]
            if other_node_id == node_id:
                continue
            path = self._shortest_path(scene, node_id, other_node_id, path_cache)
            for left, right in zip(path[:-1], path[1:], strict=True):
                remaining_bandwidth[(left, right)] -= invocation.bandwidth_demand

    @staticmethod
    def _path_hops(scene, start: int, end: int, path_cache: dict[tuple[int, int], tuple[int, ...]]) -> int:
        return len(Chapter3GNNDRLPaperPlacementAlgorithm._shortest_path(scene, start, end, path_cache)) - 1

    @staticmethod
    def _shortest_path(scene, start: int, end: int, path_cache: dict[tuple[int, int], tuple[int, ...]]) -> tuple[int, ...]:
        if start == end:
            return (start,)
        if (start, end) in path_cache:
            return path_cache[(start, end)]
        frontier = deque([(start, (start,))])
        seen = {start}
        while frontier:
            node_id, path = frontier.popleft()
            for neighbor in scene.topology.neighbors(node_id):
                if neighbor == end:
                    solved = path + (neighbor,)
                    path_cache[(start, end)] = solved
                    return solved
                if neighbor not in seen:
                    seen.add(neighbor)
                    frontier.append((neighbor, path + (neighbor,)))
        solved = (start, end)
        path_cache[(start, end)] = solved
        return solved

    @staticmethod
    def _require_dependencies() -> None:
        if not TORCH_AVAILABLE:
            raise RuntimeError(f"GNNDRL paper requires torch: {IMPORT_ERROR}")

    def _device(self):
        self._require_dependencies()
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
