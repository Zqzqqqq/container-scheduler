from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ch4.algorithms.cloud_container_marl import CloudContainerMARLPolicy
from ch4.algorithms.gma import GMAPolicy
from ch4.algorithms.td_hgs import TrajectoryDependencyHGSPolicy
from ch4.configs import Chapter4MARLPolicyConfig
from foundation.contracts.runtime import ReconfigurationAction, ReconfigurationActionType


@dataclass(frozen=True, slots=True)
class NoScalingPolicy:
    name: str = "no_scaling"

    def decide(self, state, context) -> tuple[ReconfigurationAction, ...]:
        _ = state
        _ = context
        return ()


class ThresholdScalingPolicy:
    name = "threshold_scaling"

    def __init__(
        self,
        *,
        scale_up_queue_threshold: float = 18.0,
        scale_down_queue_threshold: float = 4.0,
        qos_violation_threshold: float = 0.08,
        min_instances_per_service: int = 1,
        max_instances_per_service: int = 8,
        max_scale_up_per_tick: int = 1,
        max_scale_down_per_tick: int = 1,
    ):
        self.scale_up_queue_threshold = float(scale_up_queue_threshold)
        self.scale_down_queue_threshold = float(scale_down_queue_threshold)
        self.qos_violation_threshold = float(qos_violation_threshold)
        self.min_instances_per_service = int(min_instances_per_service)
        self.max_instances_per_service = int(max_instances_per_service)
        self.max_scale_up_per_tick = int(max_scale_up_per_tick)
        self.max_scale_down_per_tick = int(max_scale_down_per_tick)

    def decide(self, state, context) -> tuple[ReconfigurationAction, ...]:
        up_candidates: list[tuple[float, ReconfigurationAction]] = []
        down_candidates: list[tuple[float, ReconfigurationAction]] = []

        for service_id, observation in state.snapshot.services.items():
            if observation.instance_count <= 0:
                continue
            per_instance_queue = float(observation.queue_length) / float(max(observation.instance_count, 1))
            qos_violation = float(observation.recent_timeout_rate)

            if observation.instance_count < self.max_instances_per_service and (
                per_instance_queue >= self.scale_up_queue_threshold or qos_violation >= self.qos_violation_threshold
            ):
                target_node_id = self._select_scale_up_target(service_id, state, context)
                if target_node_id is not None:
                    priority = per_instance_queue + 100.0 * qos_violation
                    up_candidates.append(
                        (
                            priority,
                            ReconfigurationAction(
                                action_type=ReconfigurationActionType.SCALE_UP,
                                service_id=service_id,
                                target_node_id=target_node_id,
                                num_instances=1,
                            ),
                        )
                    )

            if observation.instance_count > self.min_instances_per_service and per_instance_queue <= self.scale_down_queue_threshold:
                instance_id = self._select_scale_down_instance(service_id, state)
                if instance_id is not None:
                    priority = max(0.0, self.scale_down_queue_threshold - per_instance_queue)
                    source_node_id = state.snapshot.instances[instance_id].node_id
                    down_candidates.append(
                        (
                            priority,
                            ReconfigurationAction(
                                action_type=ReconfigurationActionType.SCALE_DOWN,
                                service_id=service_id,
                                instance_id=instance_id,
                                source_node_id=source_node_id,
                            ),
                        )
                    )

        actions = [
            action for _, action in sorted(up_candidates, key=lambda item: item[0], reverse=True)[: self.max_scale_up_per_tick]
        ]
        actions.extend(
            action for _, action in sorted(down_candidates, key=lambda item: item[0], reverse=True)[: self.max_scale_down_per_tick]
        )
        return tuple(actions)

    def _select_scale_up_target(self, service_id: str, state, context) -> int | None:
        service = next((candidate for candidate in context.runtime.scene.services if candidate.service_id == service_id), None)
        if service is None:
            return None
        best_node_id = None
        best_score = float("-inf")
        for node_observation in state.snapshot.nodes.values():
            if node_observation.headroom <= 0.0:
                continue
            runtime_node = next(
                (candidate for candidate in context.runtime.edge_nodes if candidate.node_id == node_observation.node_id),
                None,
            )
            if runtime_node is None:
                continue
            total_layers = len(service.image_layers)
            cached_layers = sum(1 for layer in service.image_layers if runtime_node.has_cached_layer(layer.layer_id))
            cached_layer_ratio = (cached_layers / total_layers) if total_layers else 0.0
            score = 0.5 * node_observation.headroom + 0.3 * cached_layer_ratio + 0.2 * node_observation.local_user_density
            if score > best_score:
                best_score = score
                best_node_id = node_observation.node_id
        return best_node_id

    @staticmethod
    def _select_scale_down_instance(service_id: str, state) -> int | None:
        candidates = [
            observation for observation in state.snapshot.instances.values() if observation.service_id == service_id
        ]
        if not candidates:
            return None
        chosen = min(
            candidates,
            key=lambda observation: (
                observation.queue_length,
                observation.active_requests,
                observation.processed_requests,
                observation.instance_id,
            ),
        )
        return chosen.instance_id


class _NoOpCentralAgent:
    def decide(self, state, context):
        _ = state
        _ = context
        return ()

    def update(self, state, actions, reward, next_state, done, context=None):
        _ = state
        _ = actions
        _ = reward
        _ = next_state
        _ = done
        _ = context

    def reset(self):
        return None

    def set_eval_mode(self, enabled=True):
        _ = enabled

    def training_diagnostics(self, reset=False):
        _ = reset
        return {}

    def finalize_episode(self, final_state, context=None):
        _ = final_state
        _ = context

    def action_priority(self, action):
        _ = action
        return 0.0

    def save_model(self, path):
        _ = path

    def load_model(self, path):
        _ = path


class _NoOpContainerAgentBank:
    def decide(self, state, context, cloud_guidance=None):
        _ = state
        _ = context
        _ = cloud_guidance
        return ()

    def update(self, state, actions, reward, next_state, done, context=None):
        _ = state
        _ = actions
        _ = reward
        _ = next_state
        _ = done
        _ = context

    def record_executed_migration(self, action, current_time):
        _ = action
        _ = current_time

    def reset(self):
        return None

    def set_eval_mode(self, enabled=True):
        _ = enabled

    def training_diagnostics(self, reset=False):
        _ = reset
        return {}

    def finalize_episode(self, final_state, context=None):
        _ = final_state
        _ = context

    def action_priority(self, action):
        _ = action
        return 0.0

    def save_models(self, root):
        _ = root
        return {}

    def load_models(self, model_paths):
        _ = model_paths


class ThresholdScalingWithMigrationPolicy(ThresholdScalingPolicy):
    """Threshold scaling + periodic greedy migration based on user density and load."""

    name = "threshold_scaling_with_migration"

    def __init__(
        self,
        *,
        scale_up_queue_threshold: float = 18.0,
        scale_down_queue_threshold: float = 4.0,
        qos_violation_threshold: float = 0.08,
        min_instances_per_service: int = 1,
        max_instances_per_service: int = 8,
        max_scale_up_per_tick: int = 1,
        max_scale_down_per_tick: int = 1,
        max_migrations_per_tick: int = 1,
        migration_load_threshold: float = 0.75,
    ):
        super().__init__(
            scale_up_queue_threshold=scale_up_queue_threshold,
            scale_down_queue_threshold=scale_down_queue_threshold,
            qos_violation_threshold=qos_violation_threshold,
            min_instances_per_service=min_instances_per_service,
            max_instances_per_service=max_instances_per_service,
            max_scale_up_per_tick=max_scale_up_per_tick,
            max_scale_down_per_tick=max_scale_down_per_tick,
        )
        self.max_migrations_per_tick = int(max_migrations_per_tick)
        self.migration_load_threshold = float(migration_load_threshold)

    def decide(self, state, context) -> tuple[ReconfigurationAction, ...]:
        actions = list(super().decide(state, context))
        migration_candidates: list[tuple[float, ReconfigurationAction]] = []
        for instance_observation in state.snapshot.instances.values():
            source_node_obs = state.snapshot.nodes.get(instance_observation.node_id)
            if source_node_obs is None:
                continue
            source_resources = state.node_resources.get(instance_observation.node_id, {})
            source_load = max(float(source_resources.get("cpu_util", 0.0)), float(source_resources.get("mem_util", 0.0)))
            source_pressure = float(instance_observation.queue_length + instance_observation.active_requests)
            if source_pressure <= self.scale_down_queue_threshold and source_load < self.migration_load_threshold:
                continue
            best_target = None
            best_improvement = 0.0
            for node_obs in state.snapshot.nodes.values():
                if node_obs.node_id == instance_observation.node_id or node_obs.headroom <= 0.0:
                    continue
                target_resources = state.node_resources.get(node_obs.node_id, {})
                target_load = max(float(target_resources.get("cpu_util", 0.0)), float(target_resources.get("mem_util", 0.0)))
                improvement = (
                    0.5 * (float(node_obs.local_user_density) - float(source_node_obs.local_user_density))
                    + 0.3 * (float(node_obs.headroom) - float(source_node_obs.headroom))
                    - 0.2 * target_load
                )
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_target = node_obs.node_id
            if best_target is not None:
                migration_candidates.append(
                    (
                        best_improvement,
                        ReconfigurationAction(
                            action_type=ReconfigurationActionType.MOVE,
                            service_id=instance_observation.service_id,
                            instance_id=int(instance_observation.instance_id),
                            source_node_id=int(instance_observation.node_id),
                            target_node_id=int(best_target),
                        ),
                    )
                )
        migration_candidates.sort(key=lambda item: item[0], reverse=True)
        touched_instances = set()
        for _, action in migration_candidates:
            if len([a for a in actions if a.action_type == ReconfigurationActionType.MOVE]) >= self.max_migrations_per_tick:
                break
            if action.instance_id in touched_instances:
                continue
            touched_instances.add(action.instance_id)
            actions.append(action)
        return tuple(actions)


class GreedyCostPolicy:
    """Aggressively minimizes immediate resource cost via scale-down; no layer awareness."""

    name = "greedy_cost"

    def __init__(
        self,
        *,
        min_instances_per_service: int = 1,
        max_instances_per_service: int = 8,
        scale_up_queue_threshold: float = 25.0,
        scale_down_queue_threshold: float = 8.0,
        qos_violation_threshold: float = 0.12,
        max_scale_up_per_tick: int = 1,
        max_scale_down_per_tick: int = 2,
    ):
        self.min_instances_per_service = int(min_instances_per_service)
        self.max_instances_per_service = int(max_instances_per_service)
        self.scale_up_queue_threshold = float(scale_up_queue_threshold)
        self.scale_down_queue_threshold = float(scale_down_queue_threshold)
        self.qos_violation_threshold = float(qos_violation_threshold)
        self.max_scale_up_per_tick = int(max_scale_up_per_tick)
        self.max_scale_down_per_tick = int(max_scale_down_per_tick)

    def decide(self, state, context) -> tuple[ReconfigurationAction, ...]:
        up_candidates: list[tuple[float, ReconfigurationAction]] = []
        down_candidates: list[tuple[float, ReconfigurationAction]] = []
        for service_id, observation in state.snapshot.services.items():
            if observation.instance_count <= 0:
                continue
            per_instance_queue = float(observation.queue_length) / float(max(observation.instance_count, 1))
            qos_violation = float(observation.recent_timeout_rate)
            if observation.instance_count < self.max_instances_per_service and (
                per_instance_queue >= self.scale_up_queue_threshold or qos_violation >= self.qos_violation_threshold
            ):
                target_node_id = self._select_cheapest_node(state)
                if target_node_id is not None:
                    up_candidates.append(
                        (
                            per_instance_queue,
                            ReconfigurationAction(
                                action_type=ReconfigurationActionType.SCALE_UP,
                                service_id=service_id,
                                target_node_id=target_node_id,
                                num_instances=1,
                            ),
                        )
                    )
            if observation.instance_count > self.min_instances_per_service and per_instance_queue <= self.scale_down_queue_threshold:
                instance_id = self._select_scale_down_instance(service_id, state)
                if instance_id is not None:
                    priority = max(0.0, self.scale_down_queue_threshold - per_instance_queue)
                    down_candidates.append(
                        (
                            priority,
                            ReconfigurationAction(
                                action_type=ReconfigurationActionType.SCALE_DOWN,
                                service_id=service_id,
                                instance_id=instance_id,
                                source_node_id=state.snapshot.instances[instance_id].node_id,
                            ),
                        )
                    )
        actions = [
            action for _, action in sorted(up_candidates, key=lambda item: item[0], reverse=True)[: self.max_scale_up_per_tick]
        ]
        actions.extend(
            action for _, action in sorted(down_candidates, key=lambda item: item[0], reverse=True)[: self.max_scale_down_per_tick]
        )
        return tuple(actions)

    @staticmethod
    def _select_cheapest_node(state) -> int | None:
        best_node_id = None
        best_headroom = -1.0
        for node_obs in state.snapshot.nodes.values():
            if node_obs.headroom <= 0.0:
                continue
            if node_obs.headroom > best_headroom:
                best_headroom = float(node_obs.headroom)
                best_node_id = node_obs.node_id
        return best_node_id

    @staticmethod
    def _select_scale_down_instance(service_id: str, state) -> int | None:
        candidates = [obs for obs in state.snapshot.instances.values() if obs.service_id == service_id]
        if not candidates:
            return None
        chosen = min(candidates, key=lambda obs: (obs.queue_length, obs.active_requests, obs.instance_id))
        return chosen.instance_id


class CloudScalingOnlyPolicy(CloudContainerMARLPolicy):
    name = "cloud_scaling_rl"

    def __init__(self, *, config):
        super().__init__(config=config, container_agent_bank=_NoOpContainerAgentBank())


class ContainerMigrationOnlyPolicy(CloudContainerMARLPolicy):
    name = "container_migration_rl"

    def __init__(self, *, config):
        super().__init__(config=config, central_agent=_NoOpCentralAgent())


def build_policy(name: str, *, config: Chapter4MARLPolicyConfig | None = None, checkpoint_path: Path | None = None):
    key = str(name).lower()
    if key == "no_scaling":
        return NoScalingPolicy()
    if key == "threshold_scaling":
        policy_config = config
        return ThresholdScalingPolicy(
            scale_up_queue_threshold=float(getattr(policy_config, "scale_up_queue_threshold", 18.0) if policy_config else 18.0),
            scale_down_queue_threshold=float(getattr(policy_config, "scale_down_queue_threshold", 4.0) if policy_config else 4.0),
            qos_violation_threshold=float(getattr(policy_config, "qos_violation_threshold", 0.08) if policy_config else 0.08),
            min_instances_per_service=int(getattr(policy_config, "min_instances_per_service", 1) if policy_config else 1),
            max_instances_per_service=int(getattr(policy_config, "max_instances_per_service", 8) if policy_config else 8),
            max_scale_up_per_tick=int(getattr(policy_config, "max_scale_up_per_tick", 1) if policy_config else 1),
            max_scale_down_per_tick=int(getattr(policy_config, "max_scale_down_per_tick", 1) if policy_config else 1),
        )
    if key == "threshold_scaling_with_migration":
        policy_config = config
        return ThresholdScalingWithMigrationPolicy(
            scale_up_queue_threshold=float(getattr(policy_config, "scale_up_queue_threshold", 18.0) if policy_config else 18.0),
            scale_down_queue_threshold=float(getattr(policy_config, "scale_down_queue_threshold", 4.0) if policy_config else 4.0),
            qos_violation_threshold=float(getattr(policy_config, "qos_violation_threshold", 0.08) if policy_config else 0.08),
            min_instances_per_service=int(getattr(policy_config, "min_instances_per_service", 1) if policy_config else 1),
            max_instances_per_service=int(getattr(policy_config, "max_instances_per_service", 8) if policy_config else 8),
            max_scale_up_per_tick=int(getattr(policy_config, "max_scale_up_per_tick", 1) if policy_config else 1),
            max_scale_down_per_tick=int(getattr(policy_config, "max_scale_down_per_tick", 1) if policy_config else 1),
            max_migrations_per_tick=int(getattr(policy_config, "max_migrations_per_tick", 1) if policy_config else 1),
        )
    if key == "greedy_cost":
        policy_config = config
        return GreedyCostPolicy(
            min_instances_per_service=int(getattr(policy_config, "min_instances_per_service", 1) if policy_config else 1),
            max_instances_per_service=int(getattr(policy_config, "max_instances_per_service", 8) if policy_config else 8),
            max_scale_up_per_tick=int(getattr(policy_config, "max_scale_up_per_tick", 1) if policy_config else 1),
            max_scale_down_per_tick=2,
        )
    if key in {"cloud_container_marl_scaling", "cloud_scaling_rl", "container_migration_rl"}:
        policy_config = config or Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=checkpoint_path is None)
        if key == "cloud_container_marl_scaling":
            policy = CloudContainerMARLPolicy(config=policy_config)
        elif key == "cloud_scaling_rl":
            policy = CloudScalingOnlyPolicy(config=policy_config)
        else:
            policy = ContainerMigrationOnlyPolicy(config=policy_config)
        if checkpoint_path is not None:
            policy.load_model(checkpoint_path)
            if hasattr(policy, "set_eval_mode"):
                policy.set_eval_mode(True)
        return policy
    if key == "gma":
        policy_config = config or Chapter4MARLPolicyConfig(dataset_root=Path("data"), force_rule_based=checkpoint_path is None)
        return GMAPolicy(config=policy_config, checkpoint_path=checkpoint_path)
    if key == "trajectory_dependency_hgs":
        policy_config = config
        return TrajectoryDependencyHGSPolicy(
            config=policy_config,
            max_migrations_per_tick=int(getattr(policy_config, "max_migrations_per_tick", 2) if policy_config else 2),
            alpha=float(getattr(policy_config, "td_hgs_alpha", 1.0) if policy_config else 1.0),
            beta=float(getattr(policy_config, "td_hgs_beta", 4.0) if policy_config else 4.0),
            gamma=float(getattr(policy_config, "td_hgs_gamma", 1.0) if policy_config else 1.0),
            hgs_population_size=int(getattr(policy_config, "td_hgs_population_size", 10) if policy_config else 10),
            hgs_max_iterations=int(getattr(policy_config, "td_hgs_max_iterations", 20) if policy_config else 20),
            max_candidates=int(getattr(policy_config, "td_hgs_max_candidates", 20) if policy_config else 20),
        )
    raise KeyError(f"Unknown Chapter 4 policy: {name}")
