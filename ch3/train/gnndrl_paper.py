from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from ch3.algorithms import Chapter3GNNDRLPaperPlacementAlgorithm
from ch3.configs import Chapter3EvaluationConfig, Chapter3GNNDRLPaperConfig
from ch3.eval.evaluator import Chapter3PlacementEvaluator
from ch3.gnndrl_paper import PaperEvalProblem
from ch3.objectives import summary_is_better
from ch3.reports import generate_training_report
from ch3.train.observation import (
    best_eval_episode,
    build_artifacts,
    collect_fieldnames,
    make_eval_history_row,
    make_training_row,
    write_csv_rows,
)
from ch3.train.runtime_checks import ensure_container_scheduler_environment
from ch3.train.seeding import resolve_episode_seed, seed_everything
from foundation.scenes import SceneBuilder
import torch.nn.functional as F

SYSTEM_REWARD_CLIP = 10.0
ALGORITHM_NAME = "gnndrl_paper"


@dataclass(slots=True)
class ActiveDeployment:
    expiry_time: float
    problem: PaperEvalProblem
    assigned_nodes: dict[str, int]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train paper-style GNNDRL for Chapter 3")
    parser.add_argument("--dataset-root", type=Path, default=Path(__file__).resolve().parents[2] / "data")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--train-seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--eval-seeds", nargs="+", type=int, default=[142, 143, 144])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-edge-servers", type=int, default=50)
    parser.add_argument("--num-users", type=int, default=300)
    parser.add_argument("--num-services", type=int, default=12)
    parser.add_argument("--workload-profile", type=str, default="standard")
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parents[2] / "models" / "ch3" / "gnndrl_paper")
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument("--warmup-episodes", type=int, default=10)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--episode-horizon", type=float, default=300.0)
    parser.add_argument("--arrival-rate-lambda", type=float, default=10.0)
    parser.add_argument("--max-training-arrivals", type=int, default=64)
    return parser


def run_training(config: Chapter3GNNDRLPaperConfig, *, skip_runtime_checks: bool = False) -> dict[str, object]:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logger = logging.getLogger("ch3.train.gnndrl_paper")
    env_info = (
        {"env_name": "smoke", "python": "test"}
        if skip_runtime_checks
        else ensure_container_scheduler_environment(required_modules=("torch",))
    )
    run_dir = config.model_dir / datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    builder = SceneBuilder(config.dataset_root)
    master = Chapter3GNNDRLPaperPlacementAlgorithm(config=config)
    master.prepare_episode(scene_seed=config.seed, training=True, episode_index=0)
    master._ensure_networks(num_nodes=config.num_edge_servers)
    optimizer = _create_optimizer(master, config)

    training_rows: list[dict[str, object]] = []
    eval_history_rows: list[dict[str, object]] = []
    best_checkpoint: Path | None = None
    best_checkpoint_path = run_dir / "best.pt"
    last_checkpoint_path = run_dir / "last.pt"
    last_eval_summary: dict[str, object] | None = None
    seed_episode_counts: dict[int, int] = {seed: 0 for seed in config.train_seeds}

    for episode_index in range(config.episodes):
        scene_seed = resolve_episode_seed(config.train_seeds, episode_index)
        seed_episode_counts[scene_seed] = seed_episode_counts.get(scene_seed, 0) + 1
        warmup_active = (episode_index + 1) <= config.warmup_episodes
        worker_rows = []
        for worker_id in range(config.num_workers):
            worker_seed = scene_seed + worker_id * 1000
            seed_everything(worker_seed)
            scene = builder.build(config.to_scene_spec(seed=worker_seed))
            benchmark = master.adapter.build_training_benchmark(scene=scene, benchmark_seed=worker_seed)
            worker = _clone_worker(master=master, config=config, worker_seed=worker_seed, episode_index=episode_index)
            worker_row = _run_worker_round(
                master=master,
                worker=worker,
                scene=scene,
                benchmark=benchmark,
                optimizer=optimizer,
                warmup_active=warmup_active,
            )
            worker_rows.append(worker_row)
            logger.info(
                "episode %s/%s worker=%s train_seed=%s seed_count=%s warmup_active=%s services=%s success_ratio=%.4f reward=%.4f actor_loss=%.4f critic_loss=%.4f",
                episode_index + 1,
                config.episodes,
                worker_id,
                scene_seed,
                seed_episode_counts[scene_seed],
                warmup_active,
                worker_row["num_services"],
                worker_row["success_ratio"],
                worker_row["avg_reward"],
                worker_row["actor_loss"],
                worker_row["critic_loss"],
            )
        episode_row = _aggregate_worker_rows(worker_rows, scene_seed=scene_seed, warmup_active=warmup_active, epsilon=master.epsilon)
        if not warmup_active:
            master.epsilon = max(config.epsilon_min, master.epsilon * config.epsilon_decay)

        eval_ran = False
        if (episode_index + 1) % config.eval_interval == 0:
            eval_ran = True
            eval_summary = _evaluate_algorithm(config=config, algorithm=master, run_dir=run_dir)
            previous_best = master.best_eval_summary
            master.record_eval_summary(eval_summary)
            last_eval_summary = dict(eval_summary)
            eval_history_rows.append(
                make_eval_history_row(
                    episode=episode_index + 1,
                    eval_seeds=config.eval_seeds,
                    eval_summary=eval_summary,
                )
            )
            if summary_is_better(eval_summary, previous_best):
                best_checkpoint = master.save_checkpoint(
                    best_checkpoint_path,
                    optimizer_state=optimizer.state_dict(),
                )

        training_rows.append(
            make_training_row(
                episode_row,
                episode=episode_index + 1,
                algorithm=ALGORITHM_NAME,
                eval_summary=last_eval_summary,
                eval_ran=eval_ran,
            )
        )

    last_checkpoint = master.save_checkpoint(last_checkpoint_path, optimizer_state=optimizer.state_dict())
    metrics_path = write_csv_rows(run_dir / "metrics.csv", training_rows)
    system_metrics_path = write_csv_rows(
        run_dir / "system_metrics.csv",
        training_rows,
        fieldnames=[
            "episode",
            "algorithm",
            "scene_seed",
            "warmup_active",
            "num_workers",
            "avg_reward",
            "success_ratio",
            "resource_utilization",
            "unbalance_degree",
            "actor_loss",
            "critic_loss",
            "epsilon",
            "eval_ran",
        ],
    )
    eval_history_path = write_csv_rows(run_dir / "eval_history.csv", eval_history_rows)
    report_artifacts = generate_training_report(run_dir)
    artifacts = build_artifacts(
        metrics_path=metrics_path,
        system_metrics_path=system_metrics_path,
        eval_history_path=eval_history_path,
        report_artifacts=report_artifacts,
    )
    summary = {
        "algorithm": ALGORITHM_NAME,
        "environment": env_info,
        "best_checkpoint": str(best_checkpoint) if best_checkpoint is not None else None,
        "last_checkpoint": str(last_checkpoint),
        "best_runtime_objective": master.best_eval_runtime_objective,
        "episodes": config.episodes,
        "warmup_episodes": config.warmup_episodes,
        "num_workers": config.num_workers,
        "train_seeds": list(config.train_seeds),
        "eval_seeds": list(config.eval_seeds),
        "seed_episode_counts": {str(seed): count for seed, count in seed_episode_counts.items()},
        "training_rows": training_rows,
        "eval_history_rows": eval_history_rows,
        "artifacts": artifacts,
        "best_eval_summary": master.best_eval_summary,
        "last_eval_summary": last_eval_summary,
        "best_eval_episode": best_eval_episode(eval_history_rows),
        "observation_columns": collect_fieldnames(training_rows),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "run_dir": str(run_dir),
        "summary": summary,
        "artifacts": artifacts,
    }


def _create_optimizer(master: Chapter3GNNDRLPaperPlacementAlgorithm, config: Chapter3GNNDRLPaperConfig):
    torch = __import__("torch")
    return torch.optim.RMSprop(
        list(master.system_encoder.parameters())
        + list(master.service_encoder.parameters())
        + list(master.actor.parameters())
        + list(master.critic.parameters()),
        lr=config.learning_rate,
        alpha=0.99,
        eps=1e-8,
    )


def _evaluate_algorithm(*, config: Chapter3GNNDRLPaperConfig, algorithm: Chapter3GNNDRLPaperPlacementAlgorithm, run_dir: Path) -> dict[str, object]:
    eval_config = Chapter3EvaluationConfig(
        dataset_root=config.dataset_root,
        seed=config.seed,
        num_edge_servers=config.num_edge_servers,
        num_users=config.num_users,
        num_services=config.num_services,
        workload_profile=config.workload_profile,
        arrival_pattern=config.arrival_pattern,
        mobility_enabled=config.mobility_enabled,
        dynamic_user_activity_enabled=config.dynamic_user_activity_enabled,
        episodes=len(config.eval_seeds),
        algorithms=(ALGORITHM_NAME,),
        output_dir=run_dir / "eval",
        output_formats=("json", "csv"),
        scene_seeds=config.eval_seeds,
    )
    return Chapter3PlacementEvaluator(config=eval_config).evaluate(algorithms={ALGORITHM_NAME: algorithm})[0]


def main() -> None:
    args = build_parser().parse_args()
    config = Chapter3GNNDRLPaperConfig(
        dataset_root=args.dataset_root,
        seed=args.seed,
        num_edge_servers=args.num_edge_servers,
        num_users=args.num_users,
        num_services=args.num_services,
        workload_profile=args.workload_profile,
        episodes=args.episodes,
        train_seeds=tuple(args.train_seeds),
        eval_seeds=tuple(args.eval_seeds),
        eval_interval=args.eval_interval,
        warmup_episodes=args.warmup_episodes,
        num_workers=args.num_workers,
        episode_horizon=args.episode_horizon,
        arrival_rate_lambda=args.arrival_rate_lambda,
        max_training_arrivals=args.max_training_arrivals,
        model_dir=args.model_dir,
    )
    payload = run_training(config)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _clone_worker(*, master, config, worker_seed: int, episode_index: int):
    worker = Chapter3GNNDRLPaperPlacementAlgorithm(config=config)
    worker.prepare_episode(scene_seed=worker_seed, training=True, episode_index=episode_index)
    worker._ensure_networks(num_nodes=config.num_edge_servers)
    worker.system_encoder.load_state_dict(master.system_encoder.state_dict())
    worker.service_encoder.load_state_dict(master.service_encoder.state_dict())
    worker.actor.load_state_dict(master.actor.state_dict())
    worker.critic.load_state_dict(master.critic.state_dict())
    worker.epsilon = master.epsilon
    return worker


def _run_worker_round(*, master, worker, scene, benchmark, optimizer, warmup_active: bool) -> dict[str, float | int]:
    torch = __import__("torch")
    remaining_cpu = {node.node_id: float(node.cpu_capacity) for node in benchmark.edge_nodes}
    remaining_storage = {node.node_id: float(node.storage_capacity) for node in benchmark.edge_nodes}
    remaining_bandwidth = worker._build_bandwidth_state(
        PaperEvalProblem(
            fingerprint=benchmark.fingerprint,
            edge_nodes=benchmark.edge_nodes,
            directed_links=benchmark.directed_links,
            fixed_instance_counts={},
            instance_microservices=tuple(),
            invocations=tuple(),
            decoder_order=tuple(),
        )
    )
    active_deployments: list[ActiveDeployment] = []
    transitions = []
    success_count = 0
    reward_sum = 0.0
    utilization_sum = 0.0
    unbalance_sum = 0.0

    for arrival in benchmark.arrivals:
        _release_expired(
            current_time=arrival.arrival_time,
            active_deployments=active_deployments,
            scene=scene,
            remaining_cpu=remaining_cpu,
            remaining_storage=remaining_storage,
            remaining_bandwidth=remaining_bandwidth,
        )
        problem = PaperEvalProblem(
            fingerprint=f"{benchmark.fingerprint}:{arrival.arrival_id}",
            edge_nodes=benchmark.edge_nodes,
            directed_links=benchmark.directed_links,
            fixed_instance_counts={ms.logical_service_id: 1 for ms in arrival.microservices},
            instance_microservices=arrival.microservices,
            invocations=arrival.invocations,
            decoder_order=tuple(ms.instance_id for ms in arrival.microservices),
        )
        system_seq, service_seq, lifetime_tensor, critic_input = worker.build_model_inputs(
            scene=scene,
            problem=problem,
            remaining_cpu=remaining_cpu,
            remaining_storage=remaining_storage,
            remaining_bandwidth=remaining_bandwidth,
            remaining_instances=list(problem.instance_microservices),
            lifetime=arrival.lifetime,
        )
        value = worker.critic(critic_input).squeeze()
        rollout = worker.actor_rollout(
            scene=scene,
            problem=problem,
            remaining_cpu=remaining_cpu,
            remaining_storage=remaining_storage,
            remaining_bandwidth=remaining_bandwidth,
            remaining_instances=list(problem.instance_microservices),
            lifetime=arrival.lifetime,
        )
        outcome = _apply_service_actions(
            worker=worker,
            scene=scene,
            problem=problem,
            actions=rollout["actions"],
            arrival_time=arrival.arrival_time,
            lifetime=arrival.lifetime,
            remaining_cpu=remaining_cpu,
            remaining_storage=remaining_storage,
            remaining_bandwidth=remaining_bandwidth,
            active_deployments=active_deployments,
        )
        reward_sum += outcome["reward"]
        success_count += int(outcome["success"])
        utilization_sum += outcome["resource_utilization"]
        unbalance_sum += outcome["unbalance_degree"]
        transitions.append(
            {
                "value": value,
                "log_prob": rollout["log_prob"],
                "entropy": rollout["entropy"],
                "reward": float(outcome["reward"]),
            }
        )

    actor_loss = torch.tensor(0.0, device=master._device())
    critic_loss = torch.tensor(0.0, device=master._device())
    if transitions:
        advantages, returns = _compute_gae(worker, transitions)
        actor_terms = []
        critic_terms = []
        for transition, advantage, ret in zip(transitions, advantages, returns, strict=True):
            actor_terms.append(-(transition["log_prob"] * advantage.detach() + worker.config.entropy_beta * transition["entropy"]))
            critic_terms.append(F.mse_loss(transition["value"], ret.detach()))
        actor_loss = torch.stack(actor_terms).mean()
        critic_loss = torch.stack(critic_terms).mean()
        if not warmup_active:
            _apply_worker_gradients(master=master, worker=worker, actor_loss=actor_loss, critic_loss=critic_loss, optimizer=optimizer)

    total_services = max(len(benchmark.arrivals), 1)
    return {
        "num_services": len(benchmark.arrivals),
        "success_ratio": success_count / total_services,
        "avg_reward": reward_sum / total_services,
        "resource_utilization": utilization_sum / total_services,
        "unbalance_degree": unbalance_sum / total_services,
        "actor_loss": float(actor_loss.detach().cpu().item()),
        "critic_loss": float(critic_loss.detach().cpu().item()),
    }


def _compute_gae(worker, transitions):
    torch = __import__("torch")
    advantages = [torch.tensor(0.0, device=worker._device()) for _ in transitions]
    returns = [torch.tensor(0.0, device=worker._device()) for _ in transitions]
    for index in range(len(transitions) - 1, -1, -1):
        advantage = torch.tensor(0.0, device=worker._device())
        factor = 1.0
        for offset in range(worker.config.gae_k):
            current = index + offset
            if current >= len(transitions):
                break
            next_value = transitions[current + 1]["value"] if current + 1 < len(transitions) else torch.tensor(0.0, device=worker._device())
            delta = transitions[current]["reward"] + worker.config.gamma * next_value - transitions[current]["value"]
            advantage = advantage + factor * delta
            factor *= worker.config.gamma * worker.config.gae_lambda
        advantages[index] = advantage
        returns[index] = advantage + transitions[index]["value"]
    return advantages, returns


def _apply_worker_gradients(*, master, worker, actor_loss, critic_loss, optimizer) -> None:
    optimizer.zero_grad()
    for module in (worker.system_encoder, worker.service_encoder, worker.actor, worker.critic):
        module.zero_grad()
    total_loss = actor_loss + critic_loss
    total_loss.backward()
    master_modules = [master.system_encoder, master.service_encoder, master.actor, master.critic]
    worker_modules = [worker.system_encoder, worker.service_encoder, worker.actor, worker.critic]
    for master_module, worker_module in zip(master_modules, worker_modules, strict=True):
        for master_param, worker_param in zip(master_module.parameters(), worker_module.parameters(), strict=True):
            master_param.grad = None if worker_param.grad is None else worker_param.grad.detach().clone()
    optimizer.step()


def _apply_service_actions(
    *,
    worker,
    scene,
    problem,
    actions: list[int],
    arrival_time: float,
    lifetime: float,
    remaining_cpu: dict[int, float],
    remaining_storage: dict[int, float],
    remaining_bandwidth: dict[tuple[int, int], float],
    active_deployments: list[ActiveDeployment],
) -> dict[str, float | bool]:
    temp_cpu = dict(remaining_cpu)
    temp_storage = dict(remaining_storage)
    temp_bandwidth = dict(remaining_bandwidth)
    placed_counts = Counter()
    assigned_nodes: dict[str, int] = {}
    path_cache: dict[tuple[int, int], tuple[int, ...]] = {}

    success = True
    for instance, node_id in zip(problem.instance_microservices, actions, strict=True):
        valid_mask = worker._valid_mask(
            scene=scene,
            problem=problem,
            instance=instance,
            remaining_cpu=temp_cpu,
            remaining_storage=temp_storage,
            placed_counts=placed_counts,
            remaining_bandwidth=temp_bandwidth,
            assigned_nodes=assigned_nodes,
            path_cache=path_cache,
        )
        if node_id >= len(valid_mask) or valid_mask[node_id] == 0:
            success = False
            break
        worker._apply_instance_placement(
            scene=scene,
            problem=problem,
            instance=instance,
            node_id=node_id,
            remaining_cpu=temp_cpu,
            remaining_storage=temp_storage,
            placed_counts=placed_counts,
            remaining_bandwidth=temp_bandwidth,
            assigned_nodes=assigned_nodes,
            path_cache=path_cache,
        )

    reward = _compute_system_reward(
        benchmark_edge_nodes=problem.edge_nodes,
        directed_links=problem.directed_links,
        remaining_cpu=temp_cpu if success else remaining_cpu,
        remaining_storage=temp_storage if success else remaining_storage,
        remaining_bandwidth=temp_bandwidth if success else remaining_bandwidth,
        problem=problem,
        lifetime=lifetime,
        config=worker.config,
        success=success,
    )

    if success:
        remaining_cpu.update(temp_cpu)
        remaining_storage.update(temp_storage)
        remaining_bandwidth.update(temp_bandwidth)
        active_deployments.append(
            ActiveDeployment(
                expiry_time=arrival_time + lifetime,
                problem=problem,
                assigned_nodes=assigned_nodes,
            )
        )
    return reward


def _release_expired(*, current_time: float, active_deployments: list[ActiveDeployment], scene, remaining_cpu, remaining_storage, remaining_bandwidth) -> None:
    path_cache: dict[tuple[int, int], tuple[int, ...]] = {}
    keep = []
    instance_lookup = {}
    for deployment in active_deployments:
        if deployment.expiry_time > current_time:
            keep.append(deployment)
            continue
        instance_lookup = {instance.instance_id: instance for instance in deployment.problem.instance_microservices}
        for instance_id, node_id in deployment.assigned_nodes.items():
            instance = instance_lookup[instance_id]
            remaining_cpu[node_id] += instance.cpu_demand
            remaining_storage[node_id] += instance.storage_demand
        for invocation in deployment.problem.invocations:
            src_node_id = deployment.assigned_nodes[invocation.src_instance_id]
            dst_node_id = deployment.assigned_nodes[invocation.dst_instance_id]
            if src_node_id == dst_node_id:
                continue
            path = Chapter3GNNDRLPaperPlacementAlgorithm._shortest_path(scene, src_node_id, dst_node_id, path_cache)
            for left, right in zip(path[:-1], path[1:], strict=True):
                remaining_bandwidth[(left, right)] += invocation.bandwidth_demand
    active_deployments[:] = keep


def _compute_system_reward(*, benchmark_edge_nodes, directed_links, remaining_cpu, remaining_storage, remaining_bandwidth, problem, lifetime, config, success: bool) -> dict[str, float | bool]:
    cpu_variance, storage_variance = _node_utilization_variance(benchmark_edge_nodes, remaining_cpu, remaining_storage)
    unbalance_degree = (
        config.load_balance_coefficients[0] * cpu_variance
        + config.load_balance_coefficients[1] * storage_variance
    )
    link_utilization = _mean_link_utilization(directed_links, remaining_bandwidth)
    resource_utilization = _resource_utilization(benchmark_edge_nodes, remaining_cpu, remaining_storage)
    if success:
        raw_reward = 4.0 * resource_utilization - 2.0 * unbalance_degree - link_utilization
    else:
        raw_reward = -2.0 - 2.0 * unbalance_degree - link_utilization
    reward_value = float(np.clip(raw_reward, -SYSTEM_REWARD_CLIP, SYSTEM_REWARD_CLIP))
    return {
        "reward": float(reward_value),
        "success": success,
        "resource_utilization": resource_utilization,
        "unbalance_degree": unbalance_degree,
    }


def _node_utilization_variance(edge_nodes, remaining_cpu, remaining_storage):
    cpu_ratios = []
    storage_ratios = []
    for node in edge_nodes:
        cpu_ratios.append(1.0 - remaining_cpu[node.node_id] / max(node.cpu_capacity, 1))
        storage_ratios.append(1.0 - remaining_storage[node.node_id] / max(node.storage_capacity, 1))
    return float(np.var(cpu_ratios or [0.0])), float(np.var(storage_ratios or [0.0]))


def _resource_utilization(edge_nodes, remaining_cpu, remaining_storage) -> float:
    total_cpu = sum(node.cpu_capacity for node in edge_nodes)
    total_storage = sum(node.storage_capacity for node in edge_nodes)
    used_cpu = sum(node.cpu_capacity - remaining_cpu[node.node_id] for node in edge_nodes)
    used_storage = sum(node.storage_capacity - remaining_storage[node.node_id] for node in edge_nodes)
    return float((used_cpu + used_storage) / max(total_cpu + total_storage, 1))


def _mean_link_utilization(directed_links, remaining_bandwidth) -> float:
    if not directed_links:
        return 0.0
    ratios = [
        1.0 - remaining_bandwidth[(link.src_node_id, link.dst_node_id)] / max(link.bandwidth_capacity, 1)
        for link in directed_links
    ]
    return float(np.mean(ratios))


def _aggregate_worker_rows(worker_rows, *, scene_seed: int, warmup_active: bool, epsilon: float) -> dict[str, float | int | bool]:
    return {
        "scene_seed": scene_seed,
        "warmup_active": warmup_active,
        "num_workers": len(worker_rows),
        "avg_reward": float(np.mean([row["avg_reward"] for row in worker_rows])),
        "success_ratio": float(np.mean([row["success_ratio"] for row in worker_rows])),
        "resource_utilization": float(np.mean([row["resource_utilization"] for row in worker_rows])),
        "unbalance_degree": float(np.mean([row["unbalance_degree"] for row in worker_rows])),
        "actor_loss": float(np.mean([row["actor_loss"] for row in worker_rows])),
        "critic_loss": float(np.mean([row["critic_loss"] for row in worker_rows])),
        "epsilon": epsilon,
    }


if __name__ == "__main__":
    main()
