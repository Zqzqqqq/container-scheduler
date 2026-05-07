"""GMA scaling agent: ECCN + SCPN, outputs ReconfigurationActions (scale up/down only)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from foundation.contracts.runtime import ReconfigurationAction, ReconfigurationActionType

from ch4.algorithms.gma.graph_utils import build_graph, get_node_order
from ch4.algorithms.gma.features import build_node_feature_matrix
from ch4.algorithms.gma.eccn import ECCN
from ch4.algorithms.gma.scpn import SCPN, SCPNTransition

try:
    import torch
    TORCH_AVAILABLE = True
except Exception:
    torch = None
    TORCH_AVAILABLE = False


def _select_scale_down_instance_on_node(service_id: str, node_id: int, state: Any) -> int | None:
    candidates = [
        obs for obs in state.snapshot.instances.values()
        if obs.service_id == service_id and obs.node_id == node_id
    ]
    if not candidates:
        return None
    node_service_counts: dict[int, int] = {}
    for c in state.snapshot.instances.values():
        if c.service_id == service_id:
            node_service_counts[c.node_id] = node_service_counts.get(c.node_id, 0) + 1

    def eviction_score(item):
        colocated = node_service_counts.get(item.node_id, 0)
        layer_redundancy = 1.0 if colocated > 1 else 0.0
        return (item.queue_length, item.active_requests, -layer_redundancy, item.instance_id)

    return int(min(candidates, key=eviction_score).instance_id)


class GMAScalingAgent:
    """
    GMA scaling-only agent: graph + node features -> ECCN -> per-node obs -> SCPN -> discrete actions -> ReconfigurationAction.
    No migration. Compatible with Chapter4RuntimeController (decide/update/reset/set_eval_mode).
    """

    ACTION_NOOP = 0
    # 1 .. num_services = scale_up for service_i
    # num_services+1 .. 2*num_services = scale_down for service_i

    def __init__(self, *, config: Any):
        self.config = config
        self.evaluation_mode = False
        self._node_ids: list[int] = []
        self._service_ids: list[str] = []
        self._eccn: ECCN | None = None
        self._scpn: SCPN | None = None
        self._last_s_all: np.ndarray | None = None
        self._last_a_all: np.ndarray | None = None
        self._last_s_global: np.ndarray | None = None
        self._last_node_ids: list[int] | None = None
        self._action_priorities: dict[tuple[str, int, int], float] = {}
        self._device = torch.device("cuda" if TORCH_AVAILABLE and torch.cuda.is_available() else "cpu") if TORCH_AVAILABLE else None
        self._pending_checkpoint: dict | None = None

    def _get_service_ids(self, context: Any) -> list[str]:
        services = getattr(context.runtime.scene, "services", None) or ()
        return sorted(getattr(s, "service_id", "") for s in services) if services else []

    def _ensure_networks(self, context: Any, state: Any) -> None:
        if not TORCH_AVAILABLE:
            return
        node_ids = get_node_order(context)
        if not node_ids:
            return
        service_ids = self._get_service_ids(context)
        num_svc = max(len(service_ids), 1)
        x = build_node_feature_matrix(state, context, config=self.config, num_services=num_svc)
        if x.size == 0:
            return
        F = x.shape[1]
        eccn_out_dim = 32
        per_node_obs_dim = F + eccn_out_dim
        action_dim = 1 + 2 * num_svc
        max_nodes = max(len(node_ids), 64)
        if self._eccn is None:
            self._eccn = ECCN(
                input_dim=F,
                hidden_dim=64,
                output_dim=eccn_out_dim,
                K=3,
                num_layers=2,
            ).to(self._device)
            self._scpn = SCPN(
                per_node_obs_dim=per_node_obs_dim,
                action_dim=action_dim,
                hidden_dim=int(getattr(self.config, "hidden_dim", 128)),
                max_nodes=max(max_nodes, 64),
                gamma=float(getattr(self.config, "central_gamma", 0.95)),
                lambda_reward=float(getattr(self.config, "gma_lambda_reward", 1.0)),
                tau_soft=0.01,
                lr_actor=float(getattr(self.config, "learning_rate", 5e-5)) * 0.5,
                lr_critic=float(getattr(self.config, "learning_rate", 5e-5)),
                replay_capacity=int(getattr(self.config, "replay_buffer_size", 5_000)),
                batch_size=int(getattr(self.config, "batch_size", 64)),
            )
            if self._device is not None:
                self._scpn.actor.to(self._device)
                self._scpn.critic.to(self._device)
                self._scpn.actor_target.to(self._device)
                self._scpn.critic_target.to(self._device)
        self._node_ids = node_ids
        self._service_ids = service_ids
        if self._pending_checkpoint is not None:
            self._apply_checkpoint(self._pending_checkpoint)
            self._pending_checkpoint = None

    def _build_per_node_obs(self, state: Any, context: Any, x: np.ndarray, eccn_embed: np.ndarray) -> np.ndarray:
        """x (N, F), eccn_embed (N, E). Return (N, F+E)."""
        return np.concatenate([x, eccn_embed], axis=-1).astype(np.float32)

    def _build_mask(self, state: Any, context: Any, node_ids: list[int]) -> np.ndarray:
        """(N, action_dim). 1 = valid, 0 = invalid."""
        num_svc = len(self._service_ids)
        action_dim = 1 + 2 * num_svc
        N = len(node_ids)
        mask = np.zeros((N, action_dim), dtype=np.float32)
        snapshot = getattr(state, "snapshot", None)
        nodes_snap = getattr(snapshot, "nodes", {}) if snapshot else {}
        instances_snap = getattr(snapshot, "instances", {}) if snapshot else {}
        service_instances = getattr(state, "service_instances", {}) or {}
        max_inst = int(getattr(self.config, "max_instances_per_service", 8))
        min_inst = int(getattr(self.config, "min_instances_per_service", 1))

        on_node: dict[int, dict[str, int]] = {}
        for inst in instances_snap.values():
            nid_inst = int(inst.node_id)
            sid_inst = str(inst.service_id)
            on_node.setdefault(nid_inst, {})
            on_node[nid_inst][sid_inst] = on_node[nid_inst].get(sid_inst, 0) + 1

        for i, nid in enumerate(node_ids):
            mask[i, self.ACTION_NOOP] = 1.0
            node_obs = nodes_snap.get(nid)
            headroom = float(getattr(node_obs, "headroom", 0.0) or 0.0) if node_obs else 0.0
            node_svc = on_node.get(nid, {})
            for s_idx, sid in enumerate(self._service_ids):
                cur = int(service_instances.get(sid, 0))
                on_this = node_svc.get(sid, 0)
                if cur < max_inst and headroom > 0.0:
                    mask[i, 1 + s_idx] = 1.0
                if cur > min_inst and on_this > 0:
                    mask[i, 1 + num_svc + s_idx] = 1.0
        return mask

    def decide(self, state: Any, context: Any) -> tuple[ReconfigurationAction, ...]:
        self._ensure_networks(context, state)
        node_ids = get_node_order(context)
        if not node_ids or self._eccn is None or self._scpn is None:
            return ()
        if getattr(self.config, "force_rule_based", False):
            return self._rule_based_actions(state, context)

        num_svc = len(self._service_ids)
        x = build_node_feature_matrix(state, context, config=self.config, num_services=num_svc)
        if x.shape[0] != len(node_ids):
            return ()
        A, D, L, L_tilde, _ = build_graph(context, state=state)
        L_t = torch.as_tensor(L_tilde, dtype=torch.float32, device=self._device)
        x_t = torch.as_tensor(x, dtype=torch.float32, device=self._device)
        with torch.no_grad():
            eccn_embed = self._eccn(x_t, L_t)
            eccn_embed = eccn_embed.cpu().numpy()
        s_all = self._build_per_node_obs(state, context, x, eccn_embed)
        mask = self._build_mask(state, context, node_ids)
        a_all = self._scpn.sample_actions(
            s_all,
            mask,
            device=self._device,
            eval_mode=self.evaluation_mode,
            tau=0.5,
        )
        self._last_s_all = s_all.copy()
        self._last_a_all = a_all.copy()
        self._last_s_global = np.mean(s_all, axis=0).astype(np.float32)
        self._last_node_ids = list(node_ids)

        actions = []
        self._action_priorities.clear()
        for i, nid in enumerate(node_ids):
            aidx = int(a_all[i]) if i < len(a_all) else self.ACTION_NOOP
            if aidx == self.ACTION_NOOP:
                continue
            if aidx >= 1 and aidx <= num_svc:
                sid = self._service_ids[aidx - 1]
                actions.append(
                    ReconfigurationAction(
                        action_type=ReconfigurationActionType.SCALE_UP,
                        service_id=sid,
                        target_node_id=nid,
                        num_instances=1,
                    )
                )
                self._action_priorities[(sid, nid, 1)] = 1.0
            elif aidx > num_svc and aidx <= 2 * num_svc:
                sid = self._service_ids[aidx - 1 - num_svc]
                inst_id = _select_scale_down_instance_on_node(sid, nid, state)
                if inst_id is not None:
                    actions.append(
                        ReconfigurationAction(
                            action_type=ReconfigurationActionType.SCALE_DOWN,
                            service_id=sid,
                            instance_id=inst_id,
                            source_node_id=nid,
                        )
                    )
                    self._action_priorities[(sid, nid, -1)] = 1.0
        actions = self._limit_actions(actions)
        return tuple(actions)

    def _limit_actions(self, actions: list[ReconfigurationAction]) -> list[ReconfigurationAction]:
        max_up = int(getattr(self.config, "max_scale_up_per_tick", 1))
        max_down = int(getattr(self.config, "max_scale_down_per_tick", 2))
        up = [a for a in actions if a.action_type == ReconfigurationActionType.SCALE_UP]
        down = [a for a in actions if a.action_type == ReconfigurationActionType.SCALE_DOWN]
        up = sorted(up, key=lambda a: self._action_priorities.get((a.service_id or "", a.target_node_id or 0, 1), 0.0), reverse=True)[:max_up]
        down = sorted(down, key=lambda a: self._action_priorities.get((a.service_id or "", a.source_node_id or 0, -1), 0.0), reverse=True)[:max_down]
        return up + down

    def _rule_based_actions(self, state: Any, context: Any) -> tuple[ReconfigurationAction, ...]:
        from ch4.algorithms.central_agent import CentralCapacityAgent
        central = CentralCapacityAgent(config=self.config)
        return tuple(central._rule_based_actions(state, context))

    def update(self, state: Any, actions: Any, reward: float, next_state: Any, done: bool, context: Any = None, **kwargs: Any) -> None:
        if context is None or self._last_s_all is None or self._last_a_all is None or self._last_node_ids is None:
            return
        if self._scpn is None:
            return
        node_ids = get_node_order(context)
        if not node_ids or len(node_ids) != len(self._last_node_ids):
            return
        num_svc = len(self._get_service_ids(context))
        x_next = build_node_feature_matrix(next_state, context, config=self.config, num_services=num_svc)
        if x_next.shape[0] != len(node_ids):
            return
        A, D, L, L_tilde, _ = build_graph(context, state=next_state)
        if TORCH_AVAILABLE and self._eccn is not None:
            L_t = torch.as_tensor(L_tilde, dtype=torch.float32, device=self._device)
            x_t = torch.as_tensor(x_next, dtype=torch.float32, device=self._device)
            with torch.no_grad():
                eccn_next = self._eccn(x_t, L_t).cpu().numpy()
        else:
            eccn_next = np.zeros((x_next.shape[0], 32), dtype=np.float32)
        s_all_next = self._build_per_node_obs(next_state, context, x_next, eccn_next)
        s_global_next = np.mean(s_all_next, axis=0).astype(np.float32)
        if isinstance(reward, dict):
            r = float(reward.get("team_reward", reward.get("cloud_reward", 0.0)))
        else:
            r = float(reward)
        t = SCPNTransition(
            s_global=self._last_s_global,
            s_all=self._last_s_all,
            a_all=self._last_a_all,
            r=r,
            s_global_next=s_global_next,
            s_all_next=s_all_next,
            done=bool(done),
        )
        self._scpn.store(t)
        if self._scpn.can_train():
            self._scpn.train_step(device=self._device)

    def reset(self) -> None:
        self._last_s_all = None
        self._last_a_all = None
        self._last_s_global = None
        self._last_node_ids = None
        self._action_priorities.clear()
        if self._scpn is not None:
            self._scpn.reset_buffer()

    def set_eval_mode(self, enabled: bool = True) -> None:
        self.evaluation_mode = bool(enabled)

    def save_model(self, path: Path) -> None:
        if not TORCH_AVAILABLE or self._eccn is None or self._scpn is None:
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "eccn": self._eccn.state_dict(),
            "scpn_actor": self._scpn.actor.state_dict(),
            "scpn_critic": self._scpn.critic.state_dict(),
        }, p)

    def load_model(self, path: Path) -> None:
        if not TORCH_AVAILABLE:
            return
        p = Path(path)
        if not p.exists():
            return
        ckpt = torch.load(p, map_location="cpu")
        if self._eccn is not None and self._scpn is not None:
            self._apply_checkpoint(ckpt)
        else:
            self._pending_checkpoint = ckpt

    def _apply_checkpoint(self, ckpt: dict) -> None:
        if self._eccn is not None and "eccn" in ckpt:
            try:
                self._eccn.load_state_dict(ckpt["eccn"])
            except RuntimeError:
                pass
        if self._scpn is not None:
            if "scpn_actor" in ckpt:
                try:
                    self._scpn.actor.load_state_dict(ckpt["scpn_actor"])
                except RuntimeError:
                    pass
            if "scpn_critic" in ckpt:
                try:
                    self._scpn.critic.load_state_dict(ckpt["scpn_critic"])
                except RuntimeError:
                    pass
