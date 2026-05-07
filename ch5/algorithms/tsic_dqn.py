"""TSIC with Double DQN (Mou et al.): Algorithm 1 + Algorithm 2 + Algorithm 3 loop (discrete Ch5 mapping).

**答辩/审查**：逐项对应关系见 ``docs/ch5-paper-code-traceability.md``（文件名与公式编号）。

Mapped to Chapter 5 static layer caching:
- State / action spaces are **discrete summaries** of RobustLayerProblem (bounded N_MAX, L_MAX).
- Micro-simulator: scheduling delay (Eq. 11 spirit), caching with **Algorithm 2** (Eqs. 19–20).
- Training: **D_s** / **D_c** split, **Eq. (18)** Double-Q targets, target net period = VI-A,
  **D_c** uses **T_c-step deferred reward** (Eq. 15 structure; not socket-async).
- Replans with **Q_cache** over feasible pushes; scheduling fixed by ``RobustLayerProblem`` topology.

This is **not** the Docker/Raspberry testbed or the paper's exact DNN shape; the **control skeleton**
matches Algorithms 1–3 and VI-A hyperparameters where noted below.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from ch5.algorithms.robust_layer_game import (
    LayerPlan,
    RobustLayerGame,
    RobustLayerProblem,
    _PlannerState,
    _candidate_layers_from_neighbors,
)

# --- Paper VI-A (Table / text) — names kept for traceability ---
PAPER_EPSILON = 0.5  # VI-A: ε in ε-greedy (we decay from this for exploration anneal)
PAPER_GAMMA = 0.5  # Eq. (6) discount γ
PAPER_TARGET_NETWORK_UPDATE = 5  # Alg.3 line 17–18: sync target every 5 steps
PAPER_CACHING_UPDATE_PERIOD = 10  # VI-A: CachingUpdate = 10 (deferred r^c window, Eq.15 structure)

# --- Runtime (smaller than a full paper run for CI / quick experiments) ---
EPSILON_START = PAPER_EPSILON
EPSILON_END = 0.05
GAMMA = PAPER_GAMMA
LR = 0.005
TARGET_SYNC = PAPER_TARGET_NETWORK_UPDATE
BATCH = 48
MEM_CAP = 8000
TRAIN_EPISODES = 20
STEPS_PER_EPISODE = 100
HIDDEN = 64
N_MAX = 14
L_MAX = 24


def double_q_learning_target_eq18(
    reward: float,
    done: bool,
    q_next_online: np.ndarray,
    q_next_target: np.ndarray,
    gamma: float,
) -> float:
    """Bellman target with **Double Q-learning** (paper Eq. (18)).

    a* = argmax_a Q(s', a; θ)
    y = r + γ Q(s', a*; θ')
    """
    if done:
        return float(reward)
    a_star = int(np.argmax(q_next_online))
    return float(reward + gamma * q_next_target[a_star])


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float64)


@dataclass
class ReplayBuffer:
    storage: List[Tuple[np.ndarray, int, float, np.ndarray, bool]]

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.storage = []
        self._i = 0

    def push(self, s: np.ndarray, a: int, r: float, s2: np.ndarray, done: bool) -> None:
        tup = (s.astype(np.float64), int(a), float(r), s2.astype(np.float64), bool(done))
        if len(self.storage) < self.capacity:
            self.storage.append(tup)
        else:
            self.storage[self._i] = tup
            self._i = (self._i + 1) % self.capacity

    def sample(self, n: int, rng: random.Random) -> List[Tuple[np.ndarray, int, float, np.ndarray, bool]]:
        if len(self.storage) < n:
            return []
        idx = [rng.randrange(0, len(self.storage)) for _ in range(n)]
        return [self.storage[i] for i in idx]


class DoubleSharedDQN:
    """Shared trunk + scheduling head + caching head (state-sharing multi-action, paper Fig.1)."""

    def __init__(self, state_dim: int, n_sched: int, n_cache: int, rng: np.random.Generator) -> None:
        self.state_dim = state_dim
        self.n_sched = n_sched
        self.n_cache = n_cache
        scale = math.sqrt(2.0 / max(state_dim, 1))
        self.W1 = rng.normal(0.0, scale, (state_dim, HIDDEN))
        self.b1 = np.zeros(HIDDEN)
        self.W2 = rng.normal(0.0, math.sqrt(2.0 / HIDDEN), (HIDDEN, HIDDEN))
        self.b2 = np.zeros(HIDDEN)
        self.Ws = rng.normal(0.0, math.sqrt(2.0 / HIDDEN), (HIDDEN, n_sched))
        self.bs = np.zeros(n_sched)
        self.Wc = rng.normal(0.0, math.sqrt(2.0 / HIDDEN), (HIDDEN, n_cache))
        self.bc = np.zeros(n_cache)
        self._target_copy()

    def _target_copy(self) -> None:
        self.W1_t = self.W1.copy()
        self.b1_t = self.b1.copy()
        self.W2_t = self.W2.copy()
        self.b2_t = self.b2.copy()
        self.Ws_t = self.Ws.copy()
        self.bs_t = self.bs.copy()
        self.Wc_t = self.Wc.copy()
        self.bc_t = self.bc.copy()

    def forward(
        self,
        s: np.ndarray,
        online: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if s.ndim == 1:
            s = s.reshape(1, -1)
        if online:
            W1, b1, W2, b2, Ws, bs, Wc, bc = (
                self.W1,
                self.b1,
                self.W2,
                self.b2,
                self.Ws,
                self.bs,
                self.Wc,
                self.bc,
            )
        else:
            W1, b1, W2, b2, Ws, bs, Wc, bc = (
                self.W1_t,
                self.b1_t,
                self.W2_t,
                self.b2_t,
                self.Ws_t,
                self.bs_t,
                self.Wc_t,
                self.bc_t,
            )
        z1 = s @ W1 + b1
        h1 = _relu(z1)
        z2 = h1 @ W2 + b2
        h2 = _relu(z2)
        qs = h2 @ Ws + bs
        qc = h2 @ Wc + bc
        return qs.reshape(-1), qc.reshape(-1), h2

    def train_step_sched(
        self,
        batch: Sequence[Tuple[np.ndarray, int, float, np.ndarray, bool]],
        lr: float,
    ) -> float:
        loss_acc = 0.0
        for s, a, r, s2, done in batch:
            qs, _, _ = self.forward(s, online=True)
            qs2_on, _, _ = self.forward(s2, online=True)
            qs2_tg, _, _ = self.forward(s2, online=False)
            # Eq. (18): y = r + γ Q_target(s', argmax Q_online(s',·))
            y = double_q_learning_target_eq18(r, done, qs2_on, qs2_tg, GAMMA)
            td = float(qs[a]) - y
            loss_acc += 0.5 * td * td
            self._backprop_sched(s, a, td, lr)
        return loss_acc / max(len(batch), 1)

    def train_step_cache(
        self,
        batch: Sequence[Tuple[np.ndarray, int, float, np.ndarray, bool]],
        lr: float,
    ) -> float:
        loss_acc = 0.0
        for s, a, r, s2, done in batch:
            _, qc, _ = self.forward(s, online=True)
            _, qc2_on, _ = self.forward(s2, online=True)
            _, qc2_tg, _ = self.forward(s2, online=False)
            y = double_q_learning_target_eq18(r, done, qc2_on, qc2_tg, GAMMA)
            td = float(qc[a]) - y
            loss_acc += 0.5 * td * td
            self._backprop_cache(s, a, td, lr)
        return loss_acc / max(len(batch), 1)

    def _backprop_sched(self, s: np.ndarray, a: int, td: float, lr: float) -> None:
        s = s.reshape(1, -1)
        z1 = s @ self.W1 + self.b1
        h1 = _relu(z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = _relu(z2)
        qs = h2 @ self.Ws + self.bs
        dqs = np.zeros_like(qs)
        dqs[0, a] = td
        d_h2 = dqs @ self.Ws.T
        d_h2 *= _relu_grad(z2)
        dW2 = h1.T @ d_h2
        db2 = d_h2.sum(axis=0)
        d_h1 = d_h2 @ self.W2.T
        d_h1 *= _relu_grad(z1)
        dW1 = s.T @ d_h1
        db1 = d_h1.sum(axis=0)
        dWs = h2.T @ dqs
        dbs = dqs.sum(axis=0)
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.Ws -= lr * dWs
        self.bs -= lr * dbs

    def _backprop_cache(self, s: np.ndarray, a: int, td: float, lr: float) -> None:
        s = s.reshape(1, -1)
        z1 = s @ self.W1 + self.b1
        h1 = _relu(z1)
        z2 = h1 @ self.W2 + self.b2
        h2 = _relu(z2)
        qc = h2 @ self.Wc + self.bc
        dqc = np.zeros_like(qc)
        dqc[0, a] = td
        d_h2 = dqc @ self.Wc.T
        d_h2 *= _relu_grad(z2)
        dW2 = h1.T @ d_h2
        db2 = d_h2.sum(axis=0)
        d_h1 = d_h2 @ self.W2.T
        d_h1 *= _relu_grad(z1)
        dW1 = s.T @ d_h1
        db1 = d_h1.sum(axis=0)
        dWc = h2.T @ dqc
        dbc = dqc.sum(axis=0)
        self.W2 -= lr * dW2
        self.b2 -= lr * db2
        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.Wc -= lr * dWc
        self.bc -= lr * dbc


class TSICMicroEnv:
    """Discrete edge simulator for joint scheduling + caching (paper Sec. III–IV, simplified)."""

    def __init__(self, problem: RobustLayerProblem, node_ids: List[int], layer_ids: List[str], seed: int) -> None:
        self.problem = problem
        self.node_ids = node_ids
        self.layer_ids = layer_ids
        self.layer_index = {lid: i for i, lid in enumerate(layer_ids)}
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        max_sz = max(problem.layer_sizes.values()) if problem.layer_sizes else 1
        self._size_norm = {lid: problem.layer_sizes.get(lid, 0) / max_sz for lid in layer_ids}
        self.services = list(problem.services.values())
        weights = [max(s.popularity, s.weight, 0.01) for s in self.services]
        sw = sum(weights)
        self._svc_prob = [w / sw for w in weights]
        self._window_req: Dict[Tuple[int, str], float] = {}
        self._frozen_window_req: Dict[Tuple[int, str], float] = {}
        self.reset()

    def reset(self) -> np.ndarray:
        self.cache: Dict[int, Set[str]] = {}
        self.freq: Dict[Tuple[int, str], float] = {}
        self.cpu: Dict[int, float] = {}
        self.storage_cap: Dict[int, float] = {}
        for nid in self.node_ids:
            node = self.problem.nodes[nid]
            self.cache[nid] = set(node.initial_cached_layers) & set(self.layer_ids)
            self.cpu[nid] = max(float(node.free_cpu), 0.1)
            cap = max(float(node.cache_capacity), 1.0)
            self.storage_cap[nid] = cap
            for lid in self.cache[nid]:
                self.freq[(nid, lid)] = self.freq.get((nid, lid), 0.0) + 1.0
        self._window_req.clear()
        self._frozen_window_req.clear()
        self._normalize_storage()
        return self._state(None)

    def decode_cache_action(self, a_cache: int) -> Optional[Tuple[int, str]]:
        n_cache_actions = len(self.layer_ids) * len(self.node_ids) + 1
        if a_cache <= 0 or a_cache >= n_cache_actions:
            return None
        flat = a_cache - 1
        li = flat // len(self.node_ids)
        ni = flat % len(self.node_ids)
        if 0 <= li < len(self.layer_ids) and 0 <= ni < len(self.node_ids):
            return self.node_ids[ni], self.layer_ids[li]
        return None

    def record_task_layer_demand(self, node_id: int, rep_layer: str) -> None:
        """Count requests for (node, image) in the current T_c window (proxy for Eq. 7 / g matrix)."""
        self._window_req[(node_id, rep_layer)] = self._window_req.get((node_id, rep_layer), 0.0) + 1.0

    def freeze_popularity_window(self) -> None:
        """Freeze counts so deferred caching rewards (Eq. 15) can be computed."""
        self._frozen_window_req = dict(self._window_req)
        self._window_req.clear()

    def deferred_cache_reward(self, a_cache: int) -> float:
        """Paper Eq. (15) structure: reward from accumulated popularity on chosen (m,n) over last window."""
        dec = self.decode_cache_action(a_cache)
        if dec is None:
            return 0.0
        tn, lid = dec
        hits = self._frozen_window_req.get((tn, lid), 0.0)
        return 0.06 * hits

    def _normalize_storage(self) -> None:
        for nid in self.node_ids:
            used = sum(self._size_norm.get(l, 0.0) for l in self.cache[nid])
            if used > self.storage_cap[nid] + 1e-6:
                self._evict_until_fit(nid)

    def _evict_until_fit(self, nid: int) -> None:
        """Algorithm 2: remove minimal h = f*z until budget fits."""
        while True:
            used = sum(self._size_norm.get(l, 0.0) for l in self.cache[nid])
            if used <= self.storage_cap[nid] + 1e-9:
                return
            best_l = None
            best_h = float("inf")
            for lid in list(self.cache[nid]):
                if lid in self.problem.resident_layers(nid):
                    continue
                f = self.freq.get((nid, lid), 1e-9)
                z = max(self._size_norm.get(lid, 0.0), 1e-9)
                h = f * z
                if h < best_h:
                    best_h = h
                    best_l = lid
            if best_l is None:
                return
            self.cache[nid].discard(best_l)

    def _state(self, svc_idx: Optional[int]) -> np.ndarray:
        dim = len(self.node_ids) * 3 + len(self.layer_ids) + 1
        vec = np.zeros(dim, dtype=np.float64)
        off = 0
        for nid in self.node_ids:
            used = sum(self._size_norm.get(l, 0.0) for l in self.cache[nid])
            vec[off] = 1.0 - min(used / max(self.storage_cap[nid], 1e-6), 1.0)
            vec[off + 1] = min(self.cpu[nid] / 10.0, 1.0)
            vec[off + 2] = len(self.cache[nid]) / max(len(self.layer_ids), 1)
            off += 3
        pop = np.zeros(len(self.layer_ids))
        for s in self.services:
            for lid in s.required_layers:
                if lid in self.layer_index:
                    pop[self.layer_index[lid]] += max(s.popularity, s.weight, 0.01)
        if pop.sum() > 0:
            pop /= pop.sum()
        vec[off : off + len(self.layer_ids)] = pop
        vec[-1] = 0.0 if svc_idx is None else float(svc_idx) / max(len(self.services), 1)
        return vec

    def step(self, a_sched: int, a_cache: int) -> Tuple[float, float, np.ndarray, bool]:
        svc_idx = self.rng.choices(range(len(self.services)), weights=self._svc_prob, k=1)[0]
        svc = self.services[svc_idx]
        rep = min(svc.required_layers) if svc.required_layers else self.layer_ids[0]
        rep = rep if rep in self.layer_index else self.layer_ids[0]

        s = self._state(svc_idx)
        n_sched = len(self.node_ids)
        node = self.node_ids[a_sched % n_sched]
        self.record_task_layer_demand(node, rep)

        had = rep in self.cache[node]
        pull = 0.0 if had else 3.0 * self._size_norm.get(rep, 0.5)
        comm = self.rng.uniform(0.15, 0.55)
        comp = 1.0 / max(self.cpu[node], 0.05)
        delay = comm + pull + comp
        r_sched = -delay
        if not had and rep in self.layer_ids:
            self._pull_layer_adp(node, rep)

        # Immediate caching signal (environment effect only); D_c learning uses deferred r^c (Alg.3).
        r_cache = 0.0
        dec = self.decode_cache_action(a_cache)
        if dec is not None:
            tn, lid = dec
            before = sum(self.freq.get((tn, l), 0.0) for l in self.layer_ids)
            self._pull_layer_adp(tn, lid)
            after = sum(self.freq.get((tn, l), 0.0) for l in self.layer_ids)
            r_cache = 0.12 * (after - before) - 0.06 * self._size_norm.get(lid, 0.2)

        self.cpu[node] = max(0.05, self.cpu[node] - self.rng.uniform(0.01, 0.06))
        s2 = self._state(svc_idx)
        return r_sched, r_cache, s2, False

    def _pull_layer_adp(self, nid: int, lid: str) -> None:
        if lid not in self.layer_ids:
            return
        need = self._size_norm.get(lid, 0.0)
        for _ in range(64):
            used = sum(self._size_norm.get(x, 0.0) for x in self.cache[nid])
            if need + used <= self.storage_cap[nid] + 1e-9:
                break
            self._evict_until_fit(nid)
            used2 = sum(self._size_norm.get(x, 0.0) for x in self.cache[nid])
            if used2 >= used - 1e-9:
                return
        if need + sum(self._size_norm.get(x, 0.0) for x in self.cache[nid]) > self.storage_cap[nid] + 1e-9:
            return
        self.cache[nid].add(lid)
        self.freq[(nid, lid)] = self.freq.get((nid, lid), 0.0) + 1.0


def _prepare_indices(problem: RobustLayerProblem) -> Tuple[List[int], List[str]]:
    node_ids = sorted(problem.nodes.keys())[:N_MAX]
    layer_ids = sorted(problem.layer_sizes.keys())[:L_MAX]
    return node_ids, layer_ids


def _train_dqn(problem: RobustLayerProblem, seed: int) -> Tuple[DoubleSharedDQN, List[int], List[str], int]:
    node_ids, layer_ids = _prepare_indices(problem)
    n_sched = max(len(node_ids), 1)
    n_cache = len(layer_ids) * len(node_ids) + 1
    state_dim = len(node_ids) * 3 + len(layer_ids) + 1
    rng = np.random.default_rng(seed + 17)
    net = DoubleSharedDQN(state_dim, n_sched, n_cache, rng)
    D_s = ReplayBuffer(MEM_CAP)
    D_c = ReplayBuffer(MEM_CAP)
    py_rng = random.Random(seed)
    env = TSICMicroEnv(problem, node_ids, layer_ids, seed ^ 0x9E37)
    # Paper Alg.3: D_s^tmp / D_c^tmp then D_s, D_c — we batch D_c with deferred r^c (Eq.15).
    cache_pending: List[Tuple[np.ndarray, int, np.ndarray, int]] = []

    global_step = 0
    for ep in range(TRAIN_EPISODES):
        eps = EPSILON_START + (EPSILON_END - EPSILON_START) * ep / max(TRAIN_EPISODES - 1, 1)
        s = env.reset()
        for _t in range(STEPS_PER_EPISODE):
            qs, qc, _ = net.forward(s, online=True)
            if py_rng.random() < eps:
                a_s = py_rng.randrange(0, n_sched)
            else:
                a_s = int(np.argmax(qs))
            if py_rng.random() < eps:
                a_c = py_rng.randrange(0, n_cache)
            else:
                a_c = int(np.argmax(qc))
            r_s, _r_c_immediate, s2, done = env.step(a_s, a_c)
            # Scheduling: immediate tuple (paper: stored on reward message; same-slot proxy).
            D_s.push(s, a_s, r_s, s2, done)
            cache_pending.append((s, a_c, s2, global_step))

            s = s2
            global_step += 1

            # Algorithm 3 lines 7–9 / VI-A CachingUpdate: flush window, then Eq.(15)-style r^c for D_c.
            if global_step % PAPER_CACHING_UPDATE_PERIOD == 0 and cache_pending:
                env.freeze_popularity_window()
                batch = cache_pending[:]
                cache_pending.clear()
                for ps, pa, ps2, _ in batch:
                    r_def = env.deferred_cache_reward(pa)
                    D_c.push(ps, pa, r_def, ps2, False)

            bs = D_s.sample(BATCH, py_rng)
            if len(bs) >= BATCH // 2:
                net.train_step_sched(bs, LR)
            bc = D_c.sample(BATCH, py_rng)
            if len(bc) >= BATCH // 2:
                net.train_step_cache(bc, LR)
            if global_step % TARGET_SYNC == 0:
                net._target_copy()

    if cache_pending:
        env.freeze_popularity_window()
        for ps, pa, ps2, _ in cache_pending:
            D_c.push(ps, pa, env.deferred_cache_reward(pa), ps2, False)
        cache_pending.clear()

    return net, node_ids, layer_ids, state_dim


def _encode_planner_state(
    problem: RobustLayerProblem,
    planner: RobustLayerGame,
    state: _PlannerState,
    node_ids: List[int],
    layer_ids: List[str],
) -> np.ndarray:
    """Match TSICMicroEnv state layout using current analytic planner cache."""
    max_sz = max(problem.layer_sizes.values()) if problem.layer_sizes else 1
    dim = len(node_ids) * 3 + len(layer_ids) + 1
    vec = np.zeros(dim, dtype=np.float64)
    off = 0
    for nid in node_ids:
        avail = planner._available_layers(nid, state)
        cached_only = set(avail) - set(problem.resident_layers(nid))
        used = sum(problem.layer_sizes.get(l, 0) / max_sz for l in cached_only)
        cap = max(float(problem.nodes[nid].cache_capacity), 1.0)
        vec[off] = 1.0 - min(used / cap, 1.0)
        vec[off + 1] = min(max(float(problem.nodes[nid].free_cpu), 0.1) / 10.0, 1.0)
        vec[off + 2] = len(cached_only) / max(len(layer_ids), 1)
        off += 3
    pop = np.zeros(len(layer_ids))
    li_map = {lid: i for i, lid in enumerate(layer_ids)}
    for s in problem.services.values():
        for lid in s.required_layers:
            i = li_map.get(lid)
            if i is not None:
                pop[i] += max(s.popularity, s.weight, 0.01)
    if pop.sum() > 0:
        pop /= pop.sum()
    vec[off : off + len(layer_ids)] = pop
    vec[-1] = 0.0
    return vec


def _cache_action_index(layer_ids: List[str], node_ids: List[int], layer_id: str, node_id: int) -> Optional[int]:
    if layer_id not in layer_ids or node_id not in node_ids:
        return None
    li = layer_ids.index(layer_id)
    ni = node_ids.index(node_id)
    return 1 + li * len(node_ids) + ni


def _tsic_dql_replan(problem: RobustLayerProblem, method: str, seed: int) -> LayerPlan:
    net, node_ids, layer_ids, _state_dim = _train_dqn(problem, seed)
    state = _PlannerState(
        current_cached_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        evictable_initial_layers={node_id: problem.initial_cached_layers(node_id) for node_id in problem.nodes},
        remaining_budget=int(problem.push_budget or 0),
    )
    planner = RobustLayerGame(problem, seed=seed)

    while state.remaining_budget > 0:
        s_vec = _encode_planner_state(problem, planner, state, node_ids, layer_ids)
        _, qc, _ = net.forward(s_vec, online=True)
        best_candidate = None
        best_val = -1e18
        for node_id in sorted(problem.nodes):
            for layer_id in sorted(_candidate_layers_from_neighbors(problem, node_id)):
                if layer_id in planner._available_layers(node_id, state):
                    continue
                ai = _cache_action_index(layer_ids, node_ids, layer_id, node_id)
                if ai is None:
                    continue
                q_val = float(qc[ai])
                candidate = planner._build_candidate(
                    target_node_id=node_id,
                    layers={layer_id},
                    state=state,
                    protected_layers=set(),
                    allow_eviction=True,
                    retention_scorer=planner._tsic_adp_eviction_priority,
                    supply_selector=planner._greedy_supply_action,
                )
                if candidate is None:
                    continue
                reconfig_cost = (
                    candidate["edge_transfer_cost"]
                    + candidate["cloud_pull_cost"]
                    + candidate["eviction_cost"]
                )
                score = q_val / max(reconfig_cost, 1.0)
                if score > best_val:
                    best_val = score
                    best_candidate = candidate
        if best_candidate is None:
            break
        planner._apply_candidate(state, best_candidate)

    return LayerPlan(
        method=method,
        accepted_pushes={nid: set(layers) for nid, layers in state.accepted_layers.items()},
        edge_transfers=list(state.edge_transfers),
        cloud_pushes={nid: set(layers) for nid, layers in state.cloud_pushes.items()},
        evictions={nid: set(layers) for nid, layers in state.evictions.items()},
    )
