# Chapter 5 文献算法 ↔ 代码对照（答辩 / 代码审查用）

本文档说明 **Mou et al. (TSIC)** 与 **Pallewatta et al. (RPM)** 在仓库中的**落地位置**、**与原文一致的部分**、**因静态解析模型而做的离散化/省略**。审查时可打开对应文件按行号说明。

---

## 1. TSIC — *Joint Task Scheduling and Container Image Caching in Edge Computing*

| 论文要素 | 代码位置 | 说明 |
|----------|----------|------|
| 状态共享、调度+缓存双动作（Fig.1） | `ch5/algorithms/tsic_dqn.py` → `DoubleSharedDQN` | 共享 MLP 主干 + `Q_sched` / `Q_cache` 双头；**非**原文具体 CNN 宽度与层数。 |
| Eq.(6) Q-learning、γ | `GAMMA` / `PAPER_GAMMA` | 与论文 VI-A 一致取 **0.5**（训练轮数等为加快实验缩小）。 |
| Eq.(16)–(18) Double DQN 目标 | `train_step_sched` / `train_step_cache` 内 `y = r + γ·Q_target(s', argmax Q_online)` | 注释中标明 **Eq.(18)**；**未**单独实现第二个完整 Q 网络（van Hasselt 双估计器用 online/target 分工实现）。 |
| 经验池 `D_s`, `D_c` | `ReplayBuffer` 两个实例 | 与 Alg.1 / 文中 “scheduling memory / caching memory” 对应。 |
| 目标网络同步周期 | `TARGET_SYNC` = `PAPER_TARGET_NETWORK_UPDATE` | 与 VI-A **每 5 步同步** 一致。 |
| ε-greedy | `EPSILON_START` 默认 **0.5**（VI-A），训练中衰减 | 与原文实验设置一致起点；衰减为控制探索。 |
| Alg.2 自适应 LFU，`h=f·z`，式(19)(20) | `TSICMicroEnv._evict_until_fit`；解析基线 `robust_layer_game.RobustLayerGame._tsic_adp_eviction_priority` | `f` 用频次代理，`z` 为层大小；驱逐最小 `h`。 |
| Alg.3 在线循环；缓存奖励延迟 | `tsic_dqn._train_dqn`：`D_s_tmp` / `D_c_tmp` 与 `PAPER_CACHING_UPDATE_PERIOD` 刷新 | **离散仿真**下用 **T_c 步窗口** 聚合 `g` 后写入 `D_c`，对应式(15)「若干时隙后再算 r^c」的**结构**；**非**真实 socket 异步。 |
| 式(11) 调度奖励 `r^s = -d` | `TSICMicroEnv.step` → `r_sched` | 用 comm/wait/comp 代理总时延。 |
| 静态 Ch5 重规划（无在线任务流） | `tsic_dqn._tsic_dql_replan` | 训练在微仿真器上完成；重规划阶段用 **Q_cache** 对可行 `(node, layer)` 打分，调度由 `RobustLayerProblem` 主节点/邻居语义**隐式**给定。 |

**诚实表述（可写进论文）**：未复现原文 Docker + Raspberry Pi 实验台、异步 reward 消息与网络结构细节；**Alg.2 驱逐规则**与 **Double Q + 双经验池 + 目标网络周期**与论文**控制结构一致**，在静态评估框架下为**忠实离散化**。

---

## 2. RPM — *Reliability-aware Proactive Placement … Fog*

| 论文要素 | 代码位置 | 说明 |
|----------|----------|------|
| Weibull 抽样（§4.2，Alg.1 思想） | `rpm_hierarchical._weibull_sample`、`_failed_nodes_weibull` | 逆变换抽样；**未**实现式(10)–(13) 虚拟年龄 Kijima 全链。 |
| 伯努利快照（轻量基线） | `ch5/algorithms/rpm_cache.py` | `rpm_mc`；与原文连续时间 MC **不等价**，论文中需写明。 |
| PSO / TSP 阶段（离散代理） | `rpm_hierarchical._pso_best_order`、`rpm_wpmc` | 对候选推送排序，**非** S-CLPSO 全文。 |
| NSGA-II RRP（Alg.3 结构） | `rpm_hierarchical._fast_non_dominated_sort`、`_crowding_distance`、二元锦标赛、交叉、环境选择 | **Deb NSGA-II** 标准流程；染色体为 **候选推送上的 0/1 掩码**（Ch5 兼容）。 |
| Eq.(16) 多目标精神 | `_chromosome_objectives` → `f1` 平均可恢复、`f2` 瓶颈可恢复、`cost` | 经 Weibull MC + DI 因子缩放；**非**原文 iFogSim 中精确 AV/TTF 积分。 |
| Alg.4 AHI 初始化 | `_build_alt_device_table` + `_ahi_chromosome_algorithm4` | 按 **CCFG 去相关** 与 **设备对互补分** 生成初始掩码；**非**原文完整资源修补循环。 |
| Alg.5 RDS 终选 | `_rds_dominates_algorithm5` + `_rds_pick_best_from_front0` | **先比 f1，再比 f2 与 cost**；非支配前沿仍由 NSGA-II 生成；终选为 **字典序** 与 Alg.5 嵌套比较一致。 |

**诚实表述**：RRP 的 **2D 染色体、专用变异/修补、Eq.(16) 全式** 在 Ch5 中**未**逐行复刻；当前实现为 **NSGA-II 标准算子 + 论文对齐的三目标与 AHI/RDS 逻辑**，便于审查时指认「算法骨架在 XXX 函数」。

---

## 3. 快速索引（文件名）

- `ch5/algorithms/ambiguity.py` — 连续不确定集 `AmbiguitySet`、`build_ambiguity_set`、`WorstCaseSearch`
- `ch5/algorithms/follower_lp.py` — LP近似跟随者 `solve_follower_lp`
- `ch5/algorithms/stackelberg_cache.py` — DR-SLG 三阶段求解器 `DRCloudLeader`、`StackelbergCacheSolver`
- `ch5/algorithms/robust_layer_game.py` — `build_baseline_plan`、`evaluate_plan_under_q`、`tsic_adp`、`_tsic_adp_eviction_priority`（式19–20）  
- `ch5/algorithms/tsic_dqn.py` — TSIC-DQL + Alg.2 仿真 + Alg.3 式训练循环  
- `ch5/algorithms/rpm_cache.py` — `rpm_mc`（Bernoulli）  
- `ch5/algorithms/rpm_hierarchical.py` — Weibull、PSO、NSGA-II、AHI、RDS  

若审稿人问「代码在哪里」，优先打开本表中的 **函数名** 对照说明。

---

## 4. DR-SLG 核心模块 ↔ 论文理论对象

| 论文概念 | 代码文件 | 关键函数/类 | 说明 |
|----------|----------|-------------|------|
| 连续多面体型不确定集 $\mathcal{Q}_\epsilon$（式5-10'） | `ch5/algorithms/ambiguity.py` | `AmbiguitySet` dataclass，`build_ambiguity_set()` | 定义 `q_hat`、`delta`、`gamma`；`delta_n = epsilon * phi_n`，`phi_n` 由 `f_vul`、`f_diff`、`gamma_n` 计算。$\Gamma=0.4N$。 |
| 最坏情形搜索（式5-12） | `ch5/algorithms/ambiguity.py` | `WorstCaseSearch.find_worst_case()` | 物理驱动种子点 + 坐标下降；`_project()` 实现 box + budget 约束投影。 |
| 不含副作用的 plan-under-q 评估 | `ch5/algorithms/robust_layer_game.py` | `AnalyticRobustnessEvaluator.evaluate_plan_under_q()` | 临时覆盖 `failure_prob`，`try/finally` 恢复。 |
| LP近似跟随者（式5-14至5-16） | `ch5/algorithms/follower_lp.py` | `solve_follower_lp()` | `scipy.optimize.linprog(method="highs")`；LP松弛 + 按价值密度贪心舍入。 |
| DR-SLG 三阶段求解器 | `ch5/algorithms/stackelberg_cache.py` | `DRCloudLeader.optimize()` | Phase 1: `_phase1_critical_service_guarantee()`；Phase 2: `_phase2_dro_robust_enhancement()`；Phase 3: `_phase3_follower_response()` |
| 最坏情形目标（代替旧 CVaR） | `ch5/algorithms/stackelberg_cache.py` | `DRCloudLeader._worst_case_objective()` | 调用 `WorstCaseSearch.find_worst_case()`，返回最坏 score。 |
| 鲁棒边际价值（代替旧 CVaR marginals） | `ch5/algorithms/stackelberg_cache.py` | `DRCloudLeader._compute_robust_marginals()` | 先搜索当前 plan 的最坏 q*，再在该 q* 下计算各候选推送的边际价值。 |

---

## 5. 经典组合优化基线（非文献方法）

与 TSIC/RPM 不同，下列基线为 **静态层推送** 问题的标准对照，便于说明 DR-SLG 相对「背包 / 覆盖 / LP 上界」的位置。

| 基线 | 代码位置 | 说明 |
|------|----------|------|
| **LP 松弛** `lp_relax` | `robust_layer_game._lp_relax_replan` | 辅助变量 `y[s,n]≤x[n,l]` 线性化「层齐则覆盖」；节点容量 + 全局推送预算；`scipy.optimize.linprog(..., method="highs")`；对 `x` 分数解按值降序贪心取整后逐层 `_build_candidate`。 |
| **多背包贪心** `knapsack_greedy` | `robust_layer_game._knapsack_greedy_replan` | `(node,layer)` 边际价值 / 层字节；迭代直至无正增益或不可行。 |
| **集合覆盖贪心** `setcover_greedy` | `robust_layer_game._setcover_greedy_replan` | 每次选 `(service, 邻居)` 上缺失层 **整包** 推送，`risk_weight / 重配置成本` 最大者；直至无未覆盖服务或预算耗尽。 |

上述基线经 `build_baseline_plan` 返回前同样执行 `_assign_guards_post_hoc`，与 DR-SLG 以外的基线 **guard 口径一致**。
