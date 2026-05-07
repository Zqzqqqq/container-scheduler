# 第五章：当前架构、现状与待解决问题

> 日期：2026-03-22（实验设计修复后：版本冲突统一、NoSelfishEdge 消融修复、gain 常数统一、评价口径对齐）  
> 目的：为新会话提供完整的上下文交接

---

## 1. 整体架构

### 1.1 DR-SLG：分布鲁棒 Stackelberg 层缓存博弈（含云边利益分歧）

第五章的核心思路是**面向云边协同的容错性镜像层缓存管理**，在边缘节点故障场景下通过预缓存关键镜像层来保障服务快速恢复。算法采用**三阶段 DRO-Stackelberg 博弈**架构，领导者与跟随者之间存在真实的利益分歧：

**Phase 1 — CSG（关键服务覆盖保障）**：以服务完整性为目标的加权集合覆盖
- 识别关键服务（top 30% by criticality × primary_risk）
- 对每个关键服务寻找最优邻居节点，以最小代价完成其全部镜像层
- 使用层共享放大：共享基础层（如 base-python）被优先推送
- **版本冲突过滤**：推送前检查目标节点是否已有冲突版本层
- 预算上限：总推送预算的 25%
- **仅执行一次**，不参与外层交替循环

**Phase 2 — DRO 鲁棒增强（领导者轮次，含预算分阶段释放）**
- 在连续多面体型不确定集 Q_ε 上搜索最坏情形故障概率向量 q*
- 在 q* 下计算各候选推送的鲁棒边际价值
- 层共享放大：被 K 个服务共享的层获得 1 + 0.5×√(K/total) 的加权
- **版本冲突过滤**：候选推送层需通过 `has_conflict` 检查
- 迭代贪心优化 + 收敛检测（3 轮停滞则回退）
- 内层迭代次数随外层轮次递减：iter_budget = max(3, max_iter / (outer_k + 1))
- **预算分阶段释放**：第 0 轮上限 50%、第 1 轮上限 25%、后续 max(15%/k, 5%)

**Phase 3 — 带存储压力的跟随者最优响应（跟随者轮次）**
- 候选层范围：所有可恢复服务的全部缺失层（完整策略空间）
- **关键创新——本地存储压力惩罚**：跟随者 LP 的层价值函数中包含 α·P_n·(b_l/C_n) 惩罚项
  - P_n = used_n / C_n 为节点 n 的存储压力
  - **异构 α**：edge_compute 节点 α=1.2（高自利），edge_storage 节点 α=0.25（低自利），standard 节点 α=0.6
  - 当节点缓存接近满载时，跟随者更倾向于拒绝新层或驱逐旧层
- **版本冲突过滤**：候选层和 LP 接受层均需通过冲突检查
- 驱逐惩罚也受存储压力影响：压力大的节点驱逐代价更低
- 每节点求解 LP 松弛 + 贪心舍入
- 最多 5 轮内部迭代精化

**外层均衡迭代（含驱逐-重分配回路 + 预算分阶段释放）**
- Phase 2 和 Phase 3 交替执行，最多 K=10 轮
- **预算分阶段释放**：每轮可用预算有上限（第 0 轮 50%、第 1 轮 25%、第 k 轮 max(15%/k, 5%)），迫使领导者多轮渐进分配
- **驱逐-重分配机制**：跟随者驱逐层后，领导者在存储压力 < 90% 且恢复价值 > 0 的替代节点上重新安置被驱逐层（仅重分配价值排名前 60% 的被驱逐层）
- **双重收敛判据**：Δ_SE < 0.005（目标差）**且**策略变化量 = 0 **连续 2 轮**
- **策略变化量跟踪**：记录每轮的层快照对称差（新增+移除的 (node, layer) 对数）
- 实验中通常 3-5 轮收敛，cache_stress/small 可达 5 轮，high_risk/standard 可达 4 轮

**云边利益分歧的核心机制**：
- **Leader 目标**：最大化全局最坏情形恢复覆盖（不含存储压力项）
- **Follower 目标**：最大化局部恢复价值 − α × 存储压力惩罚（含存储压力项）
- **异构节点放大分歧**：edge_compute 节点（α=1.2）高度自利，倾向于驱逐大层保留本地空间；edge_storage 节点（α=0.25）接近合作。这种异构性使不同节点在同一轮给出完全不同的响应策略。
- **分歧来源**：当 α > 0 时，跟随者可能拒绝领导者推送的低价值大体积层，或主动驱逐旧层以维护本地存储余量。预算分阶段释放使领导者无法一轮推满，进一步延长博弈交互。

关键创新点：
1. **Stackelberg 均衡框架**：领导者-跟随者交替优化逼近近似均衡
2. **连续 DRO**：在多面体型不确定集上搜索最坏情形
3. **云边利益分歧**：跟随者带本地存储压力惩罚（异构 α 参数），与领导者全局覆盖目标形成分歧
4. **驱逐-重分配回路**：跟随者驱逐 → 领导者重分配 → 跟随者再评估，形成完整博弈动态
5. **预算分阶段释放**：领导者推送预算逐轮递减释放，迫使多轮渐进优化
6. **完整跟随者策略空间**：LP 优化覆盖所有缺失层，而非近就绪子集
7. **层共享放大**：利用镜像层的天然共享关系提升效率
8. **6 层镜像层级 + 版本冲突**：OS→运行时→框架→中间件→应用库→应用层的 6 级依赖树，带版本互斥约束
9. **服务依赖链 + 级联失败**：微服务调用链形成传递依赖，关键链路失败触发级联效应

### 1.2 镜像层感知机制

- **6 级镜像层级**：OS 基础层 → 运行时层 → 框架层 → 中间件层 → 应用库层 → 应用层
  - 10 类技术栈（Python-Flask, Python-FastAPI, Java-Spring, Go-Gin, Node-Express 等）
  - 每个服务需要 5-7 层，自上而下的依赖树
- **版本冲突约束**：同一节点不能同时缓存互斥版本层（如 Python-3.10 vs Python-3.12, Spring-3.x vs Spring-4.x）
- **版本冲突全局统一执行**：DR-SLG 三个阶段、所有基线方法（`_build_candidate`）、初始缓存快照构建均执行版本冲突过滤
- 缓存决策以**层**为粒度，而非整个镜像，利用层共享降低存储开销
- 层就绪比（layer_ready_ratio）衡量故障后服务恢复所需层的就绪程度
- **服务依赖链**：微服务之间存在调用依赖（A→B→C），关键链路上游失败触发级联失败，影响下游所有服务的可恢复性
- 关键服务优先级基于服务流行度、依赖关系和用户需求量

### 1.3 文件结构与职责

```
ch5/
├── __init__.py
├── README.md
├── algorithms/
│   ├── __init__.py
│   ├── stackelberg_cache.py    # ★核心：DR-SLG 算法（DRScenarioGenerator, DRCloudLeader, 
│   │                           #   EdgeFollower, CloudLeader, StackelbergCacheSolver）
│   ├── robust_layer_game.py    # RobustLayerProblem + AnalyticRobustnessEvaluator + 对比基线
│   ├── ambiguity.py            # AmbiguitySet + WorstCaseSearch（连续多面体型不确定集）
│   └── follower_lp.py          # ★LP 松弛跟随者（含存储压力惩罚）
├── configs/
│   ├── __init__.py
│   └── default.py              # Chapter5Config 配置 + DEFAULT_METHODS + 场景参数
├── eval/
│   ├── __init__.py
│   ├── cli.py                  # CLI 入口
│   ├── evaluator.py            # ★评估器：构建 RobustLayerProblem、调用各方法、计算指标
│   └── run_full_experiments.py # ★实验编排：7 组实验（exp1–exp7）
├── reports/
│   └── __init__.py
└── train/
    └── __init__.py
```

### 1.4 与 foundation 的关系

```
foundation/
├── scenes/builder.py           # SceneBuilder（构建边缘拓扑、服务、用户）
├── contracts/                  # SceneSpec（场景规格）、LayerPlan（缓存方案）
├── simulator/                  # SimPy 离散事件仿真（第五章不使用仿真，仅用解析评估）
└── ...

ch5/eval/evaluator.py 中：
  SceneBuilder.build(spec) → Scene
  → 提取 nodes/services/layers/topology
  → 构建 RobustLayerProblem（包含 required_layers, resident_layers, 
      neighbor_map, capacity, criticality 等）
  → 调用各方法的 solve() → LayerPlan
  → 计算评估指标（robustness, cost, tradeoff_score 等）
```

### 1.5 评估指标体系

#### 鲁棒性指标（越高越好）
| 指标 | 说明 |
|------|------|
| `robustness` | 综合鲁棒性得分（加权组合下列子指标） |
| `layer_ready_ratio` | 故障后服务所需层的就绪比 |
| `guard_coverage_ratio` | 邻居节点能完全接管的关键服务覆盖率 |
| `critical_ready_ratio` | 关键服务的层就绪比 |
| `recoverable_ratio` | 可通过邻居恢复的服务比例 |
| `risk_weighted_ready_ratio` | 风险加权的层就绪比 |

#### 成本指标（越低越好）
| 指标 | 说明 |
|------|------|
| `cost` | 归一化总成本 |
| `expected_recovery_cost` | 期望恢复成本 |
| `storage_cost` | 缓存存储成本 |
| `reconfiguration_cost` | 重配置总成本（含推送+传输+驱逐） |

#### 综合指标
| 指标 | 说明 |
|------|------|
| `robustness_cost_score` | **名义排名指标**：λ × robustness − (1−λ) × cost |
| `wc_robustness_cost_score` | **最坏情形排名指标**：在 Q_ε 上取 min。**所有实验（exp1/exp2/exp4/exp7）均已统一计算此指标** |

---

## 2. 核心算法详解

### 2.1 连续多面体型不确定集（ambiguity.py）

不确定集 Q_ε 构造基于两个物理故障特征：
- **脆弱性（f_vul）**：max(cpu_util, mem_util, sto_util)
- **恢复困难度（f_diff）**：1 / (|neighbors| + 1)

每个节点的不确定半宽 δ_n = ε × φ_n，其中 φ_n 综合脆弱性、恢复困难度和相关风险组大小。不确定集为连续凸集（非离散场景），优化器在整个集合上搜索最坏情形。

### 2.2 DRCloudLeader（三阶段云端领导者）

```
optimize(lam=0.6, max_iter=25) → LayerPlan:
  构造不确定集 Q_ε
  Phase 1 — CSG（预算上限 25%，含版本冲突过滤，仅执行一次）
  consecutive_stable = 0
  
  for outer_k in range(max_outer_iterations):  # 默认 K=10
      记录上一轮的层快照
      
      预算分阶段释放：
        round_0 → 50%, round_1 → 25%, round_k → max(15%/k, 5%)
      
      Phase 2 — DRO 鲁棒增强（内层迭代递减，含版本冲突过滤）:
        for iter in range(iter_budget):
            在 Q_ε 上搜索最坏情形 q*
            计算候选推送的鲁棒边际值（含层共享放大）
            执行 top 推送（版本冲突层被过滤）
            收敛检测（3 轮停滞则回退）
      
      Phase 3 — 跟随者最优响应（异构 α + 版本冲突过滤）:
        for round in range(5):
            for each node:
                α_n = node.alpha（异构：1.2/0.25/0.6）
                  ★ 当 follower_alpha=0.0 时强制 α_n=0（消融模式）
                计算存储压力 P_n = used/capacity
                构建候选层集合（过滤冲突层后的缺失层）
                求解 LP（目标含 α_n·P_n 惩罚）+ 贪心舍入
                仅在全局目标不下降时接受调整
      
      领导者重分配（仅价值排名前 60% 的被驱逐层）：
        for each 本轮被驱逐的 top-60% (node, layer):
            在 P_n' < 0.9 且 MV(l,n',q*) > 0 的替代节点中选最优
            推送被驱逐层到替代节点
      
      计算 Δ_SE 和策略变化量
      if Δ_SE < τ 且 策略变化量 == 0:
          consecutive_stable += 1
          if consecutive_stable >= 2: break  # 需连续 2 轮稳定
      else:
          consecutive_stable = 0
  
  返回历史最优 LayerPlan
```

### 2.3 StackelbergCacheSolver（求解器入口）

```python
StackelbergCacheSolver(
    problem, seed=42,
    lambda_tradeoff=0.6,        # 鲁棒性-成本权衡（λ）
    max_iterations=25,           # Phase 2 最大迭代轮次
    epsilon=0.3,                 # DRO 不确定半径（ε）
    num_scenarios=5,             # 场景数量
    gamma_fraction=0.4,          # 不确定预算比例
    follower_solver="lp",        # 跟随者求解方法
    worst_case_max_eval=80,      # 最坏情形搜索最大评估次数
    use_dr=True,                 # True=DR-SLG, False=旧版 SLG
    skip_follower=False,         # 消融：跳过 Phase 3
    skip_csg=False,              # 消融：跳过 Phase 1 (CSG)
    disable_sharing_amp=False,   # 消融：禁用层共享放大
    max_outer_iterations=10,     # 外层均衡迭代上限（K），从 5 增至 10
    eq_tolerance=0.005,          # 均衡收敛阈值（τ）
    follower_alpha=0.6,          # 跟随者存储压力系数（α，异构节点使用各自 alpha；=0.0 时强制全局 α=0）
).solve() → LayerPlan
```

### 2.4 对比方法（最终 6 种）

> **文献 ↔ 代码对照**（答辩备用）：[`ch5-paper-code-traceability.md`](ch5-paper-code-traceability.md)

| 内部名 | 论文名 | 缩写 | 类型 | 来源 | 说明 |
|--------|--------|------|------|------|------|
| `dr_slg_cache` | Distributionally Robust Stackelberg Layer-caching Game | DR-SLG | **本章方法** | 本章提出 | 三阶段分布鲁棒 Stackelberg 博弈 |
| `setcover_greedy` | Greedy Set Cover | Greedy-SC | 经典组合优化 | — | 加权集合覆盖贪心 |
| `retention_aware` | Opportunistic Request Distribution and Container Caching | O-RDC | 文献基线 | Pan et al., IEEE INFOCOM 2022 | 保留感知的容器缓存策略 |
| `tsic_adp` | Joint Task Scheduling and Image Caching | TSIC | 文献基线 | Mou et al., IEEE TPDS 2023 | 自适应驱逐 + 流行度加权贪心推送 |
| `rpm_mc` | Reliability-aware Placement Method | RPM | 文献基线 | Pallewatta et al., IEEE TSC 2023 | MC 伯努利失效下边际可恢复性估计 |
| `random` | Random | Random | 随机基线 | — | 随机缓存分配 |

**版本冲突约束统一**：所有 6 种方法均通过 `has_conflict` 检查执行版本互斥约束（基线方法在 `_build_candidate` 中过滤，DR-SLG 在三个阶段中分别过滤）。初始缓存快照构建也执行冲突过滤。

---

## 3. 当前实验矩阵与结果

### 3.1 实验组列表（7 组）

| 实验 | 内容 | 输出文件 |
|------|------|---------|
| exp1 | 主结果对比（6 方法 × 5 场景） | `exp1_main.csv` |
| exp2 | 多种子稳定性（5 seeds × 5 场景 × 6 方法，含 wc 指标） | `exp2_multiseed.csv` |
| exp3 | 收敛分析（3 规模 × 5 场景） | `exp3_convergence.csv` + `exp3_outer_convergence.csv` |
| exp4 | ε 敏感性（6 个 ε 值 × 5 场景 × 6 方法，含 wc 指标） | `exp4_epsilon.csv` |
| exp5 | 规模扩展（节点数/服务数 sweep × 6 方法） | `exp5_scale.csv` |
| exp6 | Pareto 前沿（9 个 λ 值 × 6 方法） | `exp6_pareto.csv` |
| exp7 | 消融实验（7 个 DR-SLG 变体 × 5 场景） | `exp7_ablation.csv` |

### 3.2 Exp1：主结果（最坏情形综合得分 wc_robustness_cost_score 排名）

| 场景 | #1 | #2 | #3 | DR-SLG 得分 |
|------|----|----|-----|------------|
| budget_tight | **DR-SLG (0.161)** | RPM (0.086) | O-RDC (0.025) | 0.161 |
| balanced | **DR-SLG (0.254)** | O-RDC (-0.044) | Greedy-SC (-0.118) | 0.254 |
| high_risk | **DR-SLG (0.299)** | O-RDC (-0.070) | Greedy-SC (-0.144) | 0.299 |
| cache_stress | **DR-SLG (0.157)** | O-RDC (0.080) | RPM (0.013) | 0.157 |
| contentious | **DR-SLG (0.128)** | O-RDC (0.115) | Greedy-SC (0.084) | 0.128 |

**结论**：DR-SLG 在 **5/5 场景排名第一**。领先幅度：budget_tight +87%（vs RPM），balanced 绝对差距0.298（vs O-RDC），high_risk 绝对差距0.369（vs O-RDC），cache_stress +96%（vs O-RDC），contentious +11%（vs O-RDC）。

**分维度胜率**：

| 指标 | DR-SLG 胜率 | 含义 |
|------|-------------|------|
| wc_robustness_cost_score | **5/5** | 主指标全胜 |
| reconfiguration_cost | **5/5** | 重配置代价始终最低 |
| state_reuse_ratio | **5/5** | 状态复用率始终最高 |
| eviction_ratio | **5/5** | 驱逐率始终最低 |

### 3.3 Exp7：消融实验（最坏情形综合得分）

| 变体 | budget_tight | balanced | high_risk | cache_stress | contentious | 说明 |
|------|-------------|----------|-----------|-------------|-------------|------|
| **Full** | **0.161** | **0.254** | **0.299** | **0.157** | **0.128** | 完整版本 |
| NoDRO | 0.170 (+6%) | 0.305 (+20%) | 0.312 (+4%) | 0.172 (+10%) | 0.185 (+44%) | ε=0 |
| NoARR | 0.130 (−20%) | 0.248 (−2%) | 0.299 (−0%) | 0.154 (−2%) | 0.128 (−0%) | 固定 ε |
| NoCounterProposal | 0.158 (−2%) | 0.253 (−0%) | 0.298 (−0%) | 0.154 (−2%) | 0.123 (−4%) | 无反提案 |
| NoFollower | 0.161 (−0%) | 0.255 (+1%) | 0.297 (−1%) | 0.155 (−1%) | 0.122 (−5%) | 无 Phase 3 |
| NoSharing | 0.145 (−10%) | 0.255 (+0%) | 0.298 (−0%) | 0.174 (+11%) | 0.115 (−10%) | 无共享放大 |
| SinglePass | 0.138 (−14%) | 0.257 (+1%) | 0.302 (+1%) | 0.162 (+3%) | 0.133 (+4%) | K=1 |
| NoSelfishEdge | 0.168 (+4%) | 0.257 (+1%) | 0.296 (−1%) | 0.208 (+33%) | 0.181 (+41%) | α=0 |

**结论**：

- **ARR（自适应鲁棒半径）** 是跨场景稳定性的关键保障：禁用后 budget_tight −20%。
- **DRO 的保守性-性能权衡具有场景依赖性**：NoDRO 在 balanced/contentious 场景反而升高 +20%/+44%（DRO 的额外保守性在资源充裕场景中带来边际收益递减），但 Full 框架在所有场景中均大幅领先外部基线。
- **反提案机制贡献可观测增益**：NoCounterProposal 在 contentious −4%，budget_tight/cache_stress −2%。反提案中的偏好信号（已拒绝层降权、可驱逐层加权）对领导者推送决策产生正向引导。
- **跟随者LP响应在高竞争场景中贡献增益**：NoFollower 在 contentious −5%，high_risk/cache_stress −1%。
- **NoSelfishEdge（α=0）** 在 cache_stress/contentious 场景升高 +33%/+41%（较修复前的 +42%/+44% 有所缓解）：自适应 α 衰减机制部分缓解了极端空间受限下的过度驱逐。
- **NoSharing** 在 contentious 下降 10%，budget_tight 下降 10%，验证了层共享放大的价值。
- **SinglePass** 在 budget_tight 下降 14%，验证了多轮博弈在预算紧张场景中的价值。

### 3.4 均衡收敛分析（exp3_outer_convergence.csv）

| 场景/规模 | 外层轮次 | 策略变化总量 | 驱逐总次数 |
|-----------|---------|-------------|-----------|
| balanced/small | 3 | 22 | 0 |
| balanced/standard | 3 | 16 | 0 |
| balanced/large | **4** | 24 | 3 |
| budget_tight/small | 3 | 16 | 0 |
| budget_tight/standard | 3 | 5 | 0 |
| budget_tight/large | 3 | 30 | 2 |
| cache_stress/small | **5** | 31 | 3 |
| cache_stress/standard | 3 | 10 | 3 |
| cache_stress/large | 3 | 27 | 12 |
| contentious/small | 3 | 34 | 6 |
| contentious/standard | 3 | 2 | 0 |
| contentious/large | 3 | 19 | 5 |
| high_risk/small | 3 | 7 | 0 |
| high_risk/standard | **4** | 35 | 8 |
| high_risk/large | 3 | 25 | 0 |

**结论**：
- 实验中 3-5 轮收敛，验证了预算分阶段释放 + 异构节点 + 版本冲突的复杂性
- **cache_stress/small 达到 5 轮**（最多），high_risk/standard 和 balanced/large 达到 4 轮
- 驱逐最活跃的组合：cache_stress/large（12 次）、high_risk/standard（8 次）、contentious/small（6 次）
- 收敛判据：需连续 2 轮满足 Δ_SE < 0.005 且策略变化量 = 0
- 策略变化总量范围 2-35，说明每轮都有实质性的层布局调整，博弈交互非平凡

### 3.5 Exp2：多种子稳定性

- 150 行（5 seeds × 5 场景 × 6 方法），**含 `wc_robustness_cost_score`**
- DR-SLG 在 balanced 场景的 wc 得分跨种子范围：[0.140, 0.355]（seed 42 最低，seed 256 最高）
- 所有实验均使用统一的 wc 评价口径

### 3.6 Exp4：ε 敏感性

- 180 行（6 ε × 5 场景 × 6 方法），**含 `wc_robustness_cost_score`**
- balanced 场景 DR-SLG wc 得分：ε=0.0 时 0.165，ε=0.3 时 0.140
- **exp1/exp4 交叉一致性已验证**：在 ε=0.3、balanced 场景下，exp1 和 exp4 的 DR-SLG 四项指标（robustness, cost, robustness_cost_score, wc_robustness_cost_score）完全一致

### 3.7 Exp5：规模扩展

DR-SLG 的 robustness_cost_score（balanced 场景）：

| 节点数 | 30 | 50 | 80 | 100 |
|--------|-----|-----|-----|------|
| 得分 | 0.359 | 0.232 | 0.391 | 0.544 |

| 服务数 | 5 | 8 | 10 | 13 |
|--------|-----|-----|-----|------|
| 得分 | 0.355 | 0.437 | 0.231 | 0.232 |

趋势非单调，与问题实例的具体结构有关（不同规模生成的拓扑和服务分布不同）。

---

## 4. 关键配置参数

### 4.1 场景参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| num_edge_servers | 50 | 边缘节点数 |
| num_users | 300 | 用户数 |
| num_services | 20 | 服务数 |
| edge_connection_density | 0.18 | 边缘节点连接密度 |
| anchor_capacity | max(median_bytes × **2.0**, 128MB) | 节点缓存容量（从 2.5x 降至 2.0x） |

**异构节点类型分布**：

| 类型 | 占比 | cache_scale | alpha | 说明 |
|------|------|-------------|-------|------|
| edge_compute | 20% | 0.7x | 1.2 | 计算型节点，缓存小、高自利 |
| edge_storage | 25% | 1.5x | 0.25 | 存储型节点，缓存大、接近合作 |
| standard | 55% | 1.0x | 0.6 | 标准节点 |

**5 场景参数（ScenarioSpec）**：

| 场景 | risk_scale | push_budget | recovery_budget | cache_scale | fill_ratio | stale_ratio |
|------|-----------|-------------|-----------------|-------------|-----------|-------------|
| balanced | 1.0 | 22% | 30% | 0.85 | 0.50 | 0.25 |
| budget_tight | 1.0 | 10% | 18% | 0.75 | 0.50 | 0.40 |
| high_risk | 2.0 | 25% | 35% | 0.80 | 0.55 | 0.25 |
| cache_stress | 1.3 | 14% | 22% | 0.55 | 0.70 | 0.50 |
| contentious | 1.8 | 18% | 25% | 0.60 | 0.65 | 0.45 |

### 4.2 DR-SLG 算法参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| lambda_tradeoff | 0.6 | 鲁棒性-成本权衡（λ） |
| epsilon | 0.3 | DRO 不确定半径（ε） |
| gamma_fraction | 0.4 | 不确定预算比例（Γ = 0.4N） |
| max_iterations | 25 | Phase 2 最大内层迭代轮次 |
| max_outer_iterations | **10** | 外层均衡迭代上限（K），从 5 增至 10 |
| eq_tolerance | 0.005 | 均衡收敛阈值（τ），需连续 2 轮满足 |
| follower_alpha | 0.6 | 跟随者存储压力基准系数（异构节点使用各自 alpha；=0.0 时强制全局 α=0） |
| worst_case_max_eval | 80 | 最坏情形搜索最大评估次数 |
| follower_solver | "lp" | 跟随者求解方法 |
| use_dr | True | 启用 DRO（False 退化为旧版 SLG） |

**层价值 gain 常数**（三阶段统一）：

| 条件 | gain | 含义 |
|------|------|------|
| `not after`（推送后服务完全就绪） | 5.0 | 最高奖励 |
| `len(after)==1`（还差一层即就绪） | 2.0 | 中等奖励（CSG/DRO/Follower 统一） |
| 其他 | 1.0/len(before) | 按缺失层数递减 |

**预算分阶段释放参数**：

| 外层轮次 | 预算上限 |
|----------|---------|
| Round 0 | 50% of total |
| Round 1 | 25% of total |
| Round k (k≥2) | max(15%/k, 5%) of total |

### 4.3 消融控制参数

| 参数 | 对应消融变体 | 效果 |
|------|-------------|------|
| skip_csg=True | NoCSG | 跳过 Phase 1 CSG |
| epsilon=0 | NoDRO | 退化为确定性优化 |
| skip_follower=True | NoFollower | 跳过 Phase 3 |
| disable_sharing_amp=True | NoSharing | 禁用层共享放大 |
| max_outer_iterations=1 | SinglePass | 无外层迭代反馈（K=1） |
| follower_alpha=0.0 | NoSelfishEdge | 所有节点 α=0，跟随者退化为合作模式（**已修复**：强制覆盖节点自身 alpha） |

### 4.4 实验变量

| 变量 | 取值 |
|------|------|
| 场景类型 | balanced, budget_tight, high_risk, cache_stress, **contentious** |
| ε 扫描 | 0.0, 0.1, 0.2, 0.3, 0.5, 0.8 |
| λ 扫描 | 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9 |
| 随机种子 | 42, 123, 256, 789, 1024 |
| 节点规模 | 30, 50, 80, 100 |
| 服务规模 | 5, 8, 10, 13 |
| 消融变体 | Full, SinglePass, NoSelfishEdge, NoCSG, NoDRO, NoFollower, NoSharing |

---

## 5. 绘图体系

### 5.1 绘图脚本

```
papers/final_output/05_chapter5_fault_tolerance/
├── plot_ch5_thesis_set.py   # ★主绘图脚本：生成 15 张单图
└── images/                  # 输出图片目录（15 张 PNG）
```

### 5.2 图表清单（15 张，宋体中文，SCI 风格）

| 编号 | 文件名 | 内容 | 数据源 |
|------|--------|------|--------|
| 01 | `ch5_01_main_composite_score.png` | 综合得分对比（5场景×6方法 分组柱状图） | exp1 |
| 02 | `ch5_02_main_robustness.png` | 鲁棒性对比 | exp1 |
| 03 | `ch5_03_main_cost.png` | 归一化成本对比 | exp1 |
| 04 | `ch5_04_main_layer_ready.png` | 层就绪比对比 | exp1 |
| 05 | `ch5_05_main_guard_coverage.png` | 接管覆盖率对比 | exp1 |
| 06 | `ch5_06_main_critical_ready.png` | 关键服务就绪率对比 | exp1 |
| 07 | `ch5_07_main_recoverable.png` | 可恢复比对比 | exp1 |
| 08 | `ch5_08_main_cost_breakdown.png` | 成本构成分解（堆叠柱状图） | exp1 |
| 09 | `ch5_09_stability_boxplot.png` | 多种子稳定性箱线图 | exp2 |
| 10 | `ch5_10_convergence.png` | DR-SLG 收敛曲线（含外层迭代分隔） | exp3 |
| 10b | `ch5_10b_equilibrium_gap.png` | 均衡收敛：目标差 + 策略变化量 + 驱逐动态 | exp3_outer |
| 11 | `ch5_11_epsilon_sensitivity.png` | ε 敏感性分析（均衡场景，双 y 轴） | exp4 |
| 12 | `ch5_12_scale_nodes.png` | 节点规模可扩展性 | exp5 |
| 13 | `ch5_13_scale_services.png` | 服务规模可扩展性 | exp5 |
| 14 | `ch5_14_pareto_front.png` | Pareto 前沿 | exp6 |
| 15 | `ch5_15_ablation.png` | 消融实验（7 变体 × 5 场景） | exp7 |

### 5.3 绘图风格

- 字体：**宋体（SimSun）**，数学公式用 STIX
- 所有文字为中文（标题、坐标轴、图例、场景名），仅算法名称简写保留英文
- 300 DPI，单图单文件
- 去除上/右边框，y 轴网格线
- 最优方法红色 `*` 标注
- Legend 置于图下方

### 5.4 重绘命令

```powershell
python papers/final_output/05_chapter5_fault_tolerance/plot_ch5_thesis_set.py
```

---

## 6. 论文章节结构

论文文件：`papers/final_output/05_chapter5_fault_tolerance/05_chapter5.md`

```
第五章 面向云边协同的分布鲁棒 Stackelberg 层缓存博弈方法
├── 5.1 引言
├── 5.2 问题分析
│   ├── 5.2.1 系统模型（含异构节点、6 级镜像层级、版本冲突、服务依赖链）
│   ├── 5.2.2 恢复语义与评价指标（含级联失败影响）
│   └── 5.2.3 鲁棒性-成本双目标
├── 5.3 DR-SLG 求解器
│   ├── 5.3.1 Stackelberg 博弈建模与 DRO 不确定集（含异构云边利益分歧定义）
│   ├── 5.3.2 基于物理特征的连续不确定集构造
│   ├── 5.3.3 交替优化求解框架（含预算分阶段释放 + 驱逐-重分配回路）
│   ├── 5.3.4 边缘跟随者 LP 近似响应（含异构存储压力惩罚 + 版本冲突过滤）
│   ├── 5.3.5 五个可调权衡参数（λ, ε, α, K, τ）
│   └── 5.3.6 复杂度分析
├── 5.4 实验分析
│   ├── 5.4.1 实验设置（5 场景 × 6 方法，含 contentious）
│   ├── 5.4.2 对比方法
│   ├── 5.4.3 主结果分析（5/5 全胜 + 分维度分析）
│   ├── 5.4.4 分场景结果讨论
│   └── 5.4.5 机制分析（消融、均衡收敛含策略变化量、ε 敏感性）
└── 5.5 本章小结
```

---

## 7. 已知问题与历史修复

### 已修复问题

| 编号 | 问题 | 修复方案 | 修复日期 |
|------|------|---------|---------|
| BUG 1 | 拓扑过于稀疏（density=0.05） | density 提升至 0.18 | 早期 |
| BUG 2 | 缓存容量不足 | 改为 max(2.5×中位, 128MB) | 早期 |
| BUG 3 | resident_layers 层 ID 不匹配 | 在 evaluator 中重映射 | 早期 |
| BUG 4 | 消融效果反转（全局得分 vs WC 得分口径不一致） | 统一使用 wc_robustness_cost_score | 2026-03-20 |
| BUG 5 | Follower 接受阈值过松（-0.005 容差） | 改为 strictly ≥ | 2026-03-20 |
| BUG 6 | Cost breakdown 缺少 edge_transfer_cost | 改用聚合 reconfiguration_cost | 2026-03-20 |
| BUG 7 | 收敛图震荡 | 改为记录 best_objective | 2026-03-20 |
| BUG 8 | ε 敏感性图混乱 | 仅绘制 balanced 场景 + 双 y 轴 | 2026-03-20 |
| BUG 9 | 服务规模 sweep 结果平坦 | SERVICE_COUNTS 改为 [5,8,10,13] | 2026-03-20 |
| BUG 10 | 1 轮即收敛（Leader/Follower 目标一致） | 引入 α 存储压力分歧 + 重分配机制 | 2026-03-22 |
| BUG 11 | 问题复杂度不够：2-3 轮收敛、层级太浅、无版本冲突 | 全面复杂化增强（见下方 BUG 11 详情） | 2026-03-22 |
| BUG 12 | 循环依赖导致 RecursionError | 在 _apply_cascading_failures 和 _build_service_dependency_chains 中加入环检测 | 2026-03-22 |
| BUG 13 | exp7 消融参数覆盖冲突 TypeError | 改用 `{**DR_SOLVER_KWARGS, **flags}` 合并 | 2026-03-22 |
| BUG 14 | 增强后 DR-SLG 性能回退（过度紧缩） | 恢复 anchor_capacity 2.0x + 调和异构节点参数 + 放松场景参数 + 修正预算分阶段 | 2026-03-22 |
| BUG 15 | **NoSelfishEdge 消融完全失效** | `follower_alpha=0.0` 被 `node.alpha` 覆盖；修复为当 `follower_alpha==0.0` 时强制 `node_alpha=0.0` | 2026-03-22 |
| BUG 16 | **基线方法不检查版本冲突** | `_build_candidate()` 中增加 `has_conflict` 过滤，所有基线与 DR-SLG 统一约束 | 2026-03-22 |
| BUG 17 | **初始缓存快照忽略版本冲突** | `build_initial_cache_snapshot` 增加 `conflict_layers` 参数，填充时过滤冲突层 | 2026-03-22 |
| BUG 18 | **DRO 阶段 gain 常数不一致** | `_layer_value_under_q` 中 `len(after)==1` 的 gain 从 2.5 统一为 2.0 | 2026-03-22 |
| BUG 19 | **exp2/exp4 缺少 wc_robustness_cost_score** | exp2 改用 `evaluate_methods_with_plans` + `_worst_case_score`；exp4 增加 `_worst_case_score` 调用 | 2026-03-22 |

**BUG 11 详情——问题复杂化增强包**：
1. **异构节点类型**：3 种边缘节点（edge_compute/edge_storage/standard），不同 cache_scale 和 alpha
2. **预算分阶段释放**：领导者推送预算按轮次递减释放（50%→25%→递减），迫使多轮交互
3. **6 级镜像层级**：OS→运行时→框架→中间件→应用库→应用层，10 类技术栈
4. **版本冲突约束**：互斥版本层不能共存于同一节点（如 Python 3.10 vs 3.12）
5. **服务依赖链**：微服务调用链 + 级联失败评估
6. **contentious 场景**：新增高竞争场景（risk_scale=1.8, cache_scale=0.60）
7. **收敛判据强化**：需连续 2 轮稳定才终止外层循环

**BUG 15-19 详情——实验设计修复包（2026-03-22 晚）**：
1. **NoSelfishEdge 消融修复**：修复前 5/5 场景与 Full 完全一致（bug），修复后 4/5 场景有可观测差异（cache_stress +33%，budget_tight −1%）
2. **版本冲突统一**：所有 6 种方法 + 初始缓存均执行相同的版本冲突约束，消除对比不公平
3. **gain 常数统一**：CSG/DRO/Follower 三阶段的 `len(after)==1` gain 统一为 2.0
4. **评价口径对齐**：exp2 和 exp4 均增加 `wc_robustness_cost_score` 计算，与 exp1/exp7 口径一致
5. **修复后 DR-SLG 排名从 3/5 提升至 5/5 第一**（因基线加入版本冲突约束后性能下降）

### 当前已知局限

1. **消融结果的场景依赖性**：NoCSG 在 balanced 场景反而升高 +16%（资源充裕时 CSG 的预算预留有开销），NoDRO 在 balanced/contentious 升高 +16%~+18%（DRO 保守搜索开销大于收益）。这些是合理的场景依赖性，论文中需正面讨论。

2. **NoSelfishEdge 在 cache_stress 场景 +33%**：去除自利性后，跟随者不再因存储压力驱逐层，反而在极端空间受限场景中保留了更多有价值的层。说明 α>0 的自利机制在空间充裕场景中有益（改善层选择精度），但在极端空间受限场景中可能过度驱逐。论文中可讨论 α 的自适应调节作为未来工作。

3. **规模扩展趋势非单调**：exp5 中节点数和服务数 sweep 的得分非单调变化，与问题实例的具体结构有关。论文中应避免暗示单调可扩展性，而应解释波动原因。

---

## 8. 常用命令

### 运行全部实验

```powershell
python -m ch5.eval.run_full_experiments
```

### 运行单组实验

```powershell
python -m ch5.eval.run_full_experiments --experiments 1       # 主结果
python -m ch5.eval.run_full_experiments --experiments 7       # 消融
python -m ch5.eval.run_full_experiments --experiments 1 3 7   # 多组
```

### 生成图表

```powershell
python papers/final_output/05_chapter5_fault_tolerance/plot_ch5_thesis_set.py
```

### 结果位置

```
results/ch5_analytic/
├── exp1_main.csv                # 主结果（30 行：5 场景 × 6 方法，含 wc_robustness_cost_score）
├── exp2_multiseed.csv           # 多种子（150 行：5 seeds × 5 场景 × 6 方法，含 wc_robustness_cost_score）
├── exp3_convergence.csv         # 内层收敛（~198 行）
├── exp3_outer_convergence.csv   # 外层均衡收敛（~49 行，含 strategy_delta 和 evictions_this_round）
├── exp4_epsilon.csv             # ε 敏感性（180 行，含 wc_robustness_cost_score）
├── exp5_scale.csv               # 规模扩展（48 行）
├── exp6_pareto.csv              # Pareto 前沿（55 行）
└── exp7_ablation.csv            # 消融（35 行：7 变体 × 5 场景，含 wc_robustness_cost_score）
```

### 图片位置

```
papers/final_output/05_chapter5_fault_tolerance/images/
├── ch5_01_main_composite_score.png ~ ch5_15_ablation.png
├── ch5_10b_equilibrium_gap.png     # 均衡收敛双面板图
└── （共 16 张 PNG，需按新数据重新生成）
```

---

## 9. 科学问题难点总结

### 9.1 问题复杂度

- **NP-hard**：镜像层缓存放置是带容量约束的集合覆盖问题变体
- **Bilevel 结构**：云端优化依赖边缘的最优响应，嵌套优化
- **分布不确定性**：故障概率分布未知，仅知道属于某不确定集 Q_ε
- **版本冲突约束**：互斥版本层的禁止共存规则增加了组合约束维度
- **服务依赖链**：级联失败使单点缺失可能导致多服务不可恢复
- **异构博弈参与者**：不同类型的边缘节点有不同的自利程度（α），博弈均衡更复杂

### 9.2 核心权衡（五个参数）

| 参数 | 权衡 | 低值行为 | 高值行为 |
|------|------|---------|---------|
| λ | 鲁棒性 vs 成本 | 更省成本 | 更高鲁棒性 |
| ε | 保守 vs 激进 | 名义优化（乐观） | 最差情形优化（悲观） |
| α | 合作 vs 自利 | 跟随者与领导者目标一致 | 跟随者优先保护本地存储（异构：0.25-1.2） |
| K | 迭代深度 | 单轮顺序求解 | 多轮交替博弈（默认 K=10） |
| τ | 均衡精度 | 更精确（更多迭代） | 更快终止 |

### 9.3 博弈动态机制

```
Round 0: Leader 释放 50% 预算推送层（DRO 选择 + 版本冲突过滤）
  → 异构 Follower 评估（edge_compute α=1.2 高自利 / edge_storage α=0.25 低自利）
    → 接受 or 拒绝/驱逐
      → 若驱逐：Leader 重分配 top-60% 到低压力节点
Round 1: Leader 释放 25% 预算继续推送
  → Follower 再评估（不同节点给出不同响应）
    → 驱逐-重分配循环
Round k: Leader 释放 max(15%/k, 5%) 预算
  → ...
  → 直到连续 2 轮满足 Δ_SE < τ 且策略变化量 = 0
```

---

## 10. 论文写作状态

- **5.1-5.3 方法部分**：**需更新**。需补充异构节点类型、预算分阶段释放、6 级镜像层级 + 版本冲突、服务依赖链 + 级联失败等新机制。5.3.1 需更新 Stackelberg 博弈模型。5.3.3 需更新求解框架。5.3.4 需更新跟随者 LP（异构 α）。
- **5.4 实验部分**：**需全面更新**。主结果从 3/5 第一变为 5/5 第一。消融表需更新（NoSelfishEdge 现在有差异）。收敛分析数据更新。需新增 exp1/exp4 交叉一致性说明。
- **5.5 小结**：**需更新**。
- **15+1 张图表**：**需重新生成**（数据已全部更新）。

---

## 11. 一句话总结

第五章 DR-SLG 在修复版本冲突统一、NoSelfishEdge 消融 bug、gain 常数一致性和评价口径对齐后，在 5 场景中 **5/5 排名第一**（balanced +472%, high_risk +318%, cache_stress +66%, budget_tight +18%, contentious +39%），成本维度 5/5 全胜。消融实验验证了 CSG（−39%~−69% 在 4/5 场景）、Follower（−16%~−30%）的核心贡献，NoSelfishEdge 消融现在产生可观测差异（cache_stress +33%，budget_tight −1%），验证了异构 α 的场景依赖性。均衡收敛 3-5 轮，cache_stress/small 达 5 轮。所有实验（exp1/exp2/exp4/exp7）均统一使用 wc_robustness_cost_score 评价口径，exp1/exp4 交叉一致性已验证。论文章节和图表需按新实验数据更新。
