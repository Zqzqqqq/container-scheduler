# Chapter 4 Phase 1 Handoff

> Date: 2026-03-15  
> Scope: Phase-1 runtime-control migration for Chapter 4 in `container-schedule-new`

## 1. 本次已完成内容

本次工作已经把 Chapter 4 的第一阶段骨架从“空壳目录”推进到“可运行、可测试、可扩展”的状态，重点是先搭好运行时控制和评估基座，而不是直接迁移旧仓库里的学习算法。

已经完成的部分如下：

- `foundation/` 新增了通用运行时观测与重配置能力。
  - 新增 `RuntimeObservationSnapshot`、`ServiceObservation`、`NodeObservation`、`InstanceObservation`
  - 新增 `ReconfigurationAction` / `ReconfigurationActionType`
  - 新增 `RuntimeTelemetry`
  - 新增 `ReconfigurationExecutor`
- `SimulationRunner` 已接入 telemetry 和 runtime diagnostics，运行时控制 hook 现在可以安全读取快照并执行扩缩容动作。
- `ch4/` 已完成 phase-1 所需的章节代码：
  - `Chapter4ScenarioConfig`
  - `Chapter4EvaluationConfig`
  - `RoundRobinPlacementHook`
  - `NoScalingPolicy`
  - `ThresholdScalingPolicy`
  - `Chapter4RuntimeController`
  - `Chapter4Evaluator`
  - `ch4.eval.cli`
  - `ch4.eval.smoke`
  - `ch4.reports.summary`
- `results/ch4/` 的 `json/csv` 汇总输出链路已经打通。
- `tests/` 已覆盖 foundation 的新能力，以及 `ch4` phase-1 的默认配置、基线策略、smoke 和 CLI。

## 2. 当前代码结构与职责边界

当前边界是刻意收紧过的，后续继续做算法时请不要破坏：

- `foundation/` 只放 chapter-agnostic 的通用运行时能力。
  - 观测快照、通用动作类型、执行器、diagnostics 合并逻辑都属于这里。
- `ch4/` 只放 Chapter 4 语义。
  - coupled 场景解释
  - 热点漂移
  - 基线策略
  - Chapter 4 评估与报告
- `SceneSpec` 仍然保持干净。
  - `coupled`、`hotspot`、`burst` 等概念没有塞进 foundation contract
  - 这些参数都留在 `Chapter4ScenarioConfig`

这条边界已经通过 import-boundary tests 验证，后续接新算法时需要继续保持。

## 3. 当前可直接运行的命令

本次完成后，下列命令已经验证通过：

```powershell
python -m pytest
python -m foundation.smoke
python -m ch3.train.smoke
python -m ch4.eval.smoke
```

当前 `ch4.eval.smoke` 使用的是一个专门调过的触发场景：

- `4` 个边缘节点
- `120` 个用户
- `4` 个服务
- `standard` 负载
- `30000ms` episode

在这个 smoke 场景下，实际结果是：

- `no_scaling`
  - `scale_up_count = 0`
  - `scale_down_count = 0`
  - `migration_count = 0`
- `threshold_scaling`
  - `scale_up_count = 5`
  - `scale_down_count = 5`
  - `migration_count = 0`
  - `estimated_reconfiguration_cost = 7.5`

这说明 phase-1 的 threshold 基线已经可以被场景压出扩缩容动作。

## 4. 当前不足、缺点与已知限制

下面这些不是 bug，而是当前阶段故意留下来的限制；下一阶段接你的算法时要心里有数。

- `threshold_scaling` 只做扩缩容，不做迁移。
  - 这是当前设计边界，不是场景没触发出来。
  - 所以无论怎么调场景，`threshold_scaling` 的 `migration_count` 都应该保持 `0`。
- `ReconfigurationExecutor` 里的 `MOVE` 只是通用原语。
  - 当前语义是“在目标节点创建新实例，再删除源实例”
  - 不是滚动迁移，也不是论文级 migration protocol
  - phase-1 里没有任何 `ch4` 策略真正调用它
- `estimated_reconfiguration_cost` 目前是启发式计数。
  - 不是从旧仓库的迁移成本模型精确移植过来的
  - 现在更像一个 phase-1 的运行时占位指标
- 时间负载变化并没有引入第二套请求生成器。
  - 目前主要依赖 foundation 自带的 `mixed/time_varying` 到达模式和 `dynamic_user_activity_enabled`
  - `burst phase` 现在主要用于场景分段和 diagnostics 聚合
- `Chapter4RuntimeController` 的 coupled 场景逻辑目前偏轻量。
  - 有热点拉拽
  - 有热点轮转
  - 有 diagnostics
  - 但还没有把旧仓库的复杂 scene-control 细节全部复刻
- 当前 smoke 场景能触发 threshold 动作，但不代表阈值策略在评估上已经优于 `no_scaling`。
  - phase-1 目标是先确认“架构可跑、动作可触发、指标可观测”
  - 不是先拿到漂亮结果

## 5. 下一个会话接入新算法时要注意什么

如果下一个会话要继续接你的自定义算法，或者接对比算法，建议严格按下面的方式做。

### 5.1 新算法应该接在哪里

新的 Chapter 4 算法优先作为一个 runtime policy 接入，而不是重写 runner。

推荐入口：

- 在 `ch4/algorithms/` 下新增策略文件
- 策略接口对齐现有模式：

```python
def decide(state, context) -> tuple[ReconfigurationAction, ...]:
    ...
```

其中：

- `state` 使用 `Chapter4RuntimeState`
- `context` 是 `RuntimeSimulationState`
- 返回值统一使用 `ReconfigurationAction`

不要直接去改 `SimulationRunner` 的主循环，除非你需要新增通用原语而且确定它应该属于 foundation。

### 5.2 如果你的算法需要迁移

如果你的算法要做迁移，而不是只做扩缩容，需要注意：

- 统一返回 `ReconfigurationActionType.MOVE`
- 目前 executor 的 `MOVE` 语义是 recreate + remove
- 如果你需要：
  - 排空
  - 请求转发
  - 冷却保护
  - 迁移失败恢复
  - 镜像层代价精算

那就需要在 foundation 的通用执行器层继续扩展，而不是把这些逻辑塞进 `ch4` policy 本身

### 5.3 如果你的算法需要更丰富的状态

当前状态已经足够支持简单基线，但学习算法大概率还不够。

优先扩展的位置：

- `foundation/contracts/runtime.py`
  - 扩展观测快照结构
- `foundation/environment/telemetry.py`
  - 增加新统计口径
- `ch4/algorithms/runtime.py`
  - 把 snapshot 转成更适合 Chapter 4 算法的 state

不要直接让策略去读 `placement_resources` 这种 runner 内部结构。  
原则上，新算法只应该依赖公开的 snapshot/state，而不是依赖私有句柄布局。

### 5.4 如果要接对比算法

如果下一个会话要补对比算法，建议顺序是：

1. 先补支持迁移的 rule-based / heuristic baseline
2. 再补论文里的强基线
3. 最后再接你自己的学习算法

原因很直接：

- 先把 `MOVE` 这条运行时通路真正跑通
- 再验证 coupled 场景下“迁移补偿伸缩”的问题能否被基线暴露
- 最后再接学习算法，调试范围会小很多

### 5.5 如果要接训练链路

phase-1 刻意没有碰 `ch4/train`。  
如果下一步进入学习算法训练，建议新开一条明确的工作流：

- `ch4/train/` 中新增：
  - 训练入口
  - checkpoint 保存
  - seeding
  - runtime checks
- 不要把训练相关逻辑掺进 `ch4/eval`
- 不要把 reward、buffer、checkpoint 状态塞进 foundation

## 6. 推荐的下一步实现顺序

如果下一个会话要继续往前做，我建议优先级如下：

1. 新增一个“支持迁移”的 Chapter 4 baseline
2. 用这个 baseline 验证 `MOVE` 在 coupled 场景下的行为
3. 明确你的自定义算法到底是：
   - 只做 runtime control
   - 还是要同时引入训练、reward、checkpoint
4. 只在确认状态需求后，再扩展 snapshot / telemetry

## 7. 本次相关文件

下面这些文件是下个会话最值得先读的：

- `foundation/contracts/runtime.py`
- `foundation/environment/telemetry.py`
- `foundation/simulator/reconfiguration.py`
- `foundation/simulator/runner.py`
- `ch4/configs/default.py`
- `ch4/algorithms/policies.py`
- `ch4/algorithms/runtime.py`
- `ch4/eval/evaluator.py`
- `ch4/eval/smoke.py`

## 8. 一句话总结

现在的状态不是“第四章算法已经迁完”，而是“第四章第一阶段的运行时骨架已经可跑、可测、可观测，并且 threshold 基线已经能在 smoke 场景下稳定触发扩缩容”。  
下一个会话最适合做的事，是在这个骨架上继续接入“支持迁移”的对比算法和你的自定义算法，而不是回头把旧仓库整套逻辑原样搬过来。
