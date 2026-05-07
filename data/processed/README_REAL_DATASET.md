# _real 数据集使用说明

## 📊 数据集概述

`_real` 后缀的数据集是从阿里巴巴微服务追踪数据中**手工精选**的高质量数据集，用于本项目的容器迁移仿真实验。

## 📁 文件列表

```
data/processed/
├── services_real.csv          # 12个精选微服务
├── job_types_real.csv         # 8个典型JobType（含真实频率统计）
└── metadata_real.json         # 元数据说明
```

## 🎯 数据集特点

### 1. **高覆盖率** ✅
- **100%服务覆盖**：所有12个服务都在JobType中被使用
- 服务引用次数均衡（1-4次）

### 2. **真实统计数据** 📈
`job_types_real.csv` 包含额外的真实统计列：
- `frequency`: 该JobType在真实追踪中的出现频率
- `avg_rt`: 平均响应时间（ms）
- `num_nodes`: DAG节点数
- `num_edges`: DAG边数

### 3. **多样化的调用模式** 🔀
- **3个DAG并行模式**: 如 `M5->(M11,M7)`, `M5->(M1,M11,M7)`
- **5个线性链模式**: 如 `M3->M2`, `M9->M1`

## 🚀 如何使用

### 自动加载（推荐）

系统会**自动优先**使用 `_real` 数据集，无需额外配置：

```yaml
# config.yaml 或任意配置文件
data:
  use_real_data: true
  processed_dir: data/processed
```

运行仿真时，系统会按以下优先级查找数据：
1. ✅ **最高优先级**: `services_real.csv`, `job_types_real.csv`
2. 次优先级: `services_{num_services}.csv` (根据配置匹配)
3. 回退: 其他可用文件

### 验证数据加载

```bash
# 检查日志输出
python main.py --config configs/placement/standard_gat_dql_v2.yaml

# 查看日志中的提示:
# "使用服务文件: services_real.csv"
# "使用 JobType 文件: job_types_real.csv"
```

## 📋 数据集详情

### Services (12个)
| ID | 原始服务名 | 总调用次数 |
|----|-----------|-----------|
| M0 | USER | 97,163 |
| M1 | MS_37691 | 86,331 |
| M2 | UNKNOWN | 60,159 |
| M3 | MS_15934 | 46,929 |
| M5 | MS_4660 | 40,042 |
| ... | ... | ... |

### JobTypes (8个)
| ID | 调用序列 | 频率 | 平均RT |
|----|---------|------|--------|
| Job1 | M3->M2 | 7,364 | 11.01ms |
| Job2 | M5->(M11,M7) | 1,952 | 1.67ms |
| Job3 | M5->(M1,M11,M7) | 975 | 4.91ms |
| ... | ... | ... | ... |

## 🔄 切换回其他数据集

如果需要使用其他数据集（如 `_15`, `_20`），只需**删除或重命名** `_real` 文件：

```bash
# 临时禁用 _real 数据集
mv data/processed/services_real.csv data/processed/services_real.csv.bak
mv data/processed/job_types_real.csv data/processed/job_types_real.csv.bak

# 系统会自动回退到 services_15.csv 等文件
```

## 📚 相关文档

- **完整数据集说明**: [../DATA_SOURCE_README.md](../DATA_SOURCE_README.md)
- **预处理脚本**: [../../utilities/preprocess_alibaba_trace_v4.py](../../utilities/preprocess_alibaba_trace_v4.py)
- **实体工厂**: [../../utilities/entity_factory.py](../../utilities/entity_factory.py)

## ✅ 验证清单

- [x] 12个服务全部加载
- [x] 8个JobType正确解析
- [x] 所有服务100%被引用
- [x] DAG结构解析正确
- [x] 支持并行调用模式

---

**数据来源**: Alibaba Cluster Trace 2022 - 基于 175,274 条真实 Trace 提取
