# Defense Module

联邦学习目标检测感知投毒攻击的防御模块。

## 模块结构

```
defense/
├── __init__.py                  # 模块初始化
├── Stage1.py                    # Stage 1: 空-时跨维度梯度取证检测器
├── Stage2.py                    # Stage 2: 模块级信任权重聚合与防御执行
├── test_cdgf_detector.py        # Stage 1 测试
├── test_stage2_defender.py      # Stage 2 测试
├── cdgf_usage_example.py        # Stage 1 使用示例
└── stage1_stage2_example.py     # Stage 1 + Stage 2 集成示例
```

## Stage 1: CDGF检测器

### 核心功能

空-时跨维度梯度取证检测（Cross-Dimensional Gradient Forensics, CDGF）是一个**永远执行的轻量级侦测模块**，每轮训练必运行。

**主要特性：**
- ✅ 使用Truncated SVD提取低维特征（禁止使用PCA）
- ✅ 计算三类Z-score（幅值、空间方向、时序一致性）
- ✅ Sigmoid归一化输出连续异常分数 $A_i^{mod} \in [0,1]$
- ✅ 时序动量建模（低维空间）
- ✅ 最坏风险原则融合

### 快速开始

```python
from defense import CDGFDetector

# 1. 初始化检测器
detector = CDGFDetector(
    n_components=100,      # SVD降维维度
    alpha=0.8,             # 时序动量系数
    sigmoid_offset=2.5     # Sigmoid偏移量
)

# 2. 设置固定随机子采样索引
module_dims = {
    'backbone': 50000,
    'cls_head': 10000,
    'reg_head': 10000
}
detector.set_fixed_indices(module_dims, subsample_size=5000)

# 3. 执行检测
round_gradients = {
    'backbone': [grad_client_0, grad_client_1, ...],
    'cls_head': [...],
    'reg_head': [...]
}

anomaly_scores, history = detector.detect(round_gradients, round_num)

# 4. 分析结果
# anomaly_scores: {
#     'backbone': [0.1, 0.2, 0.95, ...],
#     'cls_head': [...],
#     'reg_head': [...]
# }
```

### 输入输出

**输入：**
```python
round_gradients = {
    'backbone': [np.ndarray, np.ndarray, ...],  # 每个客户端的backbone梯度
    'cls_head': [...],                           # 每个客户端的cls_head梯度
    'reg_head': [...]                            # 每个客户端的reg_head梯度
}
```

**输出：**
```python
anomaly_scores = {
    'backbone': [0.1, 0.2, 0.95, ...],  # 每个客户端的异常分数 [0, 1]
    'cls_head': [...],
    'reg_head': [...]
}
```

### 核心算法

#### 1. 特征提取

**空间检测（单轮内部）：** 使用Truncated SVD
```python
features = randomized_svd(gradients, n_components=100)
```

**时序检测（跨轮次）：** 使用Fixed Random Subsampling（避免SVD符号翻转）
```python
fixed_indices = np.random.choice(dim, 5000, replace=False)
time_features = gradients[:, fixed_indices]
```

#### 2. 三类Z-score计算

**幅值异常：**
```python
z_norm = 0.6745 * (||g_i|| - median(||g||)) / MAD(||g||)
```

**空间方向异常：**
```python
z_cos_space = -0.6745 * (mean_cos_sim_i - median) / MAD
# 注意：翻转符号，使高值为异常
```

**时序一致性异常：**
```python
z_cos_time = 0.6745 * (cos(g_i, H_i) - median) / MAD
# H_i为历史动量
```

#### 3. Sigmoid归一化

```python
score = expit(z_score - 2.5)  # 映射到[0, 1]
```

#### 4. 最坏风险原则融合

```python
A_i = max(score_norm, score_space, score_time)
```

### 运行测试

```bash
# 运行单元测试
python defense/test_cdgf_detector.py

# 运行使用示例
python defense/cdgf_usage_example.py
```

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `n_components` | int | 100 | SVD降维后的维度数 |
| `alpha` | float | 0.8 | 时序动量系数（推荐0.7~0.9） |
| `sigmoid_offset` | float | 2.5 | Sigmoid归一化偏移量 |
| `modules` | list | ['backbone', 'cls_head', 'reg_head'] | 需要检测的模块列表 |

### 注意事项

1. **禁止使用PCA**：PCA会破坏梯度的稀疏结构
2. **固定随机子采样**：时序检测必须使用固定索引，避免SVD符号翻转问题
3. **模块维度匹配**：`set_fixed_indices`中的维度必须与实际梯度维度一致
4. **连续分数输出**：输出为[0,1]连续值，不是布尔标记

### 集成到联邦学习

在服务器端的训练循环中：

```python
# 初始化
detector = CDGFDetector(...)
detector.set_fixed_indices(module_dims)

for round_num in range(n_rounds):
    # 1. 收集客户端梯度
    round_gradients = collect_client_gradients()
    
    # 2. 执行CDGF检测
    anomaly_scores, _ = detector.detect(round_gradients, round_num)
    
    # 3. 根据异常分数决策（Stage 3）
    if should_trigger_defense(anomaly_scores):
        # 执行Stage 2防御
        trust_weights = compute_trust_weights(anomaly_scores)
        global_model = module_wise_aggregate(round_gradients, trust_weights)
    else:
        # 使用FedAvg
        global_model = fedavg(round_gradients)
```

## 参考文献

该防御策略基于以下设计理念：
- 跨维度梯度取证（空间+时序）
- 模块级解耦检测（Backbone/Cls/Reg）
- 连续异常分数驱动（非二值标记）
- 最坏风险原则融合

---

## Stage 2: 模块级信任权重聚合与防御执行

### 核心功能

**仅在触发时执行的核心防御模块**，基于Stage 1的异常分数进行精细化控制。

**主要特性：**
- ✅ 模块级信任控制（同一客户端在不同模块有不同权重）
- ✅ 无记忆本轮直出（避免单调递减陷阱）
- ✅ 可选EMA恢复机制（适合长期稳定FL环境）
- ✅ 隔离机制（信任值低于阈值的客户端在该模块被剔除）
- ✅ 安全回退（所有客户端都被隔离时使用算术平均）

### 快速开始

```python
from defense import Stage2Defender

# 1. 初始化防御器
defender = Stage2Defender(
    eta=2.0,              # 惩罚强度
    trust_threshold=0.1,  # 隔离阈值
    trust_lower_bound=0.05,
    use_ema=False         # 无记忆模式（推荐）
)

# 2. 初始化信任值
defender.initialize_trust(n_clients=5, initial_trust=1.0)

# 3. 执行防御
global_gradients, trust_history, defense_info = defender.defend(
    anomaly_scores,    # Stage 1输出
    local_gradients    # 客户端梯度
)
```

### 核心算法

#### 1. 信任更新（无记忆模式，推荐）

```python
T_m^{(t)} = \exp(-\eta \cdot A_m^{(t)})
```

**为什么不用累乘？**
- ❌ 错误：`trust *= exp(-eta * score)` → 正常客户端也会死亡
- ✅ 正确：每轮独立计算，因为anomaly_score已包含时序信息

**数学验证：**
- 正常客户端：A=0.1 → T=exp(-0.2)=0.819（稳定）
- 恶意客户端：A=0.9 → T=exp(-1.8)=0.165（被压制）

#### 2. 隔离机制

```python
if trust[module][cid] < trust_threshold:
    trust[module][cid] = 0.0  # 模块级剔除
```

#### 3. 模块级加权聚合

```python
# 每个模块独立聚合
for module_name in modules:
    weighted_sum = sum(
        trust[module_name][cid] * local_grad[cid][module_name]
        for cid in clients if trust[module_name][cid] > 0
    )
    global_grad[module_name] = weighted_sum / total_weight
```

**核心创新：**
- BBox-Poison：只影响reg_head，backbone仍可信
- Class-Poison：只影响cls_head，定位能力保持
- Objn-Poison：同时影响cls+reg，backbone仍安全

### 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `eta` | float | 2.0 | 惩罚强度（推荐2.0~3.0） |
| `trust_threshold` | float | 0.1 | 隔离阈值 |
| `trust_lower_bound` | float | 0.05 | 信任值下界 |
| `use_ema` | bool | False | 是否使用EMA恢复机制 |
| `ema_beta` | float | 0.5 | EMA平滑系数 |

### 运行测试

```bash
# 运行Stage 2单元测试
python defense/test_stage2_defender.py

# 运行Stage 1 + Stage 2集成示例
python defense/stage1_stage2_example.py
```

### 完整集成示例

```python
from defense import CDGFDetector, Stage2Defender

# 初始化
stage1 = CDGFDetector(n_components=100, alpha=0.8)
stage1.set_fixed_indices(module_dims)

stage2 = Stage2Defender(eta=2.0, use_ema=False)
stage2.initialize_trust(n_clients)

for round_num in range(n_rounds):
    # 1. 收集梯度
    round_gradients = collect_client_gradients()
    
    # 2. Stage 1: 检测异常
    anomaly_scores, _ = stage1.detect(round_gradients, round_num)
    
    # 3. Stage 3: 决策是否触发防御
    if should_trigger_defense(anomaly_scores):
        # 4. Stage 2: 执行防御
        local_gradients = convert_format(round_gradients)
        global_gradients, _, _ = stage2.defend(anomaly_scores, local_gradients)
    else:
        # 使用FedAvg
        global_gradients = fedavg(round_gradients)
```

## 许可证

[Your License]