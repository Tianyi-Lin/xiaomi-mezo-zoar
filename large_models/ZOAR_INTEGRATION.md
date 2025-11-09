# ZoAR 算法集成说明

## 概述

已成功将 ZoAR (Zeroth-Order Adaptive Regularization) 算法从 `/hpc2hdd/home/tianyilin/MeZO/zoar/ZoAR-main` 集成到 `/hpc2hdd/home/tianyilin/MeZO/large_models` 中。

## 集成内容

### 1. 修改的文件

#### `run.py`
- 添加了 ZoAR 相关参数：
  - `opt_name`: 优化器名称（"vanilla" 用于 MeZO，"zoar" 用于 ZoAR）
  - `opt_type`: 优化器类型（"sgd"、"adam" 或 "radazo"）
  - `num_histories`: ZoAR 的历史记录数量（默认 15）

#### `trainer.py`
- 添加了 ZoAR 变量初始化：
  - `self.rl_past`: ZoAR 历史跟踪
  - `self.projected_seeds`: 存储随机种子列表
  - `self.projected_grad`: 存储投影梯度（vanilla 是列表，ZoAR 是 tensor）

- 添加了新方法：
  - `do_step()`: 根据 `opt_name` 分发到 `zo_step` 或 `zoar_step`
  - `zoar_step()`: ZoAR 算法的核心实现
  
- 修改了 `zo_update()` 方法：
  - 支持 vanilla MeZO 和 ZoAR 两种模式
  - 实现了 Adam/RadAZO/SGD 优化器
  - 正确处理多个种子和梯度的累积

- 修改了训练循环：
  - 调用 `do_step()` 而不是直接调用 `zo_step()`

### 2. 新增的文件

#### `zoar.sh`
- ZoAR 训练脚本
- 包含 ZoAR 特定的参数配置
- 默认参数设置：
  - `OPT_NAME=zoar`
  - `OPT_TYPE=radazo`
  - `NUM_HISTORIES=15`
  - `LR=5e-5`（比 MeZO 更高的学习率）
  - `EPS=1e-2`（比 MeZO 更大的 epsilon）

## 使用方法

### 运行 vanilla MeZO
```bash
TASK=SST2 bash mezo.sh
```

### 运行 ZoAR
```bash
TASK=SST2 bash zoar.sh
```

### 自定义 ZoAR 参数
```bash
# 使用 Adam 优化器，10 个历史记录
TASK=SST2 OPT_TYPE=adam NUM_HISTORIES=10 bash zoar.sh

# 使用 SGD 优化器
TASK=SST2 OPT_TYPE=sgd bash zoar.sh

# 修改学习率和 epsilon
TASK=SST2 LR=1e-4 EPS=1e-3 bash zoar.sh
```

### 切换算法
只需要在运行脚本时指定不同的脚本即可：
- **MeZO**: `bash mezo.sh`
- **ZoAR**: `bash zoar.sh`

## ZoAR 算法说明

### 关键区别

| 特性 | vanilla MeZO | ZoAR |
|------|-------------|------|
| 梯度估计 | 单次采样 | 多次历史采样 |
| `projected_seeds` | 单元素列表 | 多元素列表 |
| `projected_grad` | 标量列表 | tensor |
| 历史追踪 | 无 | `rl_past` 存储历史 reward |
| 推荐学习率 | 1e-5 | 5e-5 |
| 推荐 epsilon | 1e-3 | 1e-2 |

### ZoAR 工作流程

1. **梯度估计阶段** (`zoar_step`)：
   - 对每个 batch，生成随机扰动
   - 计算 `reward_p = loss(θ + εz)` 和 `reward_m = loss(θ - εz)`
   - 将 `[reward_p, seed]` 和 `[reward_m, seed]` 添加到历史 `rl_past`
   - 保持最近 `(num_histories + 1) * 2` 个历史记录
   - 计算归一化的 rewards 作为 `projected_grad`

2. **参数更新阶段** (`zo_update`)：
   - 对每个参数，使用所有历史种子重新生成扰动
   - 计算加权梯度估计：`grad = Σ(projected_grad[i] * z[i]) / len(seeds)`
   - 使用 Adam/RadAZO/SGD 更新参数

### 优化器类型

- **sgd**: 标准随机梯度下降
- **adam**: Adam 优化器（β1=0.9, β2=0.99）
- **radazo**: RadAZO 优化器（使用一阶矩的平方作为二阶矩估计）

## 参数建议

### 小模型（< 1B 参数）
```bash
OPT_TYPE=adam
NUM_HISTORIES=10
LR=5e-5
EPS=1e-2
```

### 大模型（> 1B 参数）
```bash
OPT_TYPE=radazo
NUM_HISTORIES=15
LR=1e-5
EPS=1e-2
```

## Wandb 日志

两个脚本都配置了 wandb 日志记录，项目名称为 "mezo"。运行名称会自动包含关键参数，便于比较不同配置。

## 注意事项

1. **显存使用**: ZoAR 需要维护历史记录，可能会比 vanilla MeZO 使用稍多的显存
2. **收敛速度**: ZoAR 通常收敛更快，但每步计算时间稍长
3. **超参数**: ZoAR 对学习率和 epsilon 的选择可能比 MeZO 更敏感
4. **批次大小**: 建议保持与 MeZO 相同的批次大小

## 验证

集成完成后，可以运行以下命令验证：

```bash
# 测试 vanilla MeZO
TASK=SST2 STEPS=10 bash mezo.sh

# 测试 ZoAR
TASK=SST2 STEPS=10 bash zoar.sh
```

两个脚本都应该正常运行并输出训练日志。



