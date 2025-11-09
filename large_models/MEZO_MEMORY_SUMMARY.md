# MeZO 显存分析功能说明

## 概述

根据 [PyTorch 显存机制分析](https://blog.csdn.net/hxxjxw/article/details/121176061)，训练过程中的显存占用主要包括：

1. **模型参数 (Parameters)** - 模型权重
2. **梯度 (Gradients)** - 反向传播产生的梯度
3. **优化器状态 (Optimizer States)** - 优化器保存的状态（如 Adam 的 momentum）
4. **中间激活值 (Activations)** - **占绝对大头，50%以上**

MeZO 算法通过零阶优化避免了梯度的存储，理论上可以显著减少显存占用。本功能使用 `torch.cuda.memory_summary()` 来详细分析 MeZO 训练过程中的显存使用情况。

## 功能特性

### 1. 详细的显存摘要打印

使用 PyTorch 的 `torch.cuda.memory_summary()` API 打印详细的显存信息，包括：
- 已分配显存 (Allocated Memory)
- 已保留显存 (Reserved Memory)
- 峰值显存 (Peak Memory)
- 显存分配器统计信息
- 各张量的显存占用详情

### 2. 灵活的配置选项

- **`--print_memory_summary`**: 是否启用详细的显存摘要打印
- **`--memory_summary_steps`**: 每多少步打印一次（默认 100 步）
- **`--log_memory_stats`**: 是否记录基础显存统计（峰值显存等）

## 使用方法

### 方法 1: 通过环境变量（推荐）

```bash
# 启用显存摘要打印，每 100 步打印一次
export PRINT_MEMORY_SUMMARY=True
export MEMORY_SUMMARY_STEPS=100
export LOG_MEMORY_STATS=True

# 运行 MeZO 训练
bash mezo.sh
```

### 方法 2: 直接在命令行传递参数

```bash
python run.py \
    --trainer zo \
    --print_memory_summary True \
    --memory_summary_steps 100 \
    --log_memory_stats True \
    ...  # 其他参数
```

### 方法 3: 修改 mezo.sh 脚本

在 `mezo.sh` 中直接设置环境变量：

```bash
# 显存分析参数
PRINT_MEMORY_SUMMARY=True
MEMORY_SUMMARY_STEPS=100
LOG_MEMORY_STATS=True
```

## 输出示例

### 初始显存摘要（训练开始前）

```
================================================================================
Initial CUDA Memory Summary (Before Training)
================================================================================
|===========================================================================|
|                  PyTorch CUDA Memory Summary, Device ID 0                 |
|---------------------------------------------------------------------------|
|            CUDA OOMs: 0            |        cudaMalloc retries: 0          |
|===========================================================================|
|        Metric         | Cur Usage  | Peak Usage | Tot Alloc  | Tot Freed  |
|---------------------------------------------------------------------------|
|  Allocated memory     |    2.34 GB  |    2.34 GB  |    2.34 GB |    0.00 GB |
|       from large pool |    2.00 GB  |    2.00 GB  |    2.00 GB |    0.00 GB |
|       from small pool |  340.00 MB  |  340.00 MB  |  340.00 MB |    0.00 MB |
|---------------------------------------------------------------------------|
|  Active memory        |    2.34 GB  |    2.34 GB  |    2.34 GB |    0.00 GB |
|       from large pool |    2.00 GB  |    2.00 GB  |    2.00 GB |    0.00 GB |
|       from small pool |  340.00 MB  |  340.00 MB  |  340.00 MB |    0.00 MB |
|---------------------------------------------------------------------------|
|  Reserved memory      |    2.50 GB  |    2.50 GB  |    2.50 GB |    0.00 GB |
|       from large pool |    2.00 GB  |    2.00 GB  |    2.00 GB |    0.00 GB |
|       from small pool |  500.00 MB  |  500.00 MB  |  500.00 MB |    0.00 MB |
|---------------------------------------------------------------------------|
|  Inactive split       |    0.00 GB  |    0.00 GB  |    0.00 GB |    0.00 GB |
|       from large pool |    0.00 GB  |    0.00 GB  |    0.00 GB |    0.00 GB |
|       from small pool |    0.00 MB  |    0.00 MB  |    0.00 MB |    0.00 MB |
|===========================================================================|
|  Allocations                  | Size         | Device ID | Type          |
|---------------------------------------------------------------------------|
|  Parameter                    | 1.20 GB      | 0         | float16     |
|  Buffer                        | 140.00 MB   | 0         | float16     |
|  Activation (forward pass)     | 800.00 MB   | 0         | float16     |
|  Temporary tensors            | 200.00 MB   | 0         | float16     |
|===========================================================================|
================================================================================
```

### 训练过程中的显存摘要（每 N 步）

```
================================================================================
MeZO Step 100 - Detailed CUDA Memory Summary
================================================================================
|===========================================================================|
|                  PyTorch CUDA Memory Summary, Device ID 0                 |
|---------------------------------------------------------------------------|
|            CUDA OOMs: 0            |        cudaMalloc retries: 0          |
|===========================================================================|
|        Metric         | Cur Usage  | Peak Usage | Tot Alloc  | Tot Freed  |
|---------------------------------------------------------------------------|
|  Allocated memory     |    3.45 GB  |    4.20 GB  |   15.60 GB |   12.15 GB |
|       from large pool |    3.00 GB  |    3.80 GB  |   14.00 GB |   11.00 GB |
|       from small pool |  450.00 MB  |  400.00 MB  |    1.60 GB |    1.15 GB |
|---------------------------------------------------------------------------|
|  Active memory        |    3.45 GB  |    4.20 GB  |   15.60 GB |   12.15 GB |
|       from large pool |    3.00 GB  |    3.80 GB  |   14.00 GB |   11.00 GB |
|       from small pool |  450.00 MB  |  400.00 MB  |    1.60 GB |    1.15 GB |
|---------------------------------------------------------------------------|
|  Reserved memory      |    4.00 GB  |    4.50 GB  |    4.50 GB |    0.50 GB |
|       from large pool |    3.50 GB  |    4.00 GB  |    4.00 GB |    0.50 GB |
|       from small pool |  500.00 MB  |  500.00 MB  |  500.00 MB |    0.00 MB |
|---------------------------------------------------------------------------|
|  Inactive split       |    0.55 GB  |    0.55 GB  |    0.55 GB |    0.00 GB |
|       from large pool |    0.50 GB  |    0.50 GB  |    0.50 GB |    0.00 GB |
|       from small pool |   50.00 MB  |   50.00 MB  |   50.00 MB |    0.00 MB |
|===========================================================================|
|  Allocations                  | Size         | Device ID | Type          |
|---------------------------------------------------------------------------|
|  Parameter                    | 1.20 GB      | 0         | float16     |
|  Buffer                        | 140.00 MB   | 0         | float16     |
|  Activation (forward pass)    | 1.80 GB     | 0         | float16     |
|  Temporary tensors            | 310.00 MB   | 0         | float16     |
|===========================================================================|
================================================================================
```

## 显存分析要点

### 1. 已分配 vs 已保留显存

- **Allocated Memory**: PyTorch 实际使用的显存
- **Reserved Memory**: PyTorch 从 CUDA 分配器保留的显存（包括缓存）

根据 [PyTorch 显存机制](https://blog.csdn.net/hxxjxw/article/details/121176061)，PyTorch 使用**缓存分配器**来管理显存。即使张量被释放，显存也不会立即归还给 GPU，而是保留在缓存中等待下次使用。这就是为什么 `nvidia-smi` 看到的显存占用可能比实际使用的多。

### 2. MeZO 的显存优势

MeZO 算法通过以下方式减少显存占用：

1. **无梯度存储**: MeZO 不需要存储梯度，避免了反向传播产生的梯度显存
2. **无优化器状态**: MeZO 不需要 Adam 等优化器的状态（momentum、variance 等）
3. **激活值管理**: 使用 `torch.inference_mode()` 自动释放中间激活值

### 3. 激活值显存分析

从 `memory_summary` 中可以看到：
- **Activation (forward pass)**: 前向传播产生的激活值显存
- 这是训练过程中显存占用的大头（通常 >50%）

MeZO 使用 `torch.inference_mode()` 来避免保存激活值，从而显著减少显存占用。

## 性能考虑

### 打印频率建议

- **调试阶段**: `MEMORY_SUMMARY_STEPS=10` - 每 10 步打印一次，便于详细分析
- **正常训练**: `MEMORY_SUMMARY_STEPS=100` - 每 100 步打印一次，平衡信息量和日志大小
- **生产环境**: `PRINT_MEMORY_SUMMARY=False` - 关闭详细打印，只使用 `LOG_MEMORY_STATS=True` 记录基础统计

### 对训练速度的影响

`torch.cuda.memory_summary()` 需要遍历所有显存分配，会有一定的性能开销。建议：
- 不要每步都打印（`MEMORY_SUMMARY_STEPS >= 10`）
- 在需要详细分析时才启用

## 与 nvidia-smi 的区别

| 工具 | 显示内容 | 说明 |
|------|---------|------|
| `nvidia-smi` | PyTorch 缓存分配器保留的显存 | 包括已释放但未归还的显存 |
| `torch.cuda.memory_summary()` | PyTorch 实际分配的显存 | 更准确反映实际使用情况 |
| `torch.cuda.memory_allocated()` | 当前已分配的显存 | 快速查询，适合日志记录 |

**建议**: 使用 `torch.cuda.memory_summary()` 进行详细分析，使用 `torch.cuda.memory_allocated()` 进行常规监控。

## 相关参数说明

### `--print_memory_summary`
- **类型**: `bool`
- **默认值**: `False`
- **说明**: 是否启用详细的 `torch.cuda.memory_summary()` 打印

### `--memory_summary_steps`
- **类型**: `int`
- **默认值**: `100`
- **说明**: 每多少步打印一次详细的显存摘要（仅在 `print_memory_summary=True` 时生效）

### `--log_memory_stats`
- **类型**: `bool`
- **默认值**: `False`
- **说明**: 是否记录基础显存统计信息（峰值显存、当前显存等），这些信息会记录到日志和 Wandb

## 示例：完整的显存分析训练

```bash
# 设置环境变量
export TASK=SST2
export MODEL=facebook/opt-1.3b
export MODE=lora
export PRECISION=fp16
export BS=16
export STEPS=1000

# 启用显存分析
export PRINT_MEMORY_SUMMARY=True
export MEMORY_SUMMARY_STEPS=50
export LOG_MEMORY_STATS=True

# 运行训练
bash mezo.sh
```

训练日志中会包含：
1. 训练开始前的初始显存摘要
2. 每 50 步的详细显存摘要
3. 每步的基础显存统计（峰值显存等）

## 参考资源

- [PyTorch 显存机制与显存占用分析](https://blog.csdn.net/hxxjxw/article/details/121176061)
- [PyTorch CUDA Memory Management](https://pytorch.org/docs/stable/notes/cuda.html#memory-management)
- [torch.cuda.memory_summary() 文档](https://pytorch.org/docs/stable/generated/torch.cuda.memory_summary.html)

