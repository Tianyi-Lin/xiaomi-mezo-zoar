# PyTorch Profiler 算子级别显存分析使用指南

## 概述

根据 [PyTorch Profiler 教程](https://pytorch-cn.com/tutorials/recipes/recipes/profiler_recipe.html)，PyTorch Profiler 可以提供算子级别（operator-level）的性能和显存分析，帮助识别：

1. **算子执行时间**: 哪些算子消耗最多的 CPU/CUDA 时间
2. **算子显存占用**: 哪些算子占用最多显存
3. **张量形状**: 每个算子处理的张量形状
4. **堆栈跟踪**: 算子调用的代码位置

这比 `torch.cuda.memory_summary()` 更详细，可以精确定位到具体的算子和代码行。

## 功能特性

### 1. 算子级别分析

- **CPU 时间分析**: 每个算子在 CPU 上的执行时间
- **CUDA 时间分析**: 每个算子在 GPU 上的执行时间
- **显存分析**: 每个算子分配和释放的显存大小
- **张量形状记录**: 记录输入输出张量的形状

### 2. Chrome Trace 可视化

Profiler 会导出 Chrome trace 格式的文件，可以在 Chrome 浏览器中可视化：
1. 打开 Chrome 浏览器
2. 访问 `chrome://tracing`
3. 加载导出的 `.json` 文件
4. 查看时间线和算子执行情况

### 3. 分析周期（Schedule）

Profiler 使用分析周期来避免持续分析造成的性能开销：
- **Wait**: 等待 N 步后开始分析（跳过初始化开销）
- **Warmup**: 预热 N 步（丢弃结果，排除初始化影响）
- **Active**: 主动分析 N 步（记录详细数据）
- **Repeat**: 重复上述周期 N 次

## 使用方法

### 方法 1: 通过环境变量（推荐）

```bash
# 启用 PyTorch Profiler
export USE_PROFILER=True
export PROFILER_WAIT=1      # 等待 1 步
export PROFILER_WARMUP=1    # 预热 1 步
export PROFILER_ACTIVE=3    # 主动分析 3 步
export PROFILER_REPEAT=2    # 重复 2 次周期

# 运行训练
MODEL=facebook/opt-1.3b TASK=SST2 MODE=lora LR=1e-4 EPS=1e-3 BS=8 STEPS=100 bash mezo.sh
```

### 方法 2: 在命令行直接设置

```bash
MODEL=facebook/opt-1.3b TASK=SST2 MODE=lora \
USE_PROFILER=True PROFILER_WAIT=1 PROFILER_WARMUP=1 PROFILER_ACTIVE=3 PROFILER_REPEAT=2 \
bash mezo.sh
```

### 方法 3: 修改 mezo.sh 脚本

在 `mezo.sh` 中设置：

```bash
# PyTorch Profiler 参数
USE_PROFILER=True
PROFILER_WAIT=1
PROFILER_WARMUP=1
PROFILER_ACTIVE=3
PROFILER_REPEAT=2
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `USE_PROFILER` | bool | `False` | 是否启用 PyTorch Profiler |
| `PROFILER_WAIT` | int | `1` | 等待步数（跳过初始化） |
| `PROFILER_WARMUP` | int | `1` | 预热步数（结果丢弃） |
| `PROFILER_ACTIVE` | int | `3` | 主动分析步数（记录数据） |
| `PROFILER_REPEAT` | int | `2` | 重复周期次数 |

## 分析周期示例

假设 `PROFILER_WAIT=1, PROFILER_WARMUP=1, PROFILER_ACTIVE=3, PROFILER_REPEAT=2`：

```
Step 0: Wait (跳过)
Step 1: Warmup (开始分析但丢弃结果)
Step 2-4: Active (主动分析，记录数据) ← 第 1 个周期
Step 5: Wait (跳过)
Step 6: Warmup (开始分析但丢弃结果)
Step 7-9: Active (主动分析，记录数据) ← 第 2 个周期
Step 10+: 停止分析
```

在 Step 4 和 Step 9 结束时，profiler 会：
1. 打印算子统计表格到日志
2. 导出 Chrome trace 文件到 `profiler_traces/` 目录

## 输出内容

### 1. 日志输出（按 CUDA 时间排序）

```
================================================================================
PyTorch Profiler Results - Step 4
================================================================================

Top operators by CUDA time:
-----------------------  ------------  ------------  ------------  ------------
                   Name    Self CPU %      Self CPU   CPU total %     CPU total
-----------------------  ------------  ------------  ------------  ------------
         aten::addmm         5.00%       2.500ms        10.00%       5.000ms
       aten::linear         2.00%       1.000ms        15.00%       7.500ms
    aten::layer_norm         3.00%       1.500ms         8.00%       4.000ms
      aten::embedding         1.50%       0.750ms         6.00%       3.000ms
         aten::matmul         4.50%       2.250ms        12.00%       6.000ms
-----------------------  ------------  ------------  ------------  ------------
Self CPU time total: 50.000ms
Self CUDA time total: 45.000ms

Top operators by memory usage:
-----------------------  ------------  ------------  ------------  ------------
                   Name    CPU Mem      Self CPU Mem     CUDA Mem  Self CUDA Mem
-----------------------  ------------  ------------  ------------  ------------
         aten::addmm      100.00 Mb       50.00 Mb      200.00 Mb     100.00 Mb
       aten::linear      150.00 Mb       30.00 Mb      300.00 Mb      80.00 Mb
    aten::layer_norm       80.00 Mb       40.00 Mb      160.00 Mb      70.00 Mb
      aten::embedding       60.00 Mb       35.00 Mb      120.00 Mb      60.00 Mb
         aten::matmul      120.00 Mb       60.00 Mb      240.00 Mb     110.00 Mb
-----------------------  ------------  ------------  ------------  ------------

Exported trace to: result/SST2-opt-1.3b-mezo-lora-4000-8-0.0001-0.001-0/profiler_traces/trace_step_4.json
================================================================================
```

### 2. Chrome Trace 文件

导出的 `.json` 文件可以在 Chrome 中可视化：
- 时间线视图：显示每个算子的开始/结束时间
- 显存分配视图：显示显存的分配和释放
- 堆栈跟踪：点击算子可查看调用栈

**如何查看**:
1. 打开 Chrome 浏览器
2. 地址栏输入 `chrome://tracing`
3. 点击 "Load" 按钮
4. 选择 `profiler_traces/trace_step_*.json` 文件
5. 使用 WASD 键导航，滚轮缩放

## 使用场景

### 场景 1: 快速分析（调试显存问题）

```bash
# 短周期，快速定位问题
export USE_PROFILER=True
export PROFILER_WAIT=5       # 等待 5 步稳定
export PROFILER_WARMUP=1     # 预热 1 步
export PROFILER_ACTIVE=2     # 只分析 2 步
export PROFILER_REPEAT=1     # 只做 1 次
export STEPS=20              # 总共训练 20 步

bash mezo.sh
```

### 场景 2: 详细分析（优化性能）

```bash
# 多个周期，收集更多数据
export USE_PROFILER=True
export PROFILER_WAIT=10      # 等待 10 步
export PROFILER_WARMUP=2     # 预热 2 步
export PROFILER_ACTIVE=5     # 分析 5 步
export PROFILER_REPEAT=3     # 重复 3 次
export STEPS=100             # 总共训练 100 步

bash mezo.sh
```

### 场景 3: 周期性采样（长时间训练）

```bash
# 在长时间训练中定期采样
export USE_PROFILER=True
export PROFILER_WAIT=100     # 等待 100 步
export PROFILER_WARMUP=1
export PROFILER_ACTIVE=3
export PROFILER_REPEAT=5     # 在不同阶段采样 5 次
export STEPS=10000           # 长时间训练

bash mezo.sh
```

## 性能影响

### Profiler 开销

PyTorch Profiler 会增加一定的性能开销：
- **Wait 阶段**: 无开销
- **Warmup/Active 阶段**: 约 5-10% 的性能开销
- **导出 trace**: 约 1-2 秒

建议：
- 不要在生产训练中持续启用
- 使用 `PROFILER_REPEAT` 限制分析周期
- 分析完成后关闭 profiler

## 与其他显存分析工具的对比

| 工具 | 粒度 | 开销 | 适用场景 |
|------|------|------|---------|
| `nvidia-smi` | 进程级 | 无 | 快速查看总显存占用 |
| `torch.cuda.memory_summary()` | 张量级 | 低 | 查看显存分配情况 |
| **PyTorch Profiler** | **算子级** | **中** | **详细分析哪些算子占用显存** |

## 结合使用建议

```bash
# 同时启用多种显存分析工具
MODEL=facebook/opt-1.3b TASK=SST2 MODE=lora LR=1e-4 EPS=1e-3 BS=8 STEPS=100 \
PRINT_MEMORY_SUMMARY=True MEMORY_SUMMARY_STEPS=50 \
LOG_MEMORY_STATS=True \
USE_PROFILER=True PROFILER_WAIT=5 PROFILER_WARMUP=1 PROFILER_ACTIVE=3 PROFILER_REPEAT=2 \
bash mezo.sh
```

这样可以得到：
1. 每 50 步的 `torch.cuda.memory_summary()` 输出（张量级）
2. 每步的基础显存统计（allocated/reserved）
3. 详细的算子级别性能和显存分析（Profiler）
4. Chrome trace 可视化文件

## 常见问题

### Q1: Profiler 没有输出？

**检查**:
- 确认 `USE_PROFILER=True`
- 确认训练步数 >= `PROFILER_WAIT + PROFILER_WARMUP + PROFILER_ACTIVE`
- 检查日志中是否有 "PyTorch Profiler enabled" 信息

### Q2: trace 文件在哪里？

**位置**: `{output_dir}/profiler_traces/trace_step_{N}.json`

例如：`result/SST2-opt-1.3b-mezo-lora-4000-8-0.0001-0.001-0/profiler_traces/`

### Q3: 如何只分析显存，不分析性能？

Profiler 同时分析性能和显存，无法单独关闭。如果只需要显存信息，使用 `PRINT_MEMORY_SUMMARY=True` 替代。

### Q4: 训练速度变慢太多？

减少分析步数和周期：
```bash
export PROFILER_ACTIVE=1  # 只分析 1 步
export PROFILER_REPEAT=1  # 只做 1 次
```

## 参考资源

- [PyTorch Profiler 教程](https://pytorch-cn.com/tutorials/recipes/recipes/profiler_recipe.html)
- [PyTorch Profiler 官方文档](https://pytorch.org/docs/stable/profiler.html)
- [Chrome Tracing 使用指南](https://www.chromium.org/developers/how-tos/trace-event-profiling-tool/)

## 完整示例

```bash
#!/bin/bash

# 算子级别显存分析 - MeZO + LoRA
MODEL=facebook/opt-1.3b
TASK=SST2
MODE=lora
LR=1e-4
EPS=1e-3
BS=8
STEPS=50  # 短时间训练用于分析

# 启用 PyTorch Profiler
USE_PROFILER=True
PROFILER_WAIT=5
PROFILER_WARMUP=1
PROFILER_ACTIVE=3
PROFILER_REPEAT=2

# 同时启用基础显存监控
LOG_MEMORY_STATS=True
PRINT_MEMORY_SUMMARY=True
MEMORY_SUMMARY_STEPS=20

bash mezo.sh
```

运行后查看：
1. 日志中的算子统计表格
2. `profiler_traces/` 目录中的 Chrome trace 文件
3. 使用 Chrome 浏览器打开 trace 文件进行可视化分析

