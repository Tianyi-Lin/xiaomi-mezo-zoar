# MeZO 显存分析功能快速使用指南

## 快速开始

### 启用显存分析（最简单的方式）

```bash
# 设置环境变量
export PRINT_MEMORY_SUMMARY=True
export MEMORY_SUMMARY_STEPS=100
export LOG_MEMORY_STATS=True

# 运行训练
bash mezo.sh
```

### 在训练脚本中直接设置

编辑 `mezo.sh`，修改以下行：

```bash
# 显存分析参数
PRINT_MEMORY_SUMMARY=True        # 改为 True 启用详细显存摘要
MEMORY_SUMMARY_STEPS=100         # 每 100 步打印一次
LOG_MEMORY_STATS=True            # 启用基础显存统计
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `PRINT_MEMORY_SUMMARY` | bool | `False` | 是否打印详细的 `torch.cuda.memory_summary()` |
| `MEMORY_SUMMARY_STEPS` | int | `100` | 每多少步打印一次详细显存摘要 |
| `LOG_MEMORY_STATS` | bool | `False` | 是否记录基础显存统计（峰值显存等） |

## 使用场景

### 场景 1: 调试显存问题

```bash
# 每 10 步打印一次，详细分析显存使用
export PRINT_MEMORY_SUMMARY=True
export MEMORY_SUMMARY_STEPS=10
export LOG_MEMORY_STATS=True
bash mezo.sh
```

### 场景 2: 正常训练监控

```bash
# 每 100 步打印一次，平衡信息量和性能
export PRINT_MEMORY_SUMMARY=True
export MEMORY_SUMMARY_STEPS=100
export LOG_MEMORY_STATS=True
bash mezo.sh
```

### 场景 3: 生产环境（只记录基础统计）

```bash
# 不打印详细摘要，只记录基础统计到日志和Wandb
export PRINT_MEMORY_SUMMARY=False
export LOG_MEMORY_STATS=True
bash mezo.sh
```

## 输出位置

1. **控制台日志**: 详细的显存摘要会打印到标准输出
2. **日志文件**: 保存在 `output_dir` 下的日志文件中
3. **Wandb**: 基础显存统计（`gpu_memory_allocated_gb`, `gpu_memory_reserved_gb`）会记录到 Wandb

## 示例输出

### 初始显存摘要

```
================================================================================
Initial CUDA Memory Summary (Before Training)
================================================================================
|===========================================================================|
|                  PyTorch CUDA Memory Summary, Device ID 0                 |
...
```

### 训练过程中的显存摘要（每 N 步）

```
================================================================================
MeZO Step 100 - Detailed CUDA Memory Summary
================================================================================
|===========================================================================|
|                  PyTorch CUDA Memory Summary, Device ID 0                 |
...
```

### 基础显存统计（每步）

```
MeZO step 1: peak allocated 3.4521 GB, peak reserved 4.1234 GB
```

## 注意事项

1. **性能影响**: `torch.cuda.memory_summary()` 需要遍历所有显存分配，会有一定性能开销
   - 建议 `MEMORY_SUMMARY_STEPS >= 10`
   - 不要每步都打印（除非在调试）

2. **日志大小**: 详细的显存摘要会产生大量日志
   - 建议定期清理日志文件
   - 或使用 `MEMORY_SUMMARY_STEPS` 控制打印频率

3. **与 nvidia-smi 的区别**: 
   - `nvidia-smi` 显示的是 PyTorch 缓存分配器保留的显存（包括已释放但未归还的）
   - `torch.cuda.memory_summary()` 显示的是 PyTorch 实际分配的显存（更准确）

## 故障排查

### 问题：显存摘要没有打印

**检查**:
1. 确认 `PRINT_MEMORY_SUMMARY=True`（注意大小写）
2. 确认 `MEMORY_SUMMARY_STEPS` 设置合理（训练步数要 >= 该值）
3. 检查日志中是否有错误信息

### 问题：显存摘要打印太频繁

**解决**: 增加 `MEMORY_SUMMARY_STEPS` 的值，例如：
```bash
export MEMORY_SUMMARY_STEPS=200  # 改为每 200 步打印一次
```

### 问题：训练速度变慢

**解决**: 
1. 增加 `MEMORY_SUMMARY_STEPS` 的值（减少打印频率）
2. 或关闭详细摘要，只使用 `LOG_MEMORY_STATS=True`

## 更多信息

详细说明请参考: [MEZO_MEMORY_SUMMARY.md](./MEZO_MEMORY_SUMMARY.md)

