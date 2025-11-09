# GPU 显存自动记录功能

## 🎯 功能说明

**所有训练方法（Fine-tuning 和 MeZO）都会自动记录 GPU 显存使用情况到 wandb 和命令行。**

## 📊 记录内容

### 1. 基础显存指标（所有训练自动记录）

| 指标 | Wandb 键名 | 含义 | 单位 |
|-----|-----------|------|------|
| **Allocated** | `gpu_memory_allocated_gb` | 实际被张量占用的显存 | GB |
| **Reserved** | `gpu_memory_reserved_gb` | PyTorch 从 CUDA 预留的总显存 | GB |

### 2. 详细激活值分析（可选，需启用 `--profile_memory`）

| 指标 | 说明 |
|-----|------|
| `memory/layer_N/...` | 每层的激活值显存 |
| `memory/total_activation_mb` | 总激活值显存 |
| `memory/peak_memory_gb` | 峰值显存 |

## ✅ 自动记录时机

### 1. **训练初始化时**（仅 MeZO）

```python
# trainer.py 第 286-291 行
initial_metrics = {
    "train_loss": initial_loss.item(),
    "gpu_memory_allocated": torch.cuda.memory_allocated() / 1024**3,
    "gpu_memory_reserved": torch.cuda.memory_reserved() / 1024**3
}
wandb.log(initial_metrics)
```

### 2. **训练过程中每个 logging_steps**

```python
# trainer.py 第 229-264 行（log 方法）
# 每次调用 self.log() 时自动记录
logs["gpu_memory_allocated_gb"] = torch.cuda.memory_allocated() / 1024**3
logs["gpu_memory_reserved_gb"] = torch.cuda.memory_reserved() / 1024**3

# 命令行也输出（跟随 logging_steps）
logger.info(f"Step {step} | GPU Memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")
```

### 3. **训练结束时**

```python
# trainer.py 第 755 行
self.log(metrics)  # 包含最终的显存信息
```

## 🔧 使用方式

### 基础显存记录（自动启用）

```bash
# Fine-tuning（自动记录显存）
TASK=SST2 PRECISION=fp16 MODE=lora bash finetune.sh

# MeZO（自动记录显存）
TASK=SST2 PRECISION=fp16 MODE=lora bash mezo.sh

# 不需要任何额外参数！显存会自动记录到 wandb
```

### 详细激活值分析（可选）

```bash
# 启用详细显存分析（激活值、峰值等）
TASK=SST2 PRECISION=fp16 MODE=lora PROFILE_MEMORY=true bash finetune.sh
```

## 📈 在 Wandb 中查看

### 1. 登录 Wandb

```bash
https://wandb.ai/your-username/mezo
```

### 2. 选择运行

```
点击任意运行（如 SST2-opt-1.3b-lora-fp16-...）
```

### 3. 查看显存曲线

在 **Charts** 页面搜索：
- `gpu_memory_allocated_gb` - 已分配显存
- `gpu_memory_reserved_gb` - 预留显存

或者在 **System** 标签页查看系统资源。

## 🖥️ 命令行输出示例

### Fine-tuning

```bash
2025-11-07 19:30:10 - INFO - Step 0 | GPU Memory: 5.23 GB allocated, 6.15 GB reserved
2025-11-07 19:30:12 - INFO - Step 10 | GPU Memory: 5.28 GB allocated, 6.15 GB reserved
2025-11-07 19:30:14 - INFO - Step 20 | GPU Memory: 5.28 GB allocated, 6.15 GB reserved
2025-11-07 19:30:16 - INFO - Step 30 | GPU Memory: 5.31 GB allocated, 6.15 GB reserved
...
```

### MeZO

```bash
2025-11-07 19:35:22 - INFO - Initial loss: 2.3456
2025-11-07 19:35:22 - INFO - Step 0 | GPU Memory: 4.12 GB allocated, 5.00 GB reserved
2025-11-07 19:35:45 - INFO - Step 100 | GPU Memory: 4.15 GB allocated, 5.00 GB reserved
2025-11-07 19:36:08 - INFO - Step 200 | GPU Memory: 4.15 GB allocated, 5.00 GB reserved
...
```

## 🔍 显存指标解读

### Allocated vs Reserved

```
┌─────────────────────────────────────────┐
│  Reserved Memory (预留显存)              │  ← PyTorch 从 CUDA 申请的总显存
│  ┌───────────────────────────────────┐  │
│  │  Allocated Memory (已分配显存)    │  │  ← 实际被张量占用
│  │  ┌─────────────────────────────┐  │  │
│  │  │ Model Parameters (模型参数) │  │  │
│  │  │ Activations (激活值)        │  │  │
│  │  │ Gradients (梯度)           │  │  │
│  │  │ Optimizer States (优化器)   │  │  │
│  │  └─────────────────────────────┘  │  │
│  │  + PyTorch Memory Cache (缓存)   │  │
│  └───────────────────────────────────┘  │
└─────────────────────────────────────────┘
```

**关系：** `Reserved >= Allocated`

- **Allocated**: 当前实际使用的显存
- **Reserved - Allocated**: PyTorch 的显存缓存池（用于快速分配）

### 典型显存占用（OPT-1.3B）

| 配置 | Allocated | Reserved | 备注 |
|------|----------|----------|------|
| **FP32 Full FT** | ~5.2 GB | ~6.0 GB | 参数 + 梯度 + 优化器 |
| **FP16 Full FT** | ~2.6 GB | ~3.5 GB | 节省 50% |
| **FP16 + LoRA** | ~2.6 GB | ~3.5 GB | LoRA 参数很少 |
| **INT8 + LoRA** | ~1.3 GB | ~2.0 GB | 最省显存 |
| **MeZO FP16** | ~2.6 GB | ~3.0 GB | 不需要梯度和优化器 |

## ⚙️ 配置选项

### 控制显存记录频率

```bash
# 默认：每 1 步记录（finetune/mezo 默认）
LOGGING_STEPS=1 bash finetune.sh

# 每 10 步记录一次（减少 wandb 数据量）
LOGGING_STEPS=10 bash finetune.sh

# 每 100 步记录一次
LOGGING_STEPS=100 bash mezo.sh
```

**注意：**
- wandb 显存曲线会跟随 `LOGGING_STEPS`
- 命令行输出也会跟随 `LOGGING_STEPS`

### 详细显存分析

```bash
# 启用详细激活值分析
PROFILE_MEMORY=true bash finetune.sh

# 自定义分析频率（默认每 10 步）
EXTRA_ARGS="--profile_memory --profile_memory_steps 5" bash finetune.sh
```

## 📊 实际案例

### 案例 1: 对比不同精度的显存占用

```bash
# FP32
TASK=SST2 PRECISION=fp32 MODE=lora bash finetune.sh
# → Reserved: ~6.0 GB

# FP16
TASK=SST2 PRECISION=fp16 MODE=lora bash finetune.sh
# → Reserved: ~3.5 GB (节省 41%)

# INT8
TASK=SST2 PRECISION=int8 MODE=lora bash finetune.sh
# → Reserved: ~2.0 GB (节省 67%)
```

### 案例 2: MeZO vs Fine-tuning 显存对比

```bash
# Fine-tuning FP16 Full
TASK=SST2 PRECISION=fp16 MODE=ft bash finetune.sh
# → Allocated: ~3.8 GB (参数 + 梯度 + 优化器)

# MeZO FP16 Full
TASK=SST2 PRECISION=fp16 MODE=ft bash mezo.sh
# → Allocated: ~2.6 GB (只有参数，不需要梯度！)
```

**MeZO 优势：** 节省 ~30% 显存（不需要存储梯度和优化器状态）

### 案例 3: 监控显存泄漏

如果训练过程中显存持续增长：

```bash
# 查看 wandb 显存曲线
# gpu_memory_allocated_gb 应该稳定，不应该持续增长

# 如果显存增长，检查：
# 1. 是否有未释放的中间变量
# 2. 是否有循环引用
# 3. 是否需要 torch.cuda.empty_cache()
```

## 🐛 故障排查

### 问题 1: Wandb 没有显示显存曲线

**检查：**
```bash
# 1. 确认启用了 wandb
grep "use_wandb" finetune.sh  # 应该看到 --use_wandb True

# 2. 确认有 --report_to wandb
grep "report_to" finetune.sh  # 应该看到 --report_to wandb

# 3. 检查训练日志
grep "gpu_memory" <日志文件>  # 应该看到显存记录
```

### 问题 2: 命令行没有显存输出

**检查：**
```bash
# 确认 logging_steps 设置
echo $LOGGING_STEPS  # 默认应该是 1

# 如果太大（如 1000），显存输出会很少
# 设置为较小的值
LOGGING_STEPS=10 bash finetune.sh
```

### 问题 3: 显存记录值为 0 或 NaN

**原因：** CUDA 不可用或模型在 CPU 上

**检查：**
```bash
# 检查 CUDA
python -c "import torch; print(torch.cuda.is_available())"

# 检查设备
grep "device_map" run.py  # 应该是 'auto' 或 'cuda'
```

## 📝 开发者说明

### 实现位置

**文件：** `trainer.py`

**修改的方法：** `OurTrainer.log()`

```python
# 第 229-264 行
def log(self, logs):
    # 1. 基础显存记录（始终启用）
    if torch.cuda.is_available():
        logs["gpu_memory_allocated_gb"] = torch.cuda.memory_allocated() / 1024**3
        logs["gpu_memory_reserved_gb"] = torch.cuda.memory_reserved() / 1024**3
        
        # 命令行输出
        if self.state.global_step % logging_steps == 0:
            logger.info(f"Step {step} | GPU Memory: ...")
    
    # 2. 详细显存分析（可选）
    if self.memory_profiler is not None:
        mem_stats = self.memory_profiler.log_memory_stats(...)
        logs.update(mem_stats)
    
    # 3. 记录到 wandb（父类方法）
    super().log(logs)
```

### 调用链

```
训练循环
  ↓
_maybe_log_save_evaluate()  [Trainer 父类]
  ↓
self.log(metrics)  [OurTrainer 重写]
  ↓
  ├─ 添加 GPU 显存信息
  └─ super().log(metrics)  [父类记录到 wandb]
```

## 🎉 总结

**现在所有训练（Fine-tuning 和 MeZO）都会自动记录 GPU 显存！**

| 特性 | 状态 | 说明 |
|-----|------|------|
| **自动记录到 Wandb** | ✅ | 每个 logging_steps 记录 |
| **命令行输出** | ✅ | 每个 logging_steps 输出 |
| **支持 Fine-tuning** | ✅ | 所有模式（ft/lora/prefix） |
| **支持 MeZO** | ✅ | 所有模式（ft/lora/prefix） |
| **可配置频率** | ✅ | 通过 LOGGING_STEPS 控制 |
| **详细分析** | ✅ | 可选，PROFILE_MEMORY=true |

**使用方式：** 无需任何修改，直接运行即可！

```bash
# 示例：FP16 + LoRA 训练（自动记录显存）
TASK=SST2 PRECISION=fp16 MODE=lora bash finetune.sh
```

然后在 wandb 中查看 `gpu_memory_allocated_gb` 和 `gpu_memory_reserved_gb` 曲线！🎉

