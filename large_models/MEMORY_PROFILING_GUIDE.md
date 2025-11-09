# 激活值显存监控指南

## 📊 为什么需要监控激活值？

在 LoRA 训练中，虽然可训练参数很少，但**激活值（activations）仍然会占用大量显存**：

- **模型参数**: LoRA 大幅减少 ✅
- **梯度**: LoRA 大幅减少 ✅  
- **优化器状态**: LoRA 大幅减少 ✅
- **激活值**: LoRA **没有减少** ❌ ← **主要瓶颈**

本工具可以帮助你：
1. 统计每层激活值的显存占用
2. 找出显存占用最大的层
3. 评估优化措施的效果（如梯度检查点）
4. 实时监控训练过程中的显存变化

---

## 🚀 快速开始

### 1. 基础使用

```python
from memory_profiler import MemoryProfiler

# 初始化监控器
profiler = MemoryProfiler(model, enabled=True)

# 注册钩子（开始监控）
profiler.register_hooks()

# 训练循环
for step, batch in enumerate(train_dataloader):
    # 记录快照
    profiler.snapshot(f"step_{step}_before")
    
    # 你的训练代码
    loss = training_step(model, batch)
    
    # 定期记录统计
    if step % 10 == 0:
        stats = profiler.log_memory_stats(step=step)
        print(f"激活值显存: {stats['memory/total_activation_gb']:.2f} GB")

# 生成报告
print(profiler.get_detailed_report())
profiler.save_report("memory_report.txt")
```

### 2. 集成到现有训练代码

#### 方法 A：修改 `run.py` 或训练脚本

在模型加载后添加：

```python
# 在 run.py 中，模型加载后
from memory_profiler import MemoryProfiler

# 初始化监控
memory_profiler = MemoryProfiler(model, enabled=args.profile_memory)
if args.profile_memory:
    memory_profiler.register_hooks()
    logger.info("Memory profiling enabled")
```

在训练循环中添加：

```python
# 在每个训练步骤中
if args.profile_memory and step % args.logging_steps == 0:
    stats = memory_profiler.log_memory_stats(step=step, wandb_log=True)
```

在训练结束后添加：

```python
# 训练结束
if args.profile_memory:
    report_path = os.path.join(args.output_dir, "memory_report.txt")
    memory_profiler.save_report(report_path)
    logger.info(f"Memory report saved to {report_path}")
    memory_profiler.remove_hooks()
```

#### 方法 B：修改 `trainer.py`

在 `OurTrainer` 类中添加显存监控：

```python
class OurTrainer(Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # 添加显存监控器
        if hasattr(self.args, 'profile_memory') and self.args.profile_memory:
            from memory_profiler import MemoryProfiler
            self.memory_profiler = MemoryProfiler(self.model, enabled=True)
            self.memory_profiler.register_hooks()
        else:
            self.memory_profiler = None
    
    def training_step(self, model, inputs):
        # 训练步骤前的快照
        if self.memory_profiler:
            self.memory_profiler.snapshot("before_forward")
        
        # 原有的训练步骤代码
        loss = super().training_step(model, inputs)
        
        # 训练步骤后的快照
        if self.memory_profiler:
            self.memory_profiler.snapshot("after_backward")
        
        return loss
    
    def log(self, logs):
        # 添加显存统计到日志
        if self.memory_profiler and self.state.global_step % self.args.logging_steps == 0:
            mem_stats = self.memory_profiler.log_memory_stats(
                step=self.state.global_step,
                wandb_log=False
            )
            logs.update(mem_stats)
        
        super().log(logs)
```

### 3. 添加命令行参数

在 `run.py` 中添加参数：

```python
parser.add_argument(
    "--profile_memory",
    action="store_true",
    help="启用显存监控，记录激活值的显存占用"
)
```

在 `finetune.sh` 中使用：

```bash
# 在脚本中添加
PROFILE_MEMORY=${PROFILE_MEMORY:-false}

if [ "$PROFILE_MEMORY" == "true" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --profile_memory"
fi
```

运行时启用：

```bash
PROFILE_MEMORY=true bash finetune.sh
```

---

## 📈 输出示例

### 终端输出

```
================================================================================
显存使用详细报告
================================================================================

整体显存使用:
  已分配: 12.34 GB
  已保留: 14.56 GB
  峰值分配: 15.67 GB
  峰值保留: 16.00 GB

激活值显存占用 (总计: 3456.78 MB = 3.38 GB):
层名称                                              输入(MB)      输出(MB)      总计(MB)    
--------------------------------------------------------------------------------
model.decoder.layers.23.self_attn                     234.56        234.56        469.12
model.decoder.layers.22.self_attn                     234.56        234.56        469.12
model.decoder.layers.21.self_attn                     234.56        234.56        469.12
...
```

### WandB 日志

监控器会自动记录以下指标到 WandB：

- `memory/allocated_gb`: 当前已分配显存
- `memory/reserved_gb`: 当前已保留显存
- `memory/max_allocated_gb`: 峰值已分配显存
- `memory/total_activation_gb`: 激活值总显存占用

---

## 🔧 高级用法

### 只监控特定层

```python
# 只监控 attention 层
attention_layers = [name for name, _ in model.named_modules() 
                   if 'attn' in name or 'attention' in name]
profiler.register_hooks(monitor_layers=attention_layers)

# 只监控 LoRA 层
lora_layers = [name for name, _ in model.named_modules() if 'lora' in name]
profiler.register_hooks(monitor_layers=lora_layers)
```

### 对比优化效果

```python
# 训练前
profiler1 = MemoryProfiler(model, enabled=True)
profiler1.register_hooks()
# ... 训练一个 epoch ...
baseline_stats = profiler1.log_memory_stats()

# 启用梯度检查点
model.gradient_checkpointing_enable()
profiler2 = MemoryProfiler(model, enabled=True)
profiler2.register_hooks()
# ... 再训练一个 epoch ...
optimized_stats = profiler2.log_memory_stats()

# 计算节省的显存
saved = baseline_stats['memory/max_allocated_gb'] - optimized_stats['memory/max_allocated_gb']
print(f"梯度检查点节省显存: {saved:.2f} GB")
```

### 自定义快照标签

```python
# 细粒度的快照
profiler.snapshot("epoch_1_start")
profiler.snapshot("after_forward_pass")
profiler.snapshot("after_backward_pass")
profiler.snapshot("after_optimizer_step")
profiler.snapshot("epoch_1_end")

# 查看快照历史
for snapshot in profiler.memory_snapshots:
    print(f"{snapshot['tag']}: {snapshot['memory_allocated_mb']:.2f} MB")
```

---

## 💡 优化建议

根据监控结果，你可以采取以下优化措施：

### 1. 启用梯度检查点
如果激活值占用过大：

```python
# 在模型加载后
model.gradient_checkpointing_enable()
```

或在命令行中：

```bash
python run.py --gradient_checkpointing ...
```

**效果**：可减少 30-50% 的激活值显存占用  
**代价**：增加 20-30% 的训练时间

### 2. 减小 Batch Size
```bash
BS=4 bash finetune.sh  # 而不是 BS=8
```

**效果**：线性减少激活值显存  
**代价**：可能影响收敛速度

### 3. 使用更激进的量化
```bash
PRECISION=int8 bash finetune.sh
```

**效果**：减少模型参数和激活值显存  
**代价**：可能略微降低精度

### 4. 使用混合精度训练
```bash
PRECISION=fp16 bash finetune.sh  # 或 bf16
```

**效果**：减少 50% 的激活值显存  
**代价**：几乎无（现代 GPU 支持很好）

### 5. 减少序列长度
如果可能，减少输入序列的最大长度。

**效果**：显著减少 Transformer 的激活值（O(n²) 复杂度）

---

## 🐛 故障排除

### 问题 1：钩子导致训练变慢

**解决方案**：只监控关键层或减少监控频率

```python
# 只在前几步监控
if step < 10:
    profiler.register_hooks()
else:
    profiler.remove_hooks()
```

### 问题 2：显存占用统计不准确

**解决方案**：确保在正确的时机记录快照

```python
torch.cuda.synchronize()  # 等待 CUDA 操作完成
profiler.snapshot("accurate_snapshot")
```

### 问题 3：WandB 日志过多

**解决方案**：减少日志频率

```python
if step % (args.logging_steps * 10) == 0:  # 每 10 个 logging_steps 记录一次
    profiler.log_memory_stats(step=step, wandb_log=True)
```

---

## 📚 参考资料

- PyTorch Memory Management: https://pytorch.org/docs/stable/notes/cuda.html
- Gradient Checkpointing: https://pytorch.org/docs/stable/checkpoint.html
- LoRA Paper: https://arxiv.org/abs/2106.09685

---

## 🔗 相关工具

- `torch.cuda.memory_summary()`: PyTorch 内置的显存摘要
- `nvidia-smi`: 查看 GPU 显存使用情况
- `torch.profiler`: PyTorch 官方性能分析工具

