# Wandb Loss 曲线问题修复

## 问题描述

训练完成后，wandb 上没有显示 loss 曲线。

## 根本原因

有两个问题导致 loss 曲线缺失：

### 1. 训练从已完成的 checkpoint 恢复

从您的训练日志：
```
2025-11-06 23:21:19,048 - INFO - Continuing training from checkpoint, will skip to saved global_step
2025-11-06 23:21:19,048 - INFO - Continuing training from epoch 5
2025-11-06 23:21:19,049 - INFO - Continuing training from global step 625
...
Training completed. Do not forget to share your model on huggingface.co/models =)
{'train_loss': 0.0, 'epoch': 5.0}
```

**问题**：
- 训练从 `checkpoint-625` 恢复（已完成 5 个 epoch）
- 立即跳过所有训练步骤
- 没有新的 loss 产生
- `train_loss = 0.0`

### 2. 缺少 `--report_to wandb` 参数

Hugging Face Trainer 需要 `--report_to wandb` 参数来自动将训练指标（包括 loss）发送到 wandb。

**之前的配置：**
```bash
--use_wandb True \          # 自定义参数
# 缺少 --report_to wandb    # ← Trainer 内置参数
```

## 解决方案

### 修复 1：添加 `--report_to wandb` 参数

**已修改的文件：**
- ✅ `large_models/finetune.sh` (第119行)
- ✅ `large_models/mezo.sh` (第114行)

**修改内容：**
```bash
python run.py \
    ...
    --use_wandb True \
    --report_to wandb \     # ← 新增
    ...
```

### 修复 2：重新训练（清除旧 checkpoint）

由于训练已经完成，需要重新训练才能看到 loss 曲线。

**方法 A：删除旧 checkpoint**
```bash
rm -rf result/SST2-opt-1.3b-lora-5-8-1e-5-0
PRECISION=int8 MODE=lora bash large_models/finetune.sh
```

**方法 B：使用 `--overwrite_output_dir`**
```bash
# 已经在 finetune.sh 中添加了这个参数（第120行）
PRECISION=int8 MODE=lora bash large_models/finetune.sh
```

**方法 C：更改输出目录或参数**
```bash
# 修改 SEED 或其他参数，生成新的输出目录
SEED=1 PRECISION=int8 MODE=lora bash large_models/finetune.sh
```

## Wandb 日志机制说明

### Trainer 自动记录的指标

当设置 `--report_to wandb` 时，Trainer 会在每个 `logging_steps` 自动记录：

```python
# 训练过程中自动记录
{
    "train/loss": loss.item(),
    "train/learning_rate": lr,
    "train/epoch": epoch,
    "train/global_step": step,
    ...
}

# 评估时自动记录
{
    "eval/loss": eval_loss,
    "eval/accuracy": eval_acc,
    ...
}
```

### 手动记录的指标

代码中的 `wandb.log()` 调用（在 `run.py` 中）：

```python
# 在评估完成后记录
if args.use_wandb and WANDB_AVAILABLE:
    wandb.log(metrics)  # {"accuracy": 0.xx, ...}
```

### 两种机制的关系

```
┌─────────────────────────────────────────────┐
│ Trainer 内置日志 (--report_to wandb)        │
│ ↓                                           │
│ • 每个 logging_steps 记录 train/loss        │
│ • 每次评估记录 eval/loss, eval/accuracy    │
│ • 自动记录 learning_rate, epoch 等         │
└─────────────────────────────────────────────┘
              ↓
         wandb.log()
              ↓
┌─────────────────────────────────────────────┐
│ 手动日志 (wandb.log in run.py)             │
│ ↓                                           │
│ • 最终评估指标                              │
│ • 自定义指标                                │
└─────────────────────────────────────────────┘
```

## 验证修复

### 1. 检查训练日志

训练时应该看到：

```bash
2025-11-06 23:xx:xx - INFO - ***** Running training *****
2025-11-06 23:xx:xx - INFO -   Num examples = 1000
2025-11-06 23:xx:xx - INFO -   Num Epochs = 5
2025-11-06 23:xx:xx - INFO -   Total optimization steps = 625

# 训练过程中每个 logging_steps 输出
{'loss': 0.693, 'learning_rate': 1e-05, 'epoch': 0.16}
{'loss': 0.654, 'learning_rate': 1e-05, 'epoch': 0.32}
...
```

### 2. 检查 wandb 界面

在 wandb 界面应该能看到：

**Charts 标签：**
- ✅ `train/loss` - 训练 loss 曲线
- ✅ `train/learning_rate` - 学习率曲线
- ✅ `eval/loss` - 验证 loss
- ✅ `eval/accuracy` - 验证准确率

**Table 标签：**
- 每个 epoch/step 的详细指标

### 3. 检查日志文件

```bash
# 查看 wandb 本地日志
cat wandb/latest-run/logs/debug.log | grep "loss"
```

## 常见问题

### Q1: 为什么需要两个参数 (`--use_wandb` 和 `--report_to`)?

**原因：**
- `--use_wandb`：自定义参数，用于 `run.py` 中的手动 `wandb.log()` 调用
- `--report_to`：Trainer 内置参数，用于 Trainer 自动记录训练指标

**最佳实践：**
两个都设置，确保完整的日志记录。

### Q2: `train_loss = 0.0` 是怎么回事？

**原因：**
```python
# trainer.py
train_loss = self._total_loss_scalar / self.state.global_step

# 如果没有新的训练步骤
train_loss = 0 / 625 = 0.0
```

**解决方案：**
确保实际进行训练（不是从已完成的 checkpoint 恢复）。

### Q3: 如何避免从 checkpoint 恢复？

**方法 1：** 删除旧目录
```bash
rm -rf result/SST2-opt-1.3b-lora-5-8-1e-5-0
```

**方法 2：** 使用 `--overwrite_output_dir` (已添加)
```bash
# finetune.sh 已经包含这个参数
```

**方法 3：** 使用 `--ignore_data_skip`
```bash
bash finetune.sh --ignore_data_skip
```

### Q4: 如何查看 wandb 配置是否生效？

**检查训练开始时的日志：**
```bash
wandb: Currently logged in as: your_username
wandb: Tracking run with wandb version x.x.x
wandb: Run data is saved locally in wandb/run-xxxxxxxx
wandb: Run `wandb offline` to turn off syncing
wandb: Syncing run SST2-opt-1.3b-lora-int8-ep5-bs8-lr1e-5-seed0
wandb: ⭐️ View project at https://wandb.ai/your_username/mezo
wandb: 🚀 View run at https://wandb.ai/your_username/mezo/runs/xxxxxxxx
```

如果看到这些日志，说明 wandb 配置正确。

## 完整的训练命令示例

```bash
# 删除旧的训练结果
rm -rf result/SST2-opt-1.3b-lora-5-8-1e-5-0

# 重新训练（现在会正确记录 loss）
export MODEL=facebook/opt-1.3b
export TASK=SST2
export EPOCH=5
export BS=8
export LR=1e-5
export SEED=0
export PRECISION=int8
export MODE=lora

bash large_models/finetune.sh
```

## 总结

**修复内容：**
1. ✅ 添加 `--report_to wandb` 到 `finetune.sh` 和 `mezo.sh`
2. ✅ 添加 `--overwrite_output_dir` 到 `finetune.sh`
3. ✅ 修复 INT8 + LoRA 的 dtype 兼容性问题

**下次训练时：**
- ✅ 会自动记录训练 loss 到 wandb
- ✅ 每个 logging_steps 更新一次
- ✅ 可以实时查看训练曲线
- ✅ 支持 INT8 + LoRA 训练和推理

**现在可以重新训练了！** 🚀

