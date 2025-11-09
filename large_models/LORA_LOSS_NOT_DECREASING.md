# LoRA 训练 Loss 不下降问题诊断与解决

## 常见原因及解决方案

### 1️⃣ 学习率问题

#### 问题诊断
```bash
# 检查当前学习率
cat large_models/finetune.sh | grep LR
```

#### 常见问题
- ❌ **学习率太小** (< 1e-6)：参数更新太慢，loss 几乎不动
- ❌ **学习率太大** (> 1e-3)：训练不稳定，loss 震荡或发散

#### 解决方案
```bash
# INT8 + LoRA 推荐学习率范围：1e-5 ~ 1e-4

# 测试不同学习率
LR=1e-4 PRECISION=int8 MODE=lora bash finetune.sh  # 推荐
LR=5e-5 PRECISION=int8 MODE=lora bash finetune.sh
LR=1e-5 PRECISION=int8 MODE=lora bash finetune.sh
```

### 2️⃣ LoRA 参数配置问题

#### 问题诊断
```bash
# 检查 LoRA rank 和 alpha
grep -A 5 "lora" large_models/finetune.sh
```

#### 常见问题
- ❌ **Rank 太小** (r < 4)：模型容量不足
- ❌ **Rank 太大** (r > 64)：容易过拟合
- ❌ **Alpha/Rank 比例不当**

#### 解决方案

**修改 `run.py` 的默认值：**
```python
# LoRA
lora: bool = False
lora_alpha: int = 16  # 推荐: 16-32
lora_r: int = 8       # 推荐: 8-16
```

**或通过命令行指定：**
```bash
PRECISION=int8 MODE=lora bash finetune.sh \
    --lora_r 16 \
    --lora_alpha 32
```

### 3️⃣ 梯度问题

#### 问题诊断

运行诊断脚本：
```bash
cd /hpc2hdd/home/tianyilin/MeZO/large_models
python diagnose_lora_training.py
```

#### 常见问题
- ❌ **梯度为 0**：LoRA 参数没有梯度
- ❌ **梯度爆炸/消失**：梯度 norm 太大或太小
- ❌ **梯度不流向 LoRA 参数**

#### 解决方案

**启用梯度裁剪：**
```bash
PRECISION=int8 MODE=lora bash finetune.sh \
    --max_grad_norm 1.0
```

**检查梯度累积：**
```bash
# 如果 batch size 太小，增加梯度累积
PRECISION=int8 MODE=lora bash finetune.sh \
    --gradient_accumulation_steps 4
```

### 4️⃣ 模型状态问题

#### 问题诊断
```python
# 在训练脚本中添加检查
import torch

# 检查模型是否在训练模式
print(f"Model training mode: {model.training}")

# 检查可训练参数
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
total = sum(p.numel() for p in model.parameters())
print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")
```

#### 常见问题
- ❌ **模型在 eval 模式**：Dropout、BatchNorm 等不工作
- ❌ **LoRA 参数被冻结**：requires_grad=False
- ❌ **INT8 层没有正确准备**

#### 解决方案

**确保模型状态正确：**
```python
# 在 run.py 的训练函数中
model.train()  # 确保训练模式

# 检查 LoRA 参数
for name, param in model.named_parameters():
    if 'lora' in name:
        assert param.requires_grad, f"{name} should be trainable!"
```

### 5️⃣ 数据问题

#### 问题诊断
```bash
# 检查数据集大小
echo "Training samples: $TRAIN"
echo "Batch size: $BS"
echo "Total steps: $((TRAIN / BS * EPOCH))"
```

#### 常见问题
- ❌ **数据太少**：< 100 样本
- ❌ **Batch size 太大**：导致泛化能力差
- ❌ **数据重复或质量差**

#### 解决方案

**增加训练数据：**
```bash
TRAIN=1000 DEV=500 PRECISION=int8 MODE=lora bash finetune.sh
```

**调整 batch size：**
```bash
# 较小的 batch size 通常更好
BS=4 PRECISION=int8 MODE=lora bash finetune.sh
BS=8 PRECISION=int8 MODE=lora bash finetune.sh
```

### 6️⃣ INT8 量化特殊问题

#### 问题诊断
```python
# 检查 dtype 兼容性
for name, param in model.named_parameters():
    if 'lora' in name:
        print(f"{name}: dtype={param.dtype}")
```

#### 常见问题
- ❌ **Dtype 不匹配**：已修复（FP32 vs FP16）
- ❌ **INT8 层输出异常**
- ❌ **LoRA 参数设备不一致**

#### 解决方案

**使用我们修复后的代码：**
```python
# lora.py 中已经修复
def forward(self, x):
    # 自动处理 dtype 转换
    x_lora = x.to(self.lora_A.dtype) if x.dtype != self.lora_A.dtype else x
    ...
```

### 7️⃣ 优化器配置问题

#### 问题诊断
```bash
# 检查优化器配置
# TrainingArguments 默认使用 AdamW
```

#### 常见问题
- ❌ **Weight decay 太大**：导致参数更新受限
- ❌ **Warmup steps 不当**
- ❌ **Learning rate scheduler 问题**

#### 解决方案

**调整优化器参数：**
```bash
PRECISION=int8 MODE=lora bash finetune.sh \
    --weight_decay 0.01 \
    --warmup_steps 50 \
    --lr_scheduler_type "linear"
```

## 🔍 完整诊断流程

### Step 1: 运行诊断脚本

```bash
cd /hpc2hdd/home/tianyilin/MeZO/large_models
python diagnose_lora_training.py
```

这个脚本会检查：
- ✅ 模型加载
- ✅ INT8 准备
- ✅ LoRA 应用
- ✅ 可训练参数
- ✅ 前向传播
- ✅ 反向传播
- ✅ 梯度计算
- ✅ 参数更新
- ✅ 多步训练

### Step 2: 检查训练日志

```bash
# 查看最近的训练日志
tail -100 <训练日志文件>

# 关注以下信息：
# - Trainable parameters 数量
# - Loss 值的变化
# - Learning rate
# - 是否有警告或错误
```

### Step 3: 尝试不同配置

```bash
# 配置 1：较大学习率 + 小 batch size
LR=1e-4 BS=4 PRECISION=int8 MODE=lora bash finetune.sh

# 配置 2：较小学习率 + 梯度累积
LR=5e-5 BS=2 PRECISION=int8 MODE=lora bash finetune.sh \
    --gradient_accumulation_steps 4

# 配置 3：增加 LoRA rank
LR=1e-4 PRECISION=int8 MODE=lora bash finetune.sh \
    --lora_r 16 --lora_alpha 32

# 配置 4：使用 FP16 而非 INT8（对比实验）
LR=1e-4 PRECISION=fp16 MODE=lora bash finetune.sh
```

### Step 4: 监控训练

```bash
# 实时查看 wandb
# https://wandb.ai/your_username/mezo

# 或查看本地日志
watch -n 1 'tail -20 <日志文件> | grep loss'
```

## 📊 推荐配置

### 小模型 (< 1B 参数)

```bash
MODEL=facebook/opt-125m
TASK=SST2
EPOCH=5
BS=8
LR=1e-4
PRECISION=int8
MODE=lora

bash finetune.sh --lora_r 8 --lora_alpha 16
```

### 中型模型 (1B-3B 参数)

```bash
MODEL=facebook/opt-1.3b
TASK=SST2
EPOCH=5
BS=4
LR=5e-5
PRECISION=int8
MODE=lora

bash finetune.sh --lora_r 16 --lora_alpha 32
```

### 大模型 (> 3B 参数)

```bash
MODEL=facebook/opt-6.7b
TASK=SST2
EPOCH=3
BS=2
LR=1e-5
PRECISION=int8
MODE=lora

bash finetune.sh \
    --lora_r 16 \
    --lora_alpha 32 \
    --gradient_accumulation_steps 8
```

## 🐛 常见错误及解决

### 错误 1: Loss 一直是 0

**原因：** 没有可训练参数

**解决：**
```bash
# 检查是否正确应用 LoRA
python -c "
from transformers import AutoModelForCausalLM
from lora import LoRA
model = AutoModelForCausalLM.from_pretrained('facebook/opt-125m', load_in_8bit=True, device_map='auto')
LoRA(model, r=8, alpha=16, float16=True)
print(sum(p.numel() for p in model.parameters() if p.requires_grad))
"
```

### 错误 2: Loss 下降很慢

**原因：** 学习率太小

**解决：**
```bash
# 增加学习率
LR=1e-4 PRECISION=int8 MODE=lora bash finetune.sh
```

### 错误 3: Loss 震荡严重

**原因：** 学习率太大或 batch size 太小

**解决：**
```bash
# 降低学习率并增加 batch size
LR=1e-5 BS=8 PRECISION=int8 MODE=lora bash finetune.sh
```

### 错误 4: Loss 先降后升（过拟合）

**原因：** 训练太久或数据太少

**解决：**
```bash
# 减少 epoch 或增加数据
EPOCH=3 TRAIN=2000 PRECISION=int8 MODE=lora bash finetune.sh

# 或增加 weight decay
bash finetune.sh --weight_decay 0.1
```

## 📈 预期 Loss 曲线

### 正常训练

```
Loss
 │
1.0 ┤●
0.9 │ ●
0.8 │  ●
0.7 │   ●
0.6 │    ●
0.5 │     ●●
0.4 │       ●●
0.3 │         ●●●
0.2 │            ●●●
    └───────────────────> Steps
    
✓ Loss 稳定下降
```

### 学习率太小

```
Loss
 │
1.0 ┤●●●●●●
0.9 │      ●●●●
0.8 │          ●●●●
0.7 │              ●●●
    └───────────────────> Steps
    
⚠ Loss 下降很慢
```

### 学习率太大

```
Loss
 │
2.0 ┤  ●   ●
1.5 │ ● ● ● ●
1.0 ┤●   ●   ●
0.5 │     ●
    └───────────────────> Steps
    
✗ Loss 震荡，不稳定
```

### 过拟合

```
Loss
 │
1.0 ┤●
0.8 │ ●●
0.6 │   ●●
0.4 │     ●●
0.6 │       ●●    ← train loss 继续下降
0.8 │         ●●  ← eval loss 上升
    └───────────────────> Steps
    
⚠ 训练集 loss ↓，验证集 loss ↑
```

## 🎯 快速检查清单

在提问前，请检查：

- [ ] 是否从旧 checkpoint 恢复？删除旧 checkpoint
- [ ] 可训练参数数量是否 > 0？应该是总参数的 0.1%~1%
- [ ] 学习率是否合理？推荐 1e-5 ~ 1e-4
- [ ] Batch size 是否合适？推荐 4~8
- [ ] 训练数据是否足够？至少 100 样本
- [ ] Loss 初始值是否正常？应该接近随机猜测的 loss
- [ ] Wandb 是否正确记录？检查 `--report_to wandb`
- [ ] 是否有错误日志？检查 stderr
- [ ] LoRA rank 是否合理？推荐 8~16
- [ ] 是否启用了混合精度？INT8 不需要 --fp16

## 🚀 立即尝试

```bash
# 1. 运行诊断
cd /hpc2hdd/home/tianyilin/MeZO/large_models
python diagnose_lora_training.py

# 2. 如果诊断通过，尝试实际训练
rm -rf result/SST2-opt-1.3b-lora-5-8-1e-4-0
LR=1e-4 PRECISION=int8 MODE=lora bash finetune.sh

# 3. 监控训练
# 打开 wandb 链接或查看日志
tail -f <日志文件>
```

如果问题仍未解决，请提供：
1. 完整的训练日志
2. 诊断脚本的输出
3. Wandb 截图（如果有）
4. 使用的具体命令

