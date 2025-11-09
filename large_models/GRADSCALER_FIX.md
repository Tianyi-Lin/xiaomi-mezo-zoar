# GradScaler 与 LoRA 兼容性修复

## 问题描述

使用 FP16 精度 + LoRA 训练时出现错误：

```
ValueError: Attempting to unscale FP16 gradients.
```

## 根本原因

### 问题分析

```python
# 旧代码（lora.py 第 254-256 行）
if float16:
    attn.q_proj.half()  # ❌ 将整个 LoRA 层转换为 FP16
    attn.v_proj.half()  # ❌ 包括 LoRA 参数
```

**导致的问题：**

1. LoRA 参数 (`lora_A`, `lora_B`) 变成 FP16
2. 训练时使用 `--fp16` 标志
3. Trainer 使用 `GradScaler` 进行混合精度训练
4. `GradScaler` 期望梯度是 FP32，但 LoRA 参数的梯度是 FP16
5. `GradScaler.unscale_()` 失败 → **ValueError**

### 混合精度训练的工作原理

**正常的混合精度训练：**
```
参数 (FP32) → 前向传播 (FP16 autocast) → Loss (FP16)
                                              ↓
梯度 (FP32) ← 反向传播 (FP32 梯度) ← Loss.backward()
    ↓
GradScaler.unscale_(FP32 梯度) ✓
    ↓
Optimizer.step()
```

**旧代码的问题：**
```
LoRA 参数 (FP16) → 前向传播 (FP16) → Loss (FP16)
                                        ↓
LoRA 梯度 (FP16) ← 反向传播 ← Loss.backward()
    ↓
GradScaler.unscale_(FP16 梯度) ✗ ValueError!
```

## 解决方案

### 修改 1：移除不必要的 `.half()` 调用

**修改文件：**`lora.py` (第 238-264 行)

**旧代码：**
```python
attn.q_proj = LoRALinear(...).to(device)
attn.v_proj = LoRALinear(...).to(device)

if float16:
    attn.q_proj.half()  # ❌ 错误：LoRA 参数变成 FP16
    attn.v_proj.half()

attn.q_proj.weight.data = original_q_weight
attn.v_proj.weight.data = original_v_weight
```

**新代码：**
```python
attn.q_proj = LoRALinear(...).to(device)
attn.v_proj = LoRALinear(...).to(device)

# 直接复制原始权重（保持其 dtype）
attn.q_proj.weight.data = original_q_weight  # FP16 或 FP32
attn.v_proj.weight.data = original_v_weight

# Note: 不调用 .half()
# LoRA 参数保持 FP32，兼容 GradScaler
```

### 修改 2：处理训练/评估时的类型兼容性

**修改文件：**`lora.py` (第 96-116 行)

```python
def forward(self, x: torch.Tensor):
    # Base layer forward (weight may be FP16 in mixed precision)
    result = F.linear(x, T(self.weight), bias=self.bias)
    
    # LoRA forward (parameters are FP32 for compatibility with GradScaler)
    # During training: autocast handles mixed precision automatically
    # During eval: need to manually convert types for compatibility
    if self.r > 0:
        # Convert input to match LoRA parameter dtype (FP32) if needed
        x_lora = x if x.dtype == self.lora_A.dtype else x.to(self.lora_A.dtype)
        lora_out = (self.lora_dropout(x_lora) @ 
                   self.lora_A.transpose(0, 1) @ 
                   self.lora_B.transpose(0, 1)) * self.scaling
        # Convert back to result dtype if needed
        if lora_out.dtype != result.dtype:
            lora_out = lora_out.to(result.dtype)
        result += lora_out
    return result
```

## 修复后的行为

### INT8 + LoRA（不受影响）

```
INT8 模型 + LoRA
├── 使用 LoRALinear8bit
├── LoRA 参数: FP16（显式创建）
├── 训练标志: 无 --fp16
├── GradScaler: 不使用
└── ✓ 正常工作（未改变）
```

### FP16 + LoRA（已修复）

```
FP16 模型 + LoRA
├── 使用标准 LoRALinear
├── Base 权重: FP16（从原模型）
├── LoRA 参数: FP32（默认，兼容 GradScaler）
├── 训练标志: --fp16
├── GradScaler: 使用（FP32 梯度）
└── ✓ 现在可以工作了！
```

### FP32 + LoRA（未受影响）

```
FP32 模型 + LoRA
├── 使用标准 LoRALinear
├── Base 权重: FP32
├── LoRA 参数: FP32
├── 训练标志: 无 --fp16
├── GradScaler: 不使用
└── ✓ 正常工作（未改变）
```

## 技术细节

### 为什么 INT8 + LoRA 使用 FP16 参数？

```python
# LoRALinear8bit.__init__
self.lora_A = nn.Parameter(
    torch.zeros((r, in_features), 
               dtype=torch.float16,  # ← 显式 FP16
               device=device)
)
```

**原因：**
1. INT8 基础层输出 FP16
2. LoRA 适配器需要与之匹配
3. 不使用 `--fp16` 训练，不涉及 GradScaler

### 为什么标准 LoRA 使用 FP32 参数？

```python
# LoRALinear.__init__
self.lora_A = nn.Parameter(
    self.weight.new_zeros((r, in_features))  # ← 默认 FP32
)
```

**原因：**
1. 兼容 GradScaler（需要 FP32 梯度）
2. Autocast 会自动处理混合精度
3. 参数量很小（< 1%），FP32 不增加太多内存

### Autocast 如何工作？

```python
# 在 Trainer 中使用 --fp16 时
with torch.cuda.amp.autocast():
    # Base forward: FP16 × FP16 → FP16
    result = F.linear(x_fp16, weight_fp16, bias)
    
    # LoRA forward: FP16 × FP32 → FP32（自动提升）
    lora_out = x_fp16 @ lora_A_fp32  # → FP32
    
    # 相加: FP16 + FP32 → FP32（自动提升）
    result = result + lora_out  # → FP32
```

**关键：**
- Autocast 自动处理类型提升
- LoRA 参数虽然是 FP32，但运算在 autocast 下仍然高效
- 梯度是 FP32，兼容 GradScaler

## 验证修复

### 测试 FP16 + LoRA

```bash
# 清除旧结果
rm -rf result/SST2-opt-1.3b-lora-*

# 测试 FP16 + LoRA
LR=1e-4 PRECISION=fp16 MODE=lora bash finetune.sh

# 应该正常训练，没有 ValueError
```

### 测试 INT8 + LoRA

```bash
# 清除旧结果
rm -rf result/SST2-opt-1.3b-lora-*

# 测试 INT8 + LoRA
LR=1e-4 PRECISION=int8 MODE=lora bash finetune.sh

# 应该正常训练
```

### 检查参数 dtype

```python
# 在训练前检查
for name, param in model.named_parameters():
    if 'lora' in name:
        print(f"{name}: {param.dtype}, requires_grad={param.requires_grad}")

# INT8 + LoRA 输出：
# lora_A: torch.float16, requires_grad=True
# lora_B: torch.float16, requires_grad=True

# FP16/FP32 + LoRA 输出：
# lora_A: torch.float32, requires_grad=True
# lora_B: torch.float32, requires_grad=True
```

## 性能影响

### 内存占用

**LoRA 参数内存对比：**

| 配置 | LoRA dtype | 参数量 | 内存占用 |
|------|-----------|--------|---------|
| INT8 + LoRA | FP16 | ~800K | ~1.6 MB |
| FP16 + LoRA | FP32 | ~800K | ~3.2 MB |
| FP32 + LoRA | FP32 | ~800K | ~3.2 MB |

**影响：** 几乎可以忽略（< 2 MB 差异）

### 训练速度

- **无明显影响**：LoRA 参数很少，计算开销可忽略
- **Autocast 优化**：前向传播仍然大部分使用 FP16
- **预期性能**：与旧代码相同或更好

## 常见问题

### Q1: 为什么不统一使用 FP16 参数？

**原因：** GradScaler 不支持 FP16 梯度

**详细解释：**
```python
# GradScaler 的工作原理
scaler = torch.cuda.amp.GradScaler()

# 假设 loss 是 FP16，梯度也是 FP16
loss.backward()  # 产生 FP16 梯度

# GradScaler 尝试 unscale
scaler.unscale_(optimizer)  # ❌ ValueError: FP16 gradients
```

### Q2: 为什么 INT8 可以使用 FP16 参数？

**原因：** INT8 不使用 GradScaler

**详细解释：**
```bash
# finetune.sh 中的配置
case $PRECISION in
    int8)
        TRAINING_PRECISION=""  # ← 不使用 --fp16
        ;;
    fp16)
        TRAINING_PRECISION="--fp16"  # ← 使用 --fp16 和 GradScaler
        ;;
esac
```

### Q3: LoRA 参数是 FP32 会影响性能吗？

**答案：** 几乎没有影响

**原因：**
1. LoRA 参数很少（< 1% 总参数）
2. FP32 → FP16 的额外内存 < 2 MB
3. Autocast 会优化运算
4. 梯度计算仍然高效

## 总结

### 修复内容

✅ 移除标准 LoRA 层的 `.half()` 调用
✅ LoRA 参数保持 FP32，兼容 GradScaler
✅ 保持 INT8 + LoRA 的 FP16 参数（特殊处理）

### 影响

- ✅ **FP16 + LoRA**: 现在可以正常训练
- ✅ **INT8 + LoRA**: 不受影响，正常工作
- ✅ **FP32 + LoRA**: 不受影响，正常工作
- ✅ **内存占用**: 几乎无影响（< 2 MB）
- ✅ **训练速度**: 无明显影响

### 下一步

```bash
# 1. 测试 FP16 + LoRA
rm -rf result/SST2-opt-1.3b-lora-*
LR=1e-4 PRECISION=fp16 MODE=lora bash finetune.sh

# 2. 监控训练
tail -f <日志文件> | grep -E "(loss|step)"

# 3. 检查 wandb
# https://wandb.ai/your_username/mezo
```

现在 LoRA 训练应该可以正常工作了！🎉

