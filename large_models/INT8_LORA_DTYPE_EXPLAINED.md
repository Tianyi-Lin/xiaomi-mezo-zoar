# INT8 + LoRA 数据类型详解

## 一、各部分的数据类型

### 1. 模型权重（INT8 量化）

```python
# 加载 INT8 模型
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    load_in_8bit=True,           # ← 使用 INT8 量化
    torch_dtype=torch.float16,   # ← 基础 dtype 为 FP16
)
```

**实际存储：**
- **量化后的权重**：INT8 (8-bit 整数, 1 字节/参数)
- **量化参数**：FP16 (scale, zero_point 等)

**运算时的行为：**
```python
# bitsandbytes 的 Linear8bitLt 层内部工作流程
def Linear8bitLt.forward(x):
    # 1. 输入：x (可能是 FP32 或 FP16)
    # 2. 权重反量化：INT8 → FP16
    weight_fp16 = dequantize(weight_int8, scale, zero_point)
    # 3. 矩阵乘法：x @ weight_fp16 (都转为 FP16)
    # 4. 输出：FP16
    return output_fp16
```

### 2. 输入数据类型

输入数据的 dtype 取决于场景：

**训练阶段（有 --fp16 标志）：**
```python
# Trainer 自动将输入转换为 FP16
input_ids = input_ids.half()  # → torch.float16
```

**推理/评估阶段（无混合精度）：**
```python
# 默认使用模型的原始 dtype
input_ids = input_ids  # → torch.float32 (默认)
```

### 3. LoRA A/B 矩阵

```python
class LoRALinear8bit:
    def __init__(self, base_layer, r=8, lora_alpha=16):
        # 获取 INT8 层所在的设备
        device = next(base_layer.parameters()).device
        
        # LoRA 参数：显式创建为 FP16
        self.lora_A = nn.Parameter(
            torch.zeros((r, in_features), 
                       dtype=torch.float16,  # ← 固定为 FP16
                       device=device)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((out_features, r), 
                       dtype=torch.float16,  # ← 固定为 FP16
                       device=device)
        )
```

**为什么选择 FP16？**
1. ✅ 与 INT8 基础层的输出类型匹配
2. ✅ 节省内存（相比 FP32）
3. ✅ 训练速度快
4. ✅ 精度足够（LoRA 参数量很小）

---

## 二、数据流转和类型转换

### 完整的前向传播流程

```
输入 x (FP32 或 FP16)
    ↓
┌─────────────────────────────────────────┐
│ LoRALinear8bit.forward(x)               │
│                                         │
│  1. INT8 基础层                         │
│     ┌─────────────────────────────┐    │
│     │ base_layer(x)               │    │
│     │   - 输入 x: FP32 或 FP16     │    │
│     │   - 内部转换为 FP16          │    │
│     │   - INT8 权重反量化为 FP16    │    │
│     │   - 矩阵乘法 (FP16 × FP16)   │    │
│     │   - 输出: FP16               │    │
│     └─────────────────────────────┘    │
│            ↓                            │
│     result (FP16)                       │
│                                         │
│  2. LoRA 适配器                         │
│     ┌─────────────────────────────┐    │
│     │ if x.dtype != FP16:         │    │
│     │     x_lora = x.to(FP16)  ←──┼────┼── dtype 兼容性检查
│     │ else:                       │    │
│     │     x_lora = x              │    │
│     │                             │    │
│     │ lora_out = x_lora @         │    │
│     │            lora_A.T @       │    │  全部 FP16 运算
│     │            lora_B.T         │    │
│     │                             │    │
│     │ # FP16 × FP16 × FP16        │    │
│     └─────────────────────────────┘    │
│            ↓                            │
│     lora_out (FP16)                     │
│                                         │
│  3. 结果相加                            │
│     result = result + lora_out          │
│     # FP16 + FP16 = FP16                │
└─────────────────────────────────────────┘
    ↓
输出 (FP16)
```

---

## 三、关键兼容性机制

### 1. INT8 基础层的自动类型转换

`bitsandbytes` 的 `Linear8bitLt` 层内部会自动处理输入类型：

```python
# bitsandbytes/autograd/_functions.py
def matmul_8bit(A, B, ...):
    # 如果输入不是 FP16，自动转换
    if A.dtype != torch.float16:
        A = A.to(torch.float16)
    
    # INT8 权重反量化为 FP16
    B_fp16 = dequantize_int8(B)
    
    # FP16 矩阵乘法
    return torch.matmul(A, B_fp16)
```

**日志提示：**
```
MatMul8bitLt: inputs will be cast from torch.float32 to float16 during quantization
```

### 2. LoRA 层的显式类型检查

```python
def forward(self, x: torch.Tensor):
    result = self.base_layer(x)  # 输出 FP16
    
    if self.r > 0:
        # 关键：确保输入与 LoRA 参数类型一致
        x_lora = x
        if x.dtype != self.lora_A.dtype:  # lora_A.dtype = FP16
            x_lora = x.to(self.lora_A.dtype)  # FP32 → FP16
        
        # 现在所有运算都是 FP16
        lora_out = (self.lora_dropout(x_lora) @ 
                   self.lora_A.transpose(0, 1) @ 
                   self.lora_B.transpose(0, 1)) * self.scaling
        
        result = result + lora_out
    
    return result
```

---

## 四、不同场景下的类型流转

### 场景 1：训练阶段（--fp16）

```python
# Trainer 使用混合精度训练
with autocast():  # 自动混合精度
    inputs = {
        'input_ids': input_ids.half(),      # FP32 → FP16
        'attention_mask': attention_mask,
        'labels': labels.half()             # FP32 → FP16
    }
    
    outputs = model(**inputs)
    # ↓
    # 输入: FP16
    # INT8 层: FP16 (内部已是 FP16)
    # LoRA: FP16 (x.dtype == lora_A.dtype, 无需转换)
    # 输出: FP16
    
    loss = outputs.loss  # FP16
```

**类型流转：**
```
输入 FP16 → INT8 层 (FP16 运算) → 输出 FP16
              ↓
         LoRA (FP16 运算) → 输出 FP16
              ↓
         相加 (FP16 + FP16) → FP16
```

### 场景 2：评估/推理阶段（无 --fp16）

```python
# 默认使用 FP32
model.eval()
with torch.inference_mode():
    outputs = model(input_ids=input_ids)  # input_ids 默认 FP32
    # ↓
    # 输入: FP32
    # INT8 层: FP32 → FP16 (bitsandbytes 自动转换) → FP16
    # LoRA: FP32 → FP16 (我们的代码转换) → FP16 运算 → FP16
    # 输出: FP16
```

**类型流转：**
```
输入 FP32 → INT8 层 (自动转换为 FP16) → 输出 FP16
              ↓
         LoRA (检测到 FP32，转换为 FP16) → FP16
              ↓
         相加 (FP16 + FP16) → FP16
```

---

## 五、内存占用对比

以 OPT-1.3B 为例（1.3B 参数，LoRA rank=8, alpha=16）：

| 组件 | 数量 | 数据类型 | 内存占用 |
|------|------|---------|---------|
| **原始模型权重** | 1.3B | INT8 (1 byte) | ~1.3 GB |
| **量化参数** | ~1.3B | FP16 (0.1 byte)* | ~130 MB |
| **LoRA A 矩阵** | 24层 × (2048×8) × 2个 | FP16 (2 bytes) | ~1.6 MB |
| **LoRA B 矩阵** | 24层 × (8×2048) × 2个 | FP16 (2 bytes) | ~1.6 MB |
| **激活值** | batch×seq×hidden | FP16 (2 bytes) | ~200 MB** |
| **梯度（LoRA）** | ~800K | FP16 (2 bytes) | ~1.6 MB |
| **优化器状态** | ~800K × 2 | FP32 (4 bytes) | ~6.4 MB |
| **总计** | | | **~1.64 GB** |

*量化参数包括 scale、zero_point 等
**取决于 batch size 和 sequence length

---

## 六、为什么这样设计？

### 1. INT8 权重 + FP16 运算

**优势：**
- ✅ **内存节省 75%**：INT8 存储（1 byte）vs FP32（4 bytes）
- ✅ **运算精度保持**：反量化为 FP16 进行运算
- ✅ **兼容性好**：FP16 是 GPU 原生支持的

**权衡：**
- ⚠ **轻微精度损失**：量化引入的误差（通常 < 1%）
- ⚠ **反量化开销**：每次前向传播都需要反量化

### 2. LoRA 参数使用 FP16

**优势：**
- ✅ **与 INT8 层输出匹配**：避免类型转换
- ✅ **内存高效**：相比 FP32 节省 50%
- ✅ **训练速度快**：FP16 矩阵乘法更快
- ✅ **精度足够**：LoRA 参数量小（<1% 总参数）

**为什么不用 INT8？**
- ❌ LoRA 参数需要训练，INT8 不适合梯度更新
- ❌ LoRA 参数量很小，量化收益不大
- ❌ 增加实现复杂度

### 3. 输入自动类型转换

**为什么需要？**
```python
# 训练时：Trainer 使用混合精度，输入是 FP16
# 推理时：默认 FP32，需要转换
```

**我们的解决方案：**
```python
# 在 LoRA 层检查并转换
if x.dtype != self.lora_A.dtype:
    x_lora = x.to(self.lora_A.dtype)
```

**替代方案（更复杂）：**
```python
# 在模型入口处统一转换所有输入
# 但这需要修改更多代码
```

---

## 七、常见问题

### Q1: 为什么不直接让 LoRA 支持多种输入类型？

**原因：**
```python
# 如果允许 FP32 @ FP16，PyTorch 会报错
x_fp32 @ lora_A_fp16  # RuntimeError: dtype mismatch
```

**解决方案：**
- 统一转换为 FP16（我们的方案）
- 或者让 LoRA 参数也支持 FP32（浪费内存）

### Q2: 类型转换会影响性能吗？

**影响很小：**
```python
# 类型转换是 O(n) 操作，n 是元素数量
x_fp16 = x_fp32.to(torch.float16)  # ~1ms for 1M elements

# 矩阵乘法是 O(n³) 操作，主导计算时间
y = x @ W  # ~100ms for large matrices
```

**优化：**
- 训练时使用 `--fp16`，避免转换
- 推理时接受少量转换开销

### Q3: 为什么 INT8 层输出是 FP16 而不是 INT8？

**原因：**
1. **累加精度**：矩阵乘法涉及大量累加，INT8 会溢出
2. **后续操作**：LayerNorm、激活函数需要高精度
3. **梯度计算**：反向传播需要 FP16/FP32

**流程：**
```
INT8 权重 → 反量化为 FP16 → FP16 矩阵乘法 → FP16 输出
```

---

## 八、调试技巧

### 检查数据类型

```python
# 在训练/推理时打印数据类型
def check_dtypes(model, input_ids):
    print(f"Input dtype: {input_ids.dtype}")
    
    # Hook 检查中间层的 dtype
    def forward_hook(module, input, output):
        print(f"{module.__class__.__name__}:")
        print(f"  Input dtype: {input[0].dtype}")
        print(f"  Output dtype: {output.dtype}")
    
    # 注册 hook
    for name, module in model.named_modules():
        if 'lora' in name.lower():
            module.register_forward_hook(forward_hook)
    
    # 前向传播
    model(input_ids)
```

### 检查 LoRA 参数

```python
# 检查 LoRA 参数的 dtype 和值
for name, param in model.named_parameters():
    if 'lora' in name:
        print(f"{name}:")
        print(f"  dtype: {param.dtype}")
        print(f"  device: {param.device}")
        print(f"  requires_grad: {param.requires_grad}")
        print(f"  shape: {param.shape}")
        print(f"  mean: {param.mean().item():.6f}")
        print(f"  std: {param.std().item():.6f}")
```

---

## 总结

**数据类型设计哲学：**
1. **存储用 INT8**：节省内存（1 byte/param）
2. **运算用 FP16**：平衡速度和精度
3. **自动类型转换**：保证兼容性
4. **统一输出类型**：简化下游处理

**关键优势：**
- 💾 内存占用：~1.6 GB（相比 FP32 的 ~11 GB）
- ⚡ 训练速度：与 FP16 相当
- 🎯 精度保持：< 1% 性能下降

**实现要点：**
```python
# 1. INT8 基础层 (bitsandbytes 自动处理)
base_layer(x)  # x (任意) → FP16 输出

# 2. LoRA 层 (我们的代码处理)
x_lora = x.to(torch.float16) if x.dtype != torch.float16 else x
lora_out = x_lora @ lora_A @ lora_B  # 全部 FP16

# 3. 结果相加
result = base_output + lora_out  # FP16 + FP16 = FP16
```

