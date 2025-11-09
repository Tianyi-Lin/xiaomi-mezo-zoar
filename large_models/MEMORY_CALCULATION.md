# 深度学习训练显存占用计算方法

## 1. 基本公式

### 数据类型占用
- **FP32 (float32)**: 4 字节/参数
- **FP16 (float16)**: 2 字节/参数
- **BF16 (bfloat16)**: 2 字节/参数
- **INT8**: 1 字节/参数

## 2. 显存占用组成

### 2.1 模型参数（Model Parameters）

```
模型参数显存 = 参数量 × 数据类型字节数
```

**示例：**
- OPT-1.3B 模型，FP32: 1.3B × 4 = 5.2 GB
- OPT-1.3B 模型，FP16: 1.3B × 2 = 2.6 GB

### 2.2 梯度（Gradients）

反向传播时需要存储每个参数的梯度。

```
梯度显存 = 可训练参数量 × 数据类型字节数
```

**注意：**
- 只有 `requires_grad=True` 的参数才需要存储梯度
- 通常梯度使用与参数相同的精度

**示例：**
- 全量微调，FP32: 1.3B × 4 = 5.2 GB
- LoRA微调（仅训练0.1%参数）: 1.3M × 4 = 5.2 MB

### 2.3 优化器状态（Optimizer States）

#### Adam/AdamW 优化器
每个参数需要存储：
- 参数本身（通常复用模型参数，不额外占用）
- 一阶动量（momentum/exp_avg）: 4 字节
- 二阶动量（variance/exp_avg_sq）: 4 字节

```
Adam优化器显存 = 可训练参数量 × 8 字节
```

**示例：**
- 全量微调，FP32: 1.3B × 8 = 10.4 GB
- 如果使用FP16优化器状态: 1.3B × 4 = 5.2 GB

#### SGD 优化器（更节省）
```
SGD优化器显存 = 可训练参数量 × 4 字节（只有momentum）
```

#### 其他优化器
- **AdaFactor**: 约 2-4 字节/参数（更节省）
- **8-bit Adam**: 约 1-2 字节/参数

### 2.4 激活值（Activations）

激活值是前向传播中每一层的输出，这是最复杂的部分。

#### 基础计算
```
激活值显存 = batch_size × sequence_length × hidden_size × 层数 × 数据类型字节数 × 2
```

**为什么乘以2？**
- 前向传播需要存储激活值
- 反向传播需要访问这些激活值（某些情况下需要额外存储）

#### 更精确的计算（Transformer模型）

对于每层Transformer：
```
单层激活值 = batch_size × seq_len × hidden_size × 4 字节（FP32）
```

**因素：**
1. **Attention激活值**: 
   - Query, Key, Value: 3 × batch × seq × hidden
   - Attention scores: batch × num_heads × seq × seq
   - Attention output: batch × seq × hidden

2. **FFN激活值**:
   - 中间层: batch × seq × ffn_dim (通常是 4×hidden_size)
   - 输出: batch × seq × hidden

3. **LayerNorm激活值**:
   - 输入和输出各一份

#### 简化估算公式

对于Transformer模型（如OPT）：
```
激活值显存 ≈ batch_size × seq_len × hidden_size × num_layers × 8 字节（FP32）
```

**示例：**
- Batch=8, Seq=2048, Hidden=2048, Layers=24
- 激活值 ≈ 8 × 2048 × 2048 × 24 × 8 / 10^9 ≈ 6.4 GB

**但实际可能更大**，因为：
- Attention矩阵：batch × heads × seq × seq
- 中间FFN维度通常是hidden的4倍

### 2.5 临时缓冲区（Temporary Buffers）

包括：
- CUDA上下文：0.5-1 GB
- 中间计算缓冲区：1-2 GB
- 其他系统开销：0.5-1 GB

总计：约 2-4 GB

## 3. 完整显存计算公式

### 全量微调（Full Fine-tuning）

```
总显存 = 模型参数 + 梯度 + 优化器状态 + 激活值 + 临时缓冲区
```

#### FP32训练：
```
总显存 = (4 + 4 + 8) × 参数量 + 激活值 + 2GB
      = 16 × 参数量 + 激活值 + 2GB
```

#### FP16训练：
```
总显存 = (2 + 2 + 4) × 参数量 + 激活值 + 2GB
      = 8 × 参数量 + 激活值 + 2GB
```

**注意：** 激活值通常仍用FP32计算（forward时），但存储可能用FP16

### 参数高效微调（PEFT）

#### LoRA
```
总显存 = 模型参数(FP16) + LoRA参数(FP32) + LoRA梯度(FP32) + LoRA优化器状态 + 激活值 + 2GB
```

LoRA参数量通常只有原模型的0.1-1%

#### Prefix Tuning
类似，只训练prefix参数

## 4. 实际计算示例

### 示例1: OPT-1.3B 全量微调（FP32）

**参数：**
- 模型：OPT-1.3B (1.3 × 10^9 参数)
- Batch Size: 8
- Sequence Length: 2048
- Hidden Size: 2048
- Num Layers: 24

**计算：**
1. 模型参数: 1.3B × 4 = 5.2 GB
2. 梯度: 1.3B × 4 = 5.2 GB
3. 优化器状态(Adam): 1.3B × 8 = 10.4 GB
4. 激活值: 约 8-15 GB（取决于具体实现）
5. 临时缓冲区: 2 GB

**总计: 30-35 GB**

### 示例2: OPT-1.3B 全量微调（FP16）

**计算：**
1. 模型参数: 1.3B × 2 = 2.6 GB
2. 梯度: 1.3B × 2 = 2.6 GB
3. 优化器状态(FP16): 1.3B × 4 = 5.2 GB
4. 激活值: 约 8-15 GB（激活值可能仍用FP32）
5. 临时缓冲区: 2 GB

**总计: 20-27 GB**

### 示例3: OPT-1.3B + LoRA（FP16）

**参数：**
- LoRA rank = 8, alpha = 16
- 假设LoRA参数占0.1% = 1.3M

**计算：**
1. 模型参数(FP16): 1.3B × 2 = 2.6 GB（冻结）
2. LoRA参数(FP32): 1.3M × 4 = 5.2 MB
3. LoRA梯度: 1.3M × 4 = 5.2 MB
4. LoRA优化器状态: 1.3M × 8 = 10.4 MB
5. 激活值: 约 8-15 GB（整个模型的前向传播）
6. 临时缓冲区: 2 GB

**总计: 12-19 GB**

## 5. 显存优化技巧

### 5.1 Gradient Checkpointing（激活值检查点）

**原理：** 不保存所有激活值，只保存关键检查点，反向传播时重新计算

**节省：** 激活值显存减少 60-70%

**代价：** 训练时间增加 20-30%

```
优化后激活值显存 ≈ 原始激活值 × 0.3
```

### 5.2 混合精度训练（FP16/BF16）

**节省：** 模型参数、梯度、优化器状态显存减半

### 5.3 8-bit优化器

**节省：** 优化器状态显存减少 75%

**示例：**
- Adam FP32: 8 字节/参数
- Adam 8-bit: 2 字节/参数

### 5.4 减小Batch Size

**节省：** 激活值显存线性减少

```
新激活值 = 原激活值 × (新batch_size / 原batch_size)
```

### 5.5 梯度累积（Gradient Accumulation）

**原理：** 使用小batch size，累积多个batch的梯度后再更新

**效果：** 保持有效batch size不变，但激活值显存减少

```
有效batch_size = per_device_batch_size × gradient_accumulation_steps × num_gpus
```

## 6. 快速估算工具

### Python脚本示例

```python
def calculate_training_memory(
    num_params,           # 参数量（单位：B）
    batch_size,          # Batch size
    seq_len,             # 序列长度
    hidden_size,         # 隐藏层维度
    num_layers,          # Transformer层数
    precision="fp32",    # fp32, fp16, bf16
    optimizer="adam",    # adam, sgd, 8bit
    use_checkpointing=False,
    use_peft=False,
    peft_ratio=0.001     # PEFT参数比例
):
    # 1. 模型参数
    if precision == "fp32":
        param_bytes = 4
    else:  # fp16/bf16
        param_bytes = 2
    
    model_memory = num_params * param_bytes
    
    # 2. 梯度（如果使用PEFT，只计算PEFT参数）
    if use_peft:
        trainable_params = num_params * peft_ratio
    else:
        trainable_params = num_params
    
    gradient_memory = trainable_params * param_bytes
    
    # 3. 优化器状态
    if optimizer == "adam":
        optimizer_bytes = 8 if precision == "fp32" else 4
    elif optimizer == "sgd":
        optimizer_bytes = 4 if precision == "fp32" else 2
    elif optimizer == "8bit":
        optimizer_bytes = 2
    else:
        optimizer_bytes = 8
    
    optimizer_memory = trainable_params * optimizer_bytes
    
    # 4. 激活值（简化估算）
    # 每层: batch × seq × hidden × 4 (FP32)
    activation_per_layer = batch_size * seq_len * hidden_size * 4
    # 考虑attention和FFN，乘以层数
    activation_memory = activation_per_layer * num_layers * 2  # 乘以2考虑attention矩阵
    
    if use_checkpointing:
        activation_memory *= 0.3  # 减少70%
    
    # 5. 临时缓冲区
    temp_memory = 2 * 1024**3  # 2GB
    
    total = (model_memory + gradient_memory + optimizer_memory + 
             activation_memory + temp_memory) / (1024**3)
    
    return {
        "model_params": model_memory / (1024**3),
        "gradients": gradient_memory / (1024**3),
        "optimizer": optimizer_memory / (1024**3),
        "activations": activation_memory / (1024**3),
        "temporary": temp_memory / (1024**3),
        "total": total
    }

# 示例：OPT-1.3B
result = calculate_training_memory(
    num_params=1.3,
    batch_size=8,
    seq_len=2048,
    hidden_size=2048,
    num_layers=24,
    precision="fp32",
    optimizer="adam"
)

print(f"总显存: {result['total']:.2f} GB")
print(f"  模型参数: {result['model_params']:.2f} GB")
print(f"  梯度: {result['gradients']:.2f} GB")
print(f"  优化器: {result['optimizer']:.2f} GB")
print(f"  激活值: {result['activations']:.2f} GB")
print(f"  临时缓冲区: {result['temporary']:.2f} GB")
```

## 7. 实际监控显存

### 使用nvidia-smi
```bash
watch -n 1 nvidia-smi
```

### 在代码中监控
```python
import torch

def print_memory_usage():
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        max_allocated = torch.cuda.max_memory_allocated() / 1024**3
        
        print(f"已分配: {allocated:.2f} GB")
        print(f"已保留: {reserved:.2f} GB")
        print(f"峰值分配: {max_allocated:.2f} GB")
```

## 8. 常见模型的显存估算

| 模型大小 | FP32全量微调 | FP16全量微调 | FP16+LoRA | FP16+Checkpointing |
|---------|-------------|-------------|-----------|-------------------|
| 1.3B    | 30-35 GB    | 20-27 GB    | 12-19 GB  | 15-20 GB          |
| 6.7B    | 80-100 GB   | 50-70 GB    | 20-30 GB  | 35-45 GB          |
| 13B     | 150-180 GB  | 90-120 GB   | 30-50 GB  | 60-80 GB          |
| 30B     | 300-400 GB  | 180-250 GB  | 60-100 GB | 120-160 GB        |

*注：以上为估算值，实际值取决于batch size、序列长度等超参数*

