# MeZO 显存占用估算工具

这个工具可以帮助你根据模型配置和训练参数自动计算MeZO训练的显存占用。

## 使用方法

### 方法1: 直接使用Python脚本

```bash
python3 calculate_memory.py \
    --model_name facebook/opt-1.3b \
    --batch_size 4 \
    --seq_len 2048 \
    --precision fp16 \
    --use_checkpointing
```

### 方法2: 使用Shell脚本（自动读取mezo.sh参数）

```bash
# 设置环境变量（与mezo.sh中相同）
export MODEL=facebook/opt-1.3b
export BS=4
export MODE=ft  # 或 lora, prefix

# 运行估算脚本
bash estimate_memory.sh
```

### 方法3: 在mezo.sh运行前估算

```bash
# 在运行训练前，先估算显存
source mezo.sh  # 这会设置环境变量
bash estimate_memory.sh
```

## 参数说明

### 必需参数
- `--model_name`: 模型名称（如 `facebook/opt-1.3b`）
- `--batch_size`: Batch size
- `--seq_len`: 序列长度（对应 `--max_length` 参数）

### 可选参数
- `--precision`: 精度 (`fp16`, `bf16`, `fp32`)，默认 `fp16`
- `--use_checkpointing`: 是否使用gradient checkpointing
- `--use_lora`: 是否使用LoRA
- `--use_prefix`: 是否使用Prefix Tuning

## 计算原理

### MeZO显存占用组成

1. **模型参数** (必须)
   - FP16: 参数量 × 2 字节
   - FP32: 参数量 × 4 字节

2. **激活值** (主要占用)
   - 包括Attention激活值、FFN激活值、LayerNorm激活值
   - MeZO需要两次前向传播，所以激活值占用约为单次前向的1.5倍
   - 公式: `batch_size × seq_len × hidden_size × num_layers × 字节数 × 1.5`

3. **临时缓冲区**
   - CUDA上下文、中间计算缓冲区等
   - 约 2GB

### MeZO节省的部分

- ❌ **不需要梯度存储** (节省约 参数量 × 2-4 字节)
- ❌ **不需要优化器状态** (节省约 参数量 × 4-8 字节，Adam优化器)

### 对比Adam优化器

Adam优化器需要：
- 模型参数
- 梯度 (参数量 × 2-4 字节)
- 优化器状态 (参数量 × 4-8 字节，包括momentum和variance)
- 激活值
- 临时缓冲区

MeZO只需要：
- 模型参数
- 激活值 (约1.5倍单次前向)
- 临时缓冲区

**节省比例**: 通常可节省 40-60% 的显存

## 示例输出

```
============================================================
MeZO 显存占用计算
============================================================

正在加载模型配置: facebook/opt-1.3b

模型配置信息:
  - 模型名称: facebook/opt-1.3b
  - 参数量: 1.30B
  - Hidden Size: 2048
  - 层数: 24
  - Attention Heads: 32
  - FFN维度: 8192
  - 精度: FP16

训练配置:
  - Batch Size: 4
  - 序列长度: 2048
  - Gradient Checkpointing: True
  - LoRA: False
  - Prefix Tuning: False

============================================================
显存占用明细:
============================================================

1. 模型参数: 2.60 GB
2. 激活值 (MeZO两次前向): 2.40 GB
3. 临时缓冲区: 2.00 GB

============================================================
总显存占用: 7.00 GB (7.00 GB)
============================================================

对比: 如果使用Adam优化器 (FP16):
  - 梯度: 2.60 GB
  - 优化器状态: 5.20 GB
  - 总显存: 14.80 GB (14.80 GB)

MeZO节省: 7.80 GB (7.80 GB, 52.7%)
```

## 优化建议

如果显存不足，可以尝试：

1. **减小batch size** (最直接)
   ```bash
   BS=2 python3 calculate_memory.py ...
   ```

2. **使用gradient checkpointing**
   ```bash
   python3 calculate_memory.py ... --use_checkpointing
   ```

3. **使用LoRA或Prefix Tuning**
   ```bash
   python3 calculate_memory.py ... --use_lora
   # 或
   python3 calculate_memory.py ... --use_prefix
   ```

4. **减小序列长度** (如果任务允许)
   ```bash
   python3 calculate_memory.py ... --seq_len 1024
   ```

5. **使用更小的模型**
   ```bash
   python3 calculate_memory.py --model_name facebook/opt-350m ...
   ```

## 注意事项

1. 这个估算基于理论计算，实际显存占用可能因PyTorch版本、CUDA版本、模型实现等因素有所不同
2. 激活值的计算是估算值，实际值可能因模型架构细节而有所不同
3. 如果使用多GPU训练，每个GPU的显存占用会相应减少
4. 实际运行时建议预留10-20%的显存余量

## 常见模型参数量参考

| 模型 | 参数量 | Hidden Size | 层数 | Attention Heads |
|------|--------|-------------|------|----------------|
| OPT-350M | 350M | 1024 | 24 | 16 |
| OPT-1.3B | 1.3B | 2048 | 24 | 32 |
| OPT-2.7B | 2.7B | 2560 | 32 | 32 |
| OPT-6.7B | 6.7B | 4096 | 32 | 32 |
| OPT-13B | 13B | 5120 | 40 | 40 |
| OPT-30B | 30B | 7168 | 48 | 56 |


