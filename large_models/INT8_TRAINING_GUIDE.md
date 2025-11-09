# INT8 模型训练支持指南

## 概述

本指南说明如何使用 INT8 量化模型进行训练，包括全参数训练和 LoRA 训练。

## 已完成的修改

### 1. 安装依赖

已安装以下必要的库：
- `bitsandbytes==0.48.2` - INT8 量化支持
- `accelerate==1.10.1` - 分布式训练和混合精度
- `peft==0.3.0` - 参数高效微调（与 transformers 4.28.1 兼容）

### 2. 修改 `run.py`

**第 288-316 行**：改进 INT8 模型准备逻辑
- 尝试使用 PEFT 的 `prepare_model_for_kbit_training`（新版 API）
- 回退到 `prepare_model_for_int8_training`（旧版 API）
- 提供手动准备的后备方案

**第 342-376 行**：改进可训练参数检查
- 详细记录可训练参数的数量和百分比
- 提供清晰的错误消息和解决方案
- 支持全参数训练和适配器方法（LoRA/Prefix）

### 3. 修改 `lora.py`

**第 12-17 行**：添加 bitsandbytes 依赖检查
```python
try:
    import bitsandbytes as bnb
    HAS_BITSANDBYTES = True
except ImportError:
    HAS_BITSANDBYTES = False
```

**第 108-182 行**：新增 `LoRALinear8bit` 类
- 包装原始的 INT8 量化层
- 添加 FP16 的 LoRA 适配器（A 和 B 矩阵）
- 保持 INT8 基础层冻结
- 在正确的设备上初始化 LoRA 参数

**第 211-223 行**：自动检测和适配 INT8 层
- 检测 `Linear8bitLt` INT8 量化层
- 对 INT8 层使用 `LoRALinear8bit` 包装器
- 对普通层使用标准 `LoRALinear`

## 使用方法

### 方法 1：INT8 + LoRA（推荐）

```bash
PRECISION=int8 MODE=lora bash large_models/finetune.sh
```

**特点**：
- ✓ 内存占用最低（INT8 权重 + FP16 LoRA 参数）
- ✓ 训练速度快
- ✓ 可训练参数 < 1% 的总参数
- ✓ 适合大模型微调

### 方法 2：INT8 + Prefix Tuning

```bash
PRECISION=int8 MODE=prefix bash large_models/finetune.sh
```

**特点**：
- ✓ 内存占用低
- ✓ 添加可学习的前缀向量
- ✓ 适合少样本学习

### 方法 3：INT8 全参数训练（有限支持）

```bash
PRECISION=int8 MODE=ft bash large_models/finetune.sh
```

**注意**：
- ⚠ INT8 量化层本身不可训练
- ⚠ 只有 LayerNorm、embedding、bias 等层可训练
- ⚠ 可训练参数比例很低（通常 < 5%）
- ⚠ 效果可能不如 LoRA/Prefix Tuning
- ✓ 需要安装 PEFT 库

## 技术细节

### INT8 量化原理

使用 `bitsandbytes` 库进行 INT8 量化：
1. 权重被量化为 INT8 格式（1 字节/参数）
2. 激活值和梯度仍然是 FP16
3. 前向传播时，INT8 权重被动态反量化为 FP16

### LoRA + INT8 工作原理

```
输入 (FP16) 
  ↓
INT8 基础层 (frozen) → 输出1 (FP16)
  ↓
LoRA 适配器 (FP16, trainable) → 输出2 (FP16)
  ↓
输出1 + 输出2 → 最终输出 (FP16)
```

**关键实现**：
- INT8 层保持冻结（`requires_grad=False`）
- LoRA A/B 矩阵使用 FP16（`torch.float16`）
- LoRA 参数在与 INT8 层相同的设备上初始化
- 训练时只更新 LoRA 参数

### 内存占用对比

以 OPT-1.3B 为例：

| 模式 | 模型权重 | 梯度 | 优化器状态 | 总计 (约) |
|------|---------|------|-----------|----------|
| FP32 全量 | 5.2GB | 5.2GB | 10.4GB | ~21GB |
| FP16 全量 | 2.6GB | 2.6GB | 5.2GB | ~11GB |
| INT8 全量 | 1.3GB | 0.13GB* | 0.26GB* | ~2GB |
| INT8 + LoRA | 1.3GB | 0.003GB | 0.006GB | ~1.4GB |

*只有少量非量化层可训练

## 常见问题

### Q1: 为什么 INT8 全参数训练的 loss 是 0？

**原因**：INT8 量化层本身不可训练，导致没有可训练参数。

**解决方案**：
1. 使用 LoRA：`MODE=lora PRECISION=int8`
2. 使用 Prefix Tuning：`MODE=prefix PRECISION=int8`
3. 确保安装了 PEFT：`uv pip install peft`

### Q2: 如何验证 LoRA 参数是否可训练？

运行验证脚本：
```bash
python large_models/verify_int8_lora.py
```

或在训练日志中查找：
```
Trainable parameter count: XXX / XXX (X.XX%)
```

### Q3: INT8 + LoRA 的精度如何？

通常与 FP16 + LoRA 相当：
- ✓ INT8 量化对大模型影响较小
- ✓ LoRA 适配器使用 FP16，保持精度
- ⚠ 对于小模型（< 1B）可能有轻微性能下降

### Q4: 可以使用其他精度吗？

支持的精度选项：
- `PRECISION=fp32` - FP32 全精度
- `PRECISION=fp16` - FP16 混合精度（推荐）
- `PRECISION=bf16` - BF16 混合精度
- `PRECISION=fp8` - FP8（仅 H100/H800）
- `PRECISION=int8` - INT8 量化

## 示例命令

### 快速测试（小模型 + 小数据集）

```bash
MODEL=facebook/opt-125m \
TASK=SST2 \
EPOCH=1 \
BS=4 \
TRAIN=100 \
DEV=50 \
PRECISION=int8 \
MODE=lora \
bash large_models/finetune.sh
```

### 生产训练（大模型）

```bash
MODEL=facebook/opt-1.3b \
TASK=SST2 \
EPOCH=5 \
BS=8 \
LR=1e-4 \
PRECISION=int8 \
MODE=lora \
bash large_models/finetune.sh
```

## 参考资料

- [bitsandbytes 文档](https://github.com/TimDettmers/bitsandbytes)
- [PEFT 文档](https://github.com/huggingface/peft)
- [LoRA 论文](https://arxiv.org/abs/2106.09685)
- [INT8 量化论文](https://arxiv.org/abs/2208.07339)


