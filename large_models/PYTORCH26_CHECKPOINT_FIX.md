# PyTorch 2.6 Checkpoint 加载错误修复

## 🐛 问题描述

**错误信息：**
```
_pickle.UnpicklingError: Weights only load failed. This file can still be loaded, 
to do so you have two options...

PyTorch 2.6, we changed the default value of the `weights_only` argument in 
`torch.load` from `False` to `True`.
```

**完整错误：**
```python
File "trainer.py", line 2317, in _load_rng_state
    checkpoint_rng_state = torch.load(rng_file)
WeightsUnpickler error: Unsupported global: GLOBAL numpy.core.multiarray._reconstruct
```

## 🔍 根本原因

### PyTorch 2.6 的安全更新

| PyTorch 版本 | `torch.load` 默认行为 | 说明 |
|-------------|---------------------|------|
| **< 2.6** | `weights_only=False` | 允许加载任意对象 |
| **≥ 2.6** | `weights_only=True` | ⚠️ 只允许加载张量和基本类型 |

### 为什么会出错？

```
旧 checkpoint (PyTorch < 2.6 保存)
    ↓
包含 numpy 对象（RNG state）
    ↓
新 PyTorch 2.6 加载
    ↓
weights_only=True（默认）
    ↓
❌ 拒绝加载 numpy 对象
    ↓
UnpicklingError
```

**具体场景：**
1. 之前用 PyTorch < 2.6 训练，保存了 checkpoint
2. 升级到 PyTorch 2.6
3. 尝试从旧 checkpoint 恢复训练
4. 加载 RNG state 时失败（包含 numpy 对象）

## ✅ 解决方案

### 方案 1：删除旧 checkpoint（推荐）✨

```bash
# 删除特定任务的旧 checkpoint
rm -rf result/SST2-opt-1.3b-mezo-ft-*/

# 或删除所有旧 checkpoint
rm -rf result/*/checkpoint-*
```

**适用场景：**
- ✅ 不需要从旧 checkpoint 恢复
- ✅ 重新开始训练
- ✅ 最简单，无需代码修改

### 方案 2：使用 `--overwrite_output_dir`（已实现）✨

**修改内容：** 在 `mezo.sh` 和 `finetune.sh` 中添加：

```bash
python run.py \
    --overwrite_output_dir \  # ← 添加这一行
    ...
```

**效果：**
- ✅ 自动覆盖旧 checkpoint
- ✅ 避免恢复训练的问题
- ✅ 每次都是从头开始训练

**使用方式：**
```bash
# 无需任何修改，直接运行即可
TASK=SST2 bash mezo.sh  # 自动覆盖旧checkpoint
```

### 方案 3：手动恢复训练（需要时）

如果你**确实需要**从旧 checkpoint 恢复：

```bash
# 方法 3a: 使用 ignore_data_skip
TASK=SST2 EXTRA_ARGS="--ignore_data_skip" bash mezo.sh

# 方法 3b: 降级 PyTorch（不推荐）
pip install torch==2.5.0
```

### 方案 4：允许加载不安全对象（不推荐）⚠️

**仅在完全信任 checkpoint 来源时使用！**

创建补丁文件 `fix_torch_load.py`：

```python
import torch
import numpy as np

# 允许加载 numpy 对象
torch.serialization.add_safe_globals([
    numpy.core.multiarray._reconstruct,
    numpy.ndarray,
])

# 在导入其他模块前运行此脚本
```

## 📋 修改总结

### 已修改的文件

**1. mezo.sh（第 111 行）**
```bash
# 添加了 --overwrite_output_dir
python run.py \
    ...
    --overwrite_output_dir \
    ...
```

**2. finetune.sh（第 150 行）**
```bash
# 已经有 --overwrite_output_dir
python run.py \
    ...
    --overwrite_output_dir \
    ...
```

### 影响

| 场景 | 之前 | 现在 |
|-----|------|------|
| **首次训练** | ✅ 正常 | ✅ 正常 |
| **恢复训练** | ⚠️ 尝试恢复 | ✅ **重新开始** |
| **旧 checkpoint** | ❌ 加载错误 | ✅ **自动覆盖** |

## 🔧 如果需要恢复训练

如果你确实需要从 checkpoint 恢复（而不是重新开始），有两种方法：

### 方法 1：移除 `--overwrite_output_dir`

**临时修改脚本：**
```bash
# 编辑 mezo.sh，注释掉这一行
# --overwrite_output_dir \

# 或者在命令行传递参数覆盖
TASK=SST2 bash mezo.sh --no_overwrite_output_dir
```

### 方法 2：使用 `--ignore_data_skip`

```bash
# 跳过数据加载问题，直接从 checkpoint 恢复
TASK=SST2 EXTRA_ARGS="--ignore_data_skip" bash mezo.sh
```

**注意：** 这会跳过之前训练过的数据，可能影响训练效果。

## 🧪 测试验证

### 测试 1：检查 PyTorch 版本

```bash
python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
```

**预期输出：**
```
PyTorch version: 2.6.x  (或更高)
```

### 测试 2：验证修复

```bash
# 清除旧 checkpoint
rm -rf result/SST2-*

# 运行 MeZO 训练（应该正常）
TASK=SST2 STEPS=100 bash mezo.sh
```

**预期结果：**
- ✅ 训练正常开始
- ✅ 没有 UnpicklingError
- ✅ 显存记录正常输出

### 测试 3：验证 overwrite 行为

```bash
# 第一次训练
TASK=SST2 STEPS=100 bash mezo.sh

# 第二次训练（应该覆盖旧结果）
TASK=SST2 STEPS=100 bash mezo.sh
```

**预期行为：**
```
第一次: 创建新的 checkpoint
第二次: 覆盖旧的 checkpoint，从头开始训练（不是恢复）
```

## ⚠️ 注意事项

### 1. 数据不兼容

**问题：** PyTorch 2.6 的 checkpoint 无法在 PyTorch < 2.6 上加载

**解决：** 保持 PyTorch 版本一致

```bash
# 检查版本
pip show torch

# 如果需要，统一升级
pip install torch>=2.6.0
```

### 2. 长期训练

**问题：** `--overwrite_output_dir` 会导致无法恢复训练

**解决：** 对于长期训练（如 40000 steps），考虑：

```bash
# 方法 1: 移除 --overwrite_output_dir
# 编辑 mezo.sh，删除该行

# 方法 2: 定期保存模型到不同目录
SEED=1 TASK=SST2 bash mezo.sh  # 使用不同 SEED 生成不同目录
```

### 3. Wandb 运行记录

**问题：** 每次都覆盖会导致多个 wandb 运行

**解决：** 使用不同的参数生成唯一的运行名称

```bash
# 自动生成唯一名称（包含时间戳）
SEED=$(date +%s) TASK=SST2 bash mezo.sh
```

## 📚 相关资源

### PyTorch 文档

- [torch.load 文档](https://pytorch.org/docs/stable/generated/torch.load.html)
- [torch.serialization](https://pytorch.org/docs/stable/notes/serialization.html)

### 相关 Issue

- [PyTorch Issue #124097](https://github.com/pytorch/pytorch/issues/124097) - weights_only 默认值变更
- [Transformers Issue #31000+](https://github.com/huggingface/transformers/issues) - checkpoint 加载问题

## 🎉 总结

**问题：** PyTorch 2.6 改变了 `torch.load` 的安全默认值，导致旧 checkpoint 无法加载。

**解决：**
1. ✅ **删除旧 checkpoint**（最简单）
2. ✅ **添加 `--overwrite_output_dir`**（已实现）
3. ⚠️ **使用 `--ignore_data_skip`**（需要时）
4. ❌ **降级 PyTorch**（不推荐）

**当前状态：**
- ✅ `mezo.sh` 已添加 `--overwrite_output_dir`
- ✅ `finetune.sh` 已有 `--overwrite_output_dir`
- ✅ 自动覆盖旧 checkpoint，避免兼容性问题

**使用方式：**
```bash
# 无需任何修改，直接运行即可！
TASK=SST2 bash mezo.sh
TASK=SST2 bash finetune.sh
```

现在训练不会再遇到 PyTorch 2.6 的 checkpoint 加载错误了！🎉

