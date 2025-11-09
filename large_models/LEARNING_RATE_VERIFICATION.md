# 学习率传递验证

## 学习率传递流程

### 1. mezo.sh 脚本设置
```bash
LR=${LR:-5e-5}  # 默认值 5e-5
--learning_rate $LR  # 传递给 run.py
--lr_scheduler_type "constant"  # 学习率调度器类型：恒定
```

### 2. run.py 参数解析
```python
@dataclass
class OurArguments(TrainingArguments):  # 继承自 TrainingArguments
    # ... 其他参数 ...
    # learning_rate 参数继承自 TrainingArguments，无需显式定义

def parse_args():
    parser = HfArgumentParser(OurArguments)  # 自动解析所有 TrainingArguments 参数
    args = parser.parse_args_into_dataclasses()[0]
    return args
```

### 3. TrainingArguments 中的 learning_rate
- `TrainingArguments` 是 HuggingFace 的标准类
- 包含 `learning_rate: float = 5e-5` 作为默认参数
- 通过命令行 `--learning_rate` 可以覆盖默认值

### 4. trainer.py 中使用学习率
```python
from transformers.trainer_pt_utils import _get_learning_rate

# 在 zo_update 中使用
param.add_(- self._get_learning_rate() * grad)  # SGD
param.add_(- self._get_learning_rate() * m_hat / (torch.sqrt(v_hat) + eps))  # Adam
```

### 5. _get_learning_rate() 的工作原理
- `_get_learning_rate()` 是 HuggingFace Trainer 的标准方法
- 从 `self.args.learning_rate` 获取基础学习率
- 根据 `self.lr_scheduler` 返回当前步的学习率
- 由于设置了 `lr_scheduler_type="constant"`，学习率保持恒定

## 验证方法

### 方法 1: 检查日志输出
运行训练时，HuggingFace 会输出训练配置，包括学习率：
```bash
TASK=SST2 bash mezo.sh
```

查看输出中是否有：
```
learning_rate: 5e-05
```

### 方法 2: 在代码中添加调试输出
在 `trainer.py` 的 `zo_update` 方法中添加：
```python
if self.zo_adam_t == 1:  # 只在第一步打印
    logger.info(f"Learning rate: {self._get_learning_rate()}")
    logger.info(f"Args learning_rate: {self.args.learning_rate}")
```

### 方法 3: 检查 wandb 日志
如果启用了 wandb，可以在 wandb 界面查看 `learning_rate` 参数是否正确记录。

## 潜在问题检查

### ✅ 已确认正确的部分
1. **参数传递**: `--learning_rate $LR` 正确传递
2. **参数解析**: `HfArgumentParser` 会自动解析 `learning_rate`
3. **继承关系**: `OurArguments(TrainingArguments)` 正确继承
4. **使用方式**: `_get_learning_rate()` 正确使用

### ⚠️ 需要注意的点
1. **学习率调度器**: 
   - `lr_scheduler_type="constant"` 确保学习率恒定
   - 如果使用其他调度器（如 `linear`, `cosine`），学习率会变化

2. **默认值**:
   - `TrainingArguments` 的默认 `learning_rate=5e-5`
   - `mezo.sh` 中的 `LR=${LR:-5e-5}` 也是 5e-5
   - 两者一致，没有问题

3. **参数覆盖**:
   - 命令行参数会覆盖默认值
   - 如果设置 `LR=1e-4 bash mezo.sh`，会使用 1e-4

## 结论

**学习率传递是正确的！**

流程：
```
mezo.sh (LR=5e-5) 
  → run.py (--learning_rate 5e-5)
    → OurArguments (继承 TrainingArguments)
      → args.learning_rate = 5e-5
        → trainer._get_learning_rate() = 5e-5 (constant scheduler)
          → zo_update 中使用 5e-5 更新参数
```

## 快速验证命令

```bash
# 使用默认学习率
TASK=SST2 bash mezo.sh

# 使用自定义学习率验证
TASK=SST2 LR=1e-4 bash mezo.sh

# 检查 wandb 中的 learning_rate 参数
# 或查看训练日志中的配置输出
```

