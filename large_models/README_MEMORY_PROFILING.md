# 🎉 激活值显存监控 - 已完成集成

## ⚡ 快速开始（只需一步！）

```bash
# 启用显存监控，就这么简单！
PROFILE_MEMORY=true bash finetune.sh
```

## 📦 完整功能

✅ **自动监控激活值显存占用**  
✅ **训练过程中实时统计**  
✅ **自动生成详细分析报告**  
✅ **集成到 WandB 日志**  
✅ **提供优化建议**  

---

## 📋 完整文件列表

| 文件名 | 大小 | 说明 |
|--------|------|------|
| `memory_profiler.py` | 12K | 🔧 核心监控工具 |
| `memory_profiler_example.py` | 7.3K | 📝 使用示例 |
| `test_memory_profiler.py` | 7.3K | 🧪 自动化测试 |
| `quick_test_profiling.sh` | 3.7K | ⚡ 快速验证脚本 |
| `USAGE_MEMORY_PROFILING.md` | 7.0K | 📖 快速使用指南 |
| `MEMORY_PROFILING_GUIDE.md` | 8.6K | 📚 详细文档 |
| `INTEGRATION_SUMMARY.md` | 7.9K | 📊 集成总结 |

---

## 🚀 三种使用方式

### 方式 1️⃣: 环境变量（最简单）
```bash
PROFILE_MEMORY=true bash finetune.sh
```

### 方式 2️⃣: 修改脚本
在 `finetune.sh` 中设置：
```bash
PROFILE_MEMORY=true  # 第 14 行
```

### 方式 3️⃣: 命令行参数
```bash
python run.py --profile_memory --profile_memory_steps 10 ...
```

---

## 📊 你会得到什么？

### 1. 训练日志中的实时统计
```
Step 10: Activation memory = 2.34 GB
Step 20: Activation memory = 2.35 GB
Step 30: Activation memory = 2.36 GB
```

### 2. WandB 可视化图表
- `memory/allocated_gb` - 总显存
- `memory/total_activation_gb` - 激活值显存  
- `memory/max_allocated_gb` - 峰值显存

### 3. 详细分析报告
保存到：`result/YOUR_TASK/memory_report.txt`

```
================================================================================
显存使用详细报告
================================================================================

整体显存使用:
  已分配: 12.34 GB
  峰值分配: 15.67 GB

激活值显存占用 (总计: 3.38 GB):
层名称                                    输入(MB)    输出(MB)    总计(MB)
------------------------------------------------------------------------
model.decoder.layers.23.self_attn        234.56      234.56      469.12
model.decoder.layers.22.self_attn        234.56      234.56      469.12
...
```

---

## 🧪 验证安装

### 测试工具本身
```bash
python test_memory_profiler.py
```

### 测试完整集成
```bash
bash quick_test_profiling.sh
```

预期输出：
```
✅ memory_profiler.py 存在
✅ MemoryProfiler 工具测试通过
✅ 显存监控已启用
✅ 显存报告已生成
🎉 所有测试通过！
```

---

## 💡 实用示例

### 示例 1: LoRA 训练 + 显存分析
```bash
TASK=SST2 \
MODEL=facebook/opt-1.3b \
MODE=lora \
PRECISION=fp16 \
PROFILE_MEMORY=true \
bash finetune.sh
```

### 示例 2: INT8 量化 + 显存分析
```bash
TASK=SST2 \
MODEL=facebook/opt-1.3b \
MODE=lora \
PRECISION=int8 \
PROFILE_MEMORY=true \
bash finetune.sh
```

### 示例 3: 对比不同 Batch Size
```bash
# 测试 BS=8
BS=8 PROFILE_MEMORY=true bash finetune.sh

# 测试 BS=4
BS=4 PROFILE_MEMORY=true bash finetune.sh

# 对比两次的激活值显存占用
```

---

## 🎯 代码修改说明

### ✅ 已修改的文件

1. **`run.py`** - 添加了显存监控初始化和报告生成
   - 新增参数：`--profile_memory`, `--profile_memory_steps`
   - 自动监控 attention/LoRA 层
   - 训练结束后自动保存报告

2. **`trainer.py`** - 添加了日志集成
   - 覆盖 `log` 方法添加显存统计
   - 自动按频率记录

3. **`finetune.sh`** - 添加了环境变量支持
   - 新增 `PROFILE_MEMORY` 变量
   - 自动传递参数到 Python 脚本

### ⚠️ 无需修改任何现有训练代码！

---

## 🔍 故障排除

### 问题 1: 显存监控未启用
**检查**:
```bash
# 确认参数设置
grep -i "profile_memory" finetune.sh

# 查看训练日志
grep -i "memory profiling" 你的训练日志
```

### 问题 2: 报告未生成
**原因**: 训练可能提前终止

**解决**:
```bash
# 检查输出目录
ls result/YOUR_TASK/

# 查看训练是否正常完成
tail -50 训练日志
```

### 问题 3: 训练变慢
**解决**: 降低监控频率
```bash
python run.py --profile_memory_steps 50 ...
```

---

## 📖 详细文档

- 🚀 **快速指南**: `USAGE_MEMORY_PROFILING.md`
- 📚 **详细文档**: `MEMORY_PROFILING_GUIDE.md`  
- 📊 **集成总结**: `INTEGRATION_SUMMARY.md`

---

## 💭 为什么需要监控激活值？

### LoRA 训练的显存组成

| 部分 | LoRA 是否减少 | 占比 |
|------|--------------|------|
| 模型参数 | ✅ 大幅减少 | ~10% |
| 梯度 | ✅ 大幅减少 | ~5% |
| 优化器状态 | ✅ 大幅减少 | ~5% |
| **激活值** | ❌ **没有减少** | **~80%** |

**结论**: 激活值是 LoRA 训练的主要显存瓶颈！

### 优化方案

根据监控结果：

| 优化方法 | 效果 | 代价 |
|---------|------|------|
| 梯度检查点 | ↓ 30-50% 激活值 | ↑ 20-30% 训练时间 |
| 混合精度 (FP16) | ↓ 50% 激活值 | 几乎无 |
| 减小 Batch Size | 线性减少 | 可能影响收敛 |
| INT8 量化 | ↓ 模型+激活值 | 轻微精度损失 |

---

## 🎁 额外功能

### 自定义监控频率
```bash
# 每 5 步记录一次
python run.py --profile_memory --profile_memory_steps 5 ...
```

### 只监控特定层
代码中已自动优化，只监控：
- `attn` / `attention` 层
- `lora` 层

### WandB 集成
自动记录到 WandB，无需额外配置！

---

## ✨ 核心特性

- 🎯 **一键启用** - 只需设置环境变量
- 🚀 **零学习成本** - 自动工作
- 📊 **详细报告** - 找出显存瓶颈  
- 💡 **优化建议** - 提供具体方案
- 🔗 **WandB 集成** - 可视化监控
- ⚡ **低开销** - 智能选择监控对象

---

## 🎉 开始使用

```bash
# 就是这么简单！
cd /hpc2hdd/home/tianyilin/MeZO/large_models
PROFILE_MEMORY=true bash finetune.sh
```

**训练完成后，查看报告**：
```bash
cat result/YOUR_TASK/memory_report.txt
```

---

**祝您训练顺利！🚀**

如有疑问，请查看 `USAGE_MEMORY_PROFILING.md` 或运行测试脚本 `bash quick_test_profiling.sh`

