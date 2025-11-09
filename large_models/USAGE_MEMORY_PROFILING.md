# 激活值显存监控 - 使用说明

## ✅ 已完成的集成

我已经将激活值显存监控工具完整集成到您的训练代码中！

## 🎯 功能特点

- ✅ 自动监控训练过程中的激活值显存占用
- ✅ 定期记录显存统计信息到日志
- ✅ 自动集成到 WandB（如果启用）
- ✅ 训练结束后自动生成详细报告
- ✅ 只监控关键层（attention/LoRA 层），降低开销

## 🚀 使用方法

### 方法 1: 使用环境变量（推荐）

```bash
# 启用显存监控
PROFILE_MEMORY=true bash finetune.sh
```

### 方法 2: 直接修改脚本

编辑 `finetune.sh`，设置：
```bash
PROFILE_MEMORY=true  # 改为 true
```

### 方法 3: 使用命令行参数

```bash
python run.py \
    --model_name facebook/opt-1.3b \
    --task_name SST2 \
    --lora \
    --profile_memory \
    --profile_memory_steps 10 \
    ... 其他参数 ...
```

## 📊 完整示例

### 示例 1: LoRA 训练 + 显存监控

```bash
# 设置环境变量
export TASK=SST2
export MODEL=facebook/opt-1.3b
export MODE=lora
export PRECISION=fp16
export PROFILE_MEMORY=true  # 启用显存监控

# 运行训练
bash finetune.sh
```

### 示例 2: INT8 量化 + LoRA + 显存监控

```bash
TASK=SST2 \
MODEL=facebook/opt-1.3b \
MODE=lora \
PRECISION=int8 \
PROFILE_MEMORY=true \
bash finetune.sh
```

### 示例 3: 自定义显存监控频率

```bash
python run.py \
    --model_name facebook/opt-1.3b \
    --task_name SST2 \
    --lora \
    --profile_memory \
    --profile_memory_steps 5 \
    --num_train 1000 \
    --num_train_epochs 3 \
    --per_device_train_batch_size 8
```

## 📈 查看结果

### 1. 训练过程中的实时监控

训练日志会显示：
```
Step 10: Activation memory = 2.34 GB
Step 20: Activation memory = 2.35 GB
...
```

### 2. WandB 图表（如果启用）

在 WandB 界面可以看到：
- `memory/allocated_gb` - 总显存占用
- `memory/total_activation_gb` - 激活值显存占用
- `memory/max_allocated_gb` - 峰值显存

### 3. 训练结束的详细报告

报告会保存到：`result/YOUR_TASK-MODEL-TAG/memory_report.txt`

示例位置：
```
result/SST2-opt-1.3b-lora-5-8-1e-5-0/memory_report.txt
```

### 4. 报告内容示例

```
================================================================================
显存使用详细报告
================================================================================

整体显存使用:
  已分配: 12.34 GB
  已保留: 14.56 GB
  峰值分配: 15.67 GB
  峰值保留: 16.00 GB

激活值显存占用 (总计: 3456.78 MB = 3.38 GB):
层名称                                              输入(MB)      输出(MB)      总计(MB)    
--------------------------------------------------------------------------------
model.decoder.layers.23.self_attn                     234.56        234.56        469.12
model.decoder.layers.22.self_attn                     234.56        234.56        469.12
...

显存快照 (共 150 个):
标签                      已分配(GB)       已保留(GB)      
--------------------------------------------------
step_100_start             12.34           14.56
step_100_end               12.45           14.56
...
================================================================================
```

## ⚙️ 配置参数

### `--profile_memory`
- 类型: `bool`
- 默认: `False`
- 说明: 是否启用显存监控

### `--profile_memory_steps`
- 类型: `int`
- 默认: `10`
- 说明: 每隔多少步记录一次显存统计
- 建议: 
  - 快速训练：5-10 步
  - 长时间训练：20-50 步

## 💡 优化建议

根据监控结果，您可以采取以下措施：

### 如果激活值占用过大（> 50% 总显存）

#### 1. 启用梯度检查点
```bash
python run.py ... --gradient_checkpointing
```
- **效果**: 减少 30-50% 激活值显存
- **代价**: 增加 20-30% 训练时间

#### 2. 减小 Batch Size
```bash
BS=4 bash finetune.sh  # 而不是 BS=8
```
- **效果**: 线性减少激活值显存
- **代价**: 可能影响收敛速度

#### 3. 使用混合精度
```bash
PRECISION=fp16 bash finetune.sh  # 或 bf16
```
- **效果**: 减少 50% 激活值显存
- **代价**: 几乎无

#### 4. 使用 INT8 量化
```bash
PRECISION=int8 MODE=lora bash finetune.sh
```
- **效果**: 减少模型参数和激活值显存
- **代价**: 可能略微降低精度

## 🐛 故障排除

### 问题 1: 显存监控未启用

**检查清单**:
1. 确认设置了 `PROFILE_MEMORY=true` 或 `--profile_memory`
2. 检查 `memory_profiler.py` 文件是否存在
3. 查看日志中是否有 "Memory profiling enabled" 消息

### 问题 2: 报告文件未生成

**原因**: 训练可能提前中断或出错

**解决方案**: 
```bash
# 检查训练是否正常完成
ls result/YOUR_OUTPUT_DIR/

# 查看日志
tail -n 50 训练日志文件
```

### 问题 3: 显存监控导致训练变慢

**解决方案**: 增大 `profile_memory_steps` 参数
```bash
python run.py ... --profile_memory_steps 50
```

### 问题 4: 激活值统计为 0

**原因**: 可能监控的层太少或监控失败

**解决方案**: 查看日志中的警告信息，或联系支持

## 📚 相关文件

- `memory_profiler.py` - 核心监控工具
- `memory_profiler_example.py` - 使用示例
- `test_memory_profiler.py` - 测试脚本
- `MEMORY_PROFILING_GUIDE.md` - 详细指南

## 🔍 验证安装

运行测试脚本验证工具是否正常：
```bash
cd /hpc2hdd/home/tianyilin/MeZO/large_models
python test_memory_profiler.py
```

预期输出：
```
╔══════════════════════════════════════════════════════════════════════════════╗
║                    Memory Profiler 工具测试                                 ║
╚══════════════════════════════════════════════════════════════════════════════╝

✅ CUDA 可用
   设备: NVIDIA A800 80GB PCIe
   显存: 80.00 GB

测试 1: 基础功能测试
✅ 统计数据收集成功:
   - 已分配显存: 0.123 GB
   - 激活值显存: 0.045 GB
   - 收集了 3 个快照

...

总计: 4/4 测试通过
🎉 所有测试通过！工具可以正常使用。
```

## 🎓 最佳实践

1. **首次使用**: 先在小数据集上测试，确认工具正常工作
2. **长时间训练**: 设置较大的 `profile_memory_steps`（如 50）以减少开销
3. **对比实验**: 
   - 先不启用显存监控，记录基准性能
   - 启用监控后对比，确认开销可接受
4. **报告分析**: 
   - 重点关注显存占用最大的前 10 层
   - 对比不同配置（batch size、精度）的效果

## 💬 技术支持

如果遇到问题：
1. 查看 `MEMORY_PROFILING_GUIDE.md` 中的详细说明
2. 运行 `test_memory_profiler.py` 诊断工具状态
3. 查看训练日志中的错误信息

---

**祝您训练顺利！🚀**

