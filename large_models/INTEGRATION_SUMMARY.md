# 激活值显存监控 - 集成总结

## 📦 已创建的文件

### 核心工具
1. **`memory_profiler.py`** - 显存监控核心模块
   - 提供 `MemoryProfiler` 类
   - 自动监控各层激活值显存占用
   - 支持显存快照、统计报告生成
   - WandB 集成

2. **`memory_profiler_example.py`** - 使用示例
   - 基础训练循环集成示例
   - LoRA 训练集成示例
   - 梯度检查点效果对比

3. **`test_memory_profiler.py`** - 自动化测试脚本
   - 测试基础功能
   - 测试报告生成
   - 测试选择性监控
   - 测试显存快照

### 文档
4. **`MEMORY_PROFILING_GUIDE.md`** - 详细使用指南
   - 快速开始教程
   - 集成方法
   - 高级用法
   - 优化建议
   - 故障排除

5. **`USAGE_MEMORY_PROFILING.md`** - 快速使用说明
   - 简明使用方法
   - 实际示例
   - 结果查看
   - 最佳实践

6. **`INTEGRATION_SUMMARY.md`** - 本文件（集成总结）

### 测试脚本
7. **`quick_test_profiling.sh`** - 快速验证脚本
   - 自动测试工具安装
   - 运行集成测试
   - 验证报告生成

---

## 🔧 修改的文件

### 1. `run.py`

#### 添加的参数
```python
# 在 OurArguments 类中
profile_memory: bool = False  # 是否启用显存监控
profile_memory_steps: int = 10  # 显存监控频率
```

#### 添加的代码
- **在 `Framework.__init__`** (第 163-182 行)
  ```python
  # 初始化 MemoryProfiler
  if self.args.profile_memory:
      from memory_profiler import MemoryProfiler
      self.memory_profiler = MemoryProfiler(self.model, enabled=True)
      # 只监控关键层
      attention_layers = [name for name, _ in self.model.named_modules() 
                         if 'attn' in name or 'attention' in name or 'lora' in name]
      if len(attention_layers) > 0:
          self.memory_profiler.register_hooks(monitor_layers=attention_layers)
      else:
          self.memory_profiler.register_hooks()
  ```

- **在 `Framework.train`** (第 616-619 行)
  ```python
  # 将 memory_profiler 传递给 trainer
  if self.memory_profiler is not None:
      trainer.memory_profiler = self.memory_profiler
  ```

- **在训练结束后** (第 638-659 行)
  ```python
  # 保存显存分析报告
  if self.memory_profiler is not None:
      report_path = os.path.join(self.args.output_dir, "memory_report.txt")
      self.memory_profiler.save_report(report_path)
      # 记录到 wandb
      if self.args.use_wandb and WANDB_AVAILABLE:
          wandb.log({...})
  ```

### 2. `trainer.py`

#### 添加的方法
- **`__init__`** (第 225-227 行)
  ```python
  def __init__(self, *args, **kwargs):
      super().__init__(*args, **kwargs)
      self.memory_profiler = None  # 将由 Framework 设置
  ```

- **`log` 方法覆盖** (第 229-249 行)
  ```python
  def log(self, logs):
      # 添加显存统计到日志
      if hasattr(self, 'memory_profiler') and self.memory_profiler is not None:
          profile_steps = getattr(self.args, 'profile_memory_steps', 10)
          if self.state.global_step % profile_steps == 0:
              mem_stats = self.memory_profiler.log_memory_stats(...)
              logs.update(mem_stats)
      super().log(logs)
  ```

### 3. `finetune.sh`

#### 添加的配置
```bash
# 第 14 行
PROFILE_MEMORY=${PROFILE_MEMORY:-false}  # 是否启用显存监控

# 第 24-27 行
# 添加显存监控参数
if [ "$PROFILE_MEMORY" == "true" ]; then
    EXTRA_ARGS="$EXTRA_ARGS --profile_memory"
fi
```

---

## ✨ 功能特性

### 1. 自动化集成
- ✅ 无需手动修改训练循环
- ✅ 通过环境变量或命令行参数启用
- ✅ 零代码侵入（非侵入式设计）

### 2. 智能监控
- ✅ 只监控关键层（attention/LoRA），减少开销
- ✅ 可配置监控频率
- ✅ 自动生成详细报告

### 3. 完整集成
- ✅ 集成到训练日志
- ✅ 集成到 WandB
- ✅ 自动保存报告文件

### 4. 低开销
- ✅ 选择性层监控
- ✅ 可配置记录频率
- ✅ 训练结束后自动清理

---

## 🚀 使用方法

### 方法 1: 环境变量（最简单）
```bash
PROFILE_MEMORY=true bash finetune.sh
```

### 方法 2: 命令行参数
```bash
python run.py \
    --model_name facebook/opt-1.3b \
    --task_name SST2 \
    --lora \
    --profile_memory \
    --profile_memory_steps 10 \
    ...
```

### 方法 3: 修改脚本
在 `finetune.sh` 中设置：
```bash
PROFILE_MEMORY=true
```

---

## 📊 输出内容

### 1. 训练过程中
终端日志会显示：
```
Step 10: Activation memory = 2.34 GB
Step 20: Activation memory = 2.35 GB
```

### 2. WandB（如果启用）
自动记录以下指标：
- `memory/allocated_gb` - 当前显存
- `memory/total_activation_gb` - 激活值显存
- `memory/max_allocated_gb` - 峰值显存

### 3. 详细报告
保存到：`result/TASK-MODEL-TAG/memory_report.txt`

包含：
- 整体显存使用统计
- 各层激活值占用排名
- 显存快照历史
- JSON 格式的原始数据

---

## 🧪 测试和验证

### 快速测试
```bash
cd /hpc2hdd/home/tianyilin/MeZO/large_models
python test_memory_profiler.py
```

### 集成测试
```bash
cd /hpc2hdd/home/tianyilin/MeZO/large_models
bash quick_test_profiling.sh
```

预期结果：
```
✅ memory_profiler.py 存在
✅ MemoryProfiler 工具测试通过
✅ 显存监控已启用
✅ 检测到显存统计日志
✅ 显存报告已生成
✅ 显存监控集成测试通过！
```

---

## 📈 实际使用示例

### 示例 1: LoRA + FP16 训练
```bash
TASK=SST2 \
MODEL=facebook/opt-1.3b \
MODE=lora \
PRECISION=fp16 \
PROFILE_MEMORY=true \
bash finetune.sh
```

### 示例 2: LoRA + INT8 量化训练
```bash
TASK=SST2 \
MODEL=facebook/opt-1.3b \
MODE=lora \
PRECISION=int8 \
PROFILE_MEMORY=true \
bash finetune.sh
```

### 示例 3: 对比实验
```bash
# 第一次：不启用显存监控，记录基准性能
PROFILE_MEMORY=false bash finetune.sh

# 第二次：启用显存监控，查看详细分析
PROFILE_MEMORY=true bash finetune.sh

# 对比两次训练的性能差异和显存占用
```

---

## 💡 常见优化建议

根据报告中的激活值占用，可以采取：

### 如果激活值 > 50% 总显存
1. **启用梯度检查点** - 减少 30-50% 激活值
2. **减小 Batch Size** - 线性减少显存
3. **使用混合精度 (FP16/BF16)** - 减少 50% 激活值
4. **使用 INT8 量化** - 减少模型和激活值显存

### 如果训练很慢
1. **增大 `profile_memory_steps`** - 减少监控频率
2. **减少监控的层数** - 只监控最关键的层
3. **关闭显存监控** - 在生产环境中

---

## 🎯 设计原则

1. **非侵入式** - 不修改核心训练逻辑
2. **易用性** - 一个环境变量即可启用
3. **低开销** - 智能选择监控层和频率
4. **完整性** - 集成日志、WandB、报告文件
5. **可扩展** - 易于添加新功能

---

## 📝 代码统计

### 新增代码
- `memory_profiler.py`: ~350 行
- `run.py` 修改: ~60 行
- `trainer.py` 修改: ~30 行
- `finetune.sh` 修改: ~5 行

### 新增文档
- 详细指南: ~500 行
- 使用说明: ~400 行
- 集成总结: ~300 行（本文档）

### 测试代码
- 单元测试: ~300 行
- 示例代码: ~200 行
- 集成测试脚本: ~100 行

**总计**: ~2,200+ 行代码和文档

---

## ✅ 质量保证

- ✅ 无 Linter 错误
- ✅ 完整的错误处理
- ✅ 详细的日志记录
- ✅ 完善的文档
- ✅ 自动化测试

---

## 🎉 总结

您现在拥有一套完整的激活值显存监控工具！

### 核心优势
1. **一键启用** - `PROFILE_MEMORY=true`
2. **零学习成本** - 自动工作，无需配置
3. **详细报告** - 找出显存瓶颈
4. **优化指导** - 提供具体优化建议

### 开始使用
```bash
PROFILE_MEMORY=true bash finetune.sh
```

### 获取帮助
- 快速指南: `USAGE_MEMORY_PROFILING.md`
- 详细文档: `MEMORY_PROFILING_GUIDE.md`
- 运行测试: `bash quick_test_profiling.sh`

---

**祝您训练顺利！如有问题，请查看文档或运行测试脚本诊断。** 🚀

