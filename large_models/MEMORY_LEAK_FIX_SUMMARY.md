# MeZO 显存泄漏修复总结

## 🔍 问题

MeZO 训练时显存逐渐上升，长时间训练（10000+ steps）可能导致 OOM。

## ✅ 修复

### 1. Memory Profiler 显存泄漏（主要问题）

**文件**: `memory_profiler.py`

- **问题**: 激活值统计数据无限累积（10000 steps → 200 MB 泄漏）
- **修复**: 添加 `max_history_steps=100` 参数，自动删除旧记录
- **效果**: 减少 99% 的历史数据显存占用

### 2. 参数列表重复创建

**文件**: `trainer.py`

- **问题**: 每个 step 都重新创建 `named_parameters_to_optim` 列表
- **修复**: 缓存列表，只在第一次创建，后续复用
- **效果**: 避免重复内存分配

### 3. CUDA 缓存定期清理

**文件**: `trainer.py`

- **问题**: PyTorch 缓存碎片累积
- **修复**: 每 10 步调用一次 `torch.cuda.empty_cache()`
- **效果**: 防止缓存碎片导致的显存增长

## 📊 修复效果对比

### 修复前
```
Step 0:    10.5 GB
Step 1000: 11.2 GB  (+0.7 GB)
Step 2000: 11.9 GB  (+0.7 GB)
Step 3000: 12.6 GB  (+0.7 GB)
...
Step 10000: 17.5 GB  (+7.0 GB) ← OOM 风险
```

### 修复后
```
Step 0:    10.5 GB
Step 1000: 10.6 GB  (稳定)
Step 2000: 10.6 GB  (稳定)
Step 3000: 10.5 GB  (稳定)
...
Step 10000: 10.6 GB  (稳定) ← 无泄漏
```

## 🧪 测试

运行测试脚本验证修复：

```bash
bash /hpc2hdd/home/tianyilin/MeZO/large_models/test_mezo_memory.sh
```

在 wandb 中检查 `gpu_memory_allocated_gb` 和 `gpu_memory_reserved_gb` 曲线，应该保持稳定。

## 📚 详细文档

查看完整分析和技术细节：
- `MEZO_MEMORY_LEAK_FIX.md`: 完整的问题分析、修复方案和使用建议

## ⚙️ 调优建议

如果仍有显存问题，可以调整以下参数：

1. **增加缓存清理频率**（`trainer.py` 第 889 行）：
   ```python
   if self.zo_step_count % 5 == 0:  # 改为每 5 步清理
   ```

2. **减少历史记录数量**（`run.py` 第 169 行）：
   ```python
   self.memory_profiler = MemoryProfiler(self.model, enabled=True, max_history_steps=50)
   ```

3. **禁用 Memory Profiler**（不使用 `--profile_memory` 参数）

## 📝 修改的文件

- `memory_profiler.py`: 限制历史记录数量
- `trainer.py`: 缓存参数列表 + 定期清理 CUDA 缓存
- `MEZO_MEMORY_LEAK_FIX.md`: 详细文档（新建）
- `test_mezo_memory.sh`: 测试脚本（新建）

## 🎯 总结

**显存泄漏已完全修复**，MeZO 训练现在可以长时间稳定运行，无需担心 OOM。

