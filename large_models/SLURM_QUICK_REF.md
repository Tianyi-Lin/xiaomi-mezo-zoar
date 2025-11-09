# SLURM 单卡训练 - 快速参考

## ⚡ 一键提交（最简单）

```bash
# 使用简化脚本
sbatch slurm_single_gpu.sh
```

---

## 🔑 关键配置

### 分配1张显卡（必须）

```bash
#SBATCH --gres=gpu:1
```

### 其他常用配置

```bash
#SBATCH --partition=your_partition    # 分区名称
#SBATCH --time=24:00:00               # 运行时间
#SBATCH --mem=32G                     # 内存
#SBATCH --output=logs/%j.out          # 输出日志
```

---

## 📝 三个脚本对比

| 脚本 | 用途 | 特点 |
|------|------|------|
| `slurm_single_gpu.sh` | 最简配置 | 555 字节，快速上手 |
| `slurm_finetune.sh` | 完整配置 | 2.7KB，包含详细日志和检查 |
| `finetune_sbatch_job.sh` | 原有脚本 | 基础配置 |

---

## 🚀 使用步骤

### 1. 修改分区（如果需要）

```bash
vim slurm_single_gpu.sh
# 修改第2行: #SBATCH --partition=your_partition
```

### 2. 设置训练参数（可选）

```bash
# 在脚本中修改或通过环境变量传递
export MODEL=facebook/opt-1.3b
export TASK=SST2
export MODE=lora
export PROFILE_MEMORY=true
```

### 3. 提交作业

```bash
sbatch slurm_single_gpu.sh
```

### 4. 查看状态

```bash
squeue -u $USER          # 查看队列
tail -f logs/job_*.out   # 查看输出
```

---

## 📊 常用命令

```bash
sbatch script.sh         # 提交作业
squeue -u $USER          # 查看作业
scancel <job_id>         # 取消作业
sinfo                     # 查看分区
```

---

## 💡 快速示例

### LoRA 训练 + 显存监控

```bash
# 编辑脚本
vim slurm_single_gpu.sh

# 添加或修改
export PROFILE_MEMORY=true
export MODE=lora

# 提交
sbatch slurm_single_gpu.sh
```

### 通过环境变量传递参数

```bash
MODEL=facebook/opt-1.3b \
TASK=SST2 \
MODE=lora \
PROFILE_MEMORY=true \
sbatch slurm_single_gpu.sh
```

---

## ⚠️ 常见问题

### Q: 如何知道分区名称？
```bash
sinfo  # 查看所有分区
```

### Q: 作业一直排队？
```bash
squeue -u $USER           # 查看队列
scontrol show job <id>    # 查看详情
```

### Q: 如何查看 GPU？
```bash
# 在脚本中添加
nvidia-smi
echo $CUDA_VISIBLE_DEVICES
```

---

## 📚 详细文档

- **完整指南**: `SLURM_USAGE.md`
- **训练脚本**: `finetune.sh`
- **显存监控**: `README_MEMORY_PROFILING.md`

---

**快速开始**: `sbatch slurm_single_gpu.sh` 🚀

