# SLURM 单卡训练使用指南

## 🎯 快速开始

### 方法 1: 使用简化脚本（推荐）

```bash
# 1. 修改分区名称（如果需要）
vim slurm_single_gpu.sh
# 修改第2行的 --partition=your_partition_name

# 2. 提交作业
sbatch slurm_single_gpu.sh
```

### 方法 2: 使用完整脚本

```bash
# 1. 修改配置
vim slurm_finetune.sh

# 2. 提交作业
sbatch slurm_finetune.sh
```

### 方法 3: 使用现有脚本

```bash
# 直接使用现有的脚本
sbatch finetune_sbatch_job.sh
```

---

## 📋 关键配置说明

### ⭐ 单卡配置（核心）

```bash
#SBATCH --gres=gpu:1    # 分配1张显卡
```

这是**最重要的配置**，用于分配1张GPU。

### 其他常用配置

```bash
#SBATCH --partition=your_partition    # 分区名称
#SBATCH --time=24:00:00               # 最大运行时间
#SBATCH --mem=32G                     # 内存大小
#SBATCH --cpus-per-task=8             # CPU核心数
#SBATCH --output=logs/job_%j.out      # 输出日志
#SBATCH --error=logs/job_%j.err      # 错误日志
```

---

## 🚀 使用示例

### 示例 1: LoRA 训练 + 显存监控

```bash
# 编辑脚本，设置参数
export MODEL=facebook/opt-1.3b
export TASK=SST2
export MODE=lora
export PRECISION=fp16
export PROFILE_MEMORY=true

# 提交作业
sbatch slurm_single_gpu.sh
```

### 示例 2: 通过环境变量传递参数

```bash
# 在提交时设置环境变量
MODEL=facebook/opt-1.3b \
TASK=SST2 \
MODE=lora \
PROFILE_MEMORY=true \
sbatch slurm_single_gpu.sh
```

### 示例 3: 修改现有脚本

```bash
# 编辑 finetune_sbatch_job.sh
vim finetune_sbatch_job.sh

# 添加显存监控
export PROFILE_MEMORY=true

# 提交
sbatch finetune_sbatch_job.sh
```

---

## 📊 查看作业状态

### 查看作业队列

```bash
squeue -u $USER
```

### 查看作业详情

```bash
squeue -j <job_id>
```

### 查看作业输出

```bash
# 实时查看输出
tail -f logs/job_<job_id>.out

# 查看错误日志
cat logs/job_<job_id>.err
```

### 取消作业

```bash
scancel <job_id>
```

---

## 🔍 验证 GPU 分配

### 在脚本中验证

脚本会自动显示 GPU 信息：
```bash
echo "GPU: $CUDA_VISIBLE_DEVICES"
nvidia-smi
```

### 在作业中验证

```bash
# 进入运行中的作业
srun --jobid=<job_id> --pty bash

# 检查 GPU
nvidia-smi
echo $CUDA_VISIBLE_DEVICES
```

---

## ⚙️ 常见配置

### 不同分区

```bash
# 如果您的集群有多个分区
#SBATCH --partition=gpu_partition_1
#SBATCH --partition=gpu_partition_2
```

### 不同 GPU 类型

```bash
# 指定 GPU 类型（如果集群支持）
#SBATCH --gres=gpu:v100:1
#SBATCH --gres=gpu:a100:1
#SBATCH --gres=gpu:a800:1
```

### 限制资源

```bash
# 限制内存
#SBATCH --mem=64G

# 限制 CPU
#SBATCH --cpus-per-task=16

# 限制时间
#SBATCH --time=12:00:00  # 12小时
```

---

## 🐛 故障排除

### 问题 1: 作业一直排队（Pending）

**原因**: 分区资源不足或配置错误

**解决**:
```bash
# 检查分区名称是否正确
sinfo

# 查看队列状态
squeue -u $USER

# 检查资源请求是否合理
scontrol show job <job_id>
```

### 问题 2: 无法分配 GPU

**原因**: `--gres=gpu:1` 配置错误或分区不支持

**解决**:
```bash
# 检查分区是否有 GPU
sinfo -o "%P %G"  # 显示分区和 GPU 信息

# 确认分区名称
sinfo

# 尝试不同的分区
#SBATCH --partition=other_partition
```

### 问题 3: CUDA_VISIBLE_DEVICES 为空

**原因**: SLURM 未正确设置环境变量

**解决**:
```bash
# 在脚本中添加
export CUDA_VISIBLE_DEVICES=$SLURM_LOCALID
# 或
export CUDA_VISIBLE_DEVICES=0
```

### 问题 4: 显存不足

**解决**:
```bash
# 减小 batch size
export BS=4

# 使用 INT8 量化
export PRECISION=int8

# 启用梯度检查点（在 run.py 中添加 --gradient_checkpointing）
```

---

## 📝 完整示例脚本

### 最小配置

```bash
#!/bin/bash
#SBATCH --job-name=train
#SBATCH --partition=your_partition
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%j.out

cd /hpc2hdd/home/tianyilin/MeZO/large_models
bash finetune.sh
```

### 完整配置

```bash
#!/bin/bash
#SBATCH --job-name=finetune_lora
#SBATCH --partition=i64m1tga800u
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1

cd /hpc2hdd/home/tianyilin/MeZO/large_models

export MODEL=facebook/opt-1.3b
export TASK=SST2
export MODE=lora
export PRECISION=fp16
export PROFILE_MEMORY=true

bash finetune.sh
```

---

## 💡 最佳实践

1. **使用日志目录**: 创建 `logs/` 目录存储日志
2. **设置合理时间**: 根据训练时间设置 `--time`
3. **监控资源**: 使用 `nvidia-smi` 监控 GPU 使用
4. **启用显存监控**: 设置 `PROFILE_MEMORY=true` 分析显存
5. **保存配置**: 为不同实验创建不同的脚本文件

---

## 🔗 相关文件

- `slurm_single_gpu.sh` - 简化版单卡脚本
- `slurm_finetune.sh` - 完整版单卡脚本
- `finetune_sbatch_job.sh` - 原有脚本
- `finetune.sh` - 训练脚本

---

## 📚 SLURM 常用命令

```bash
# 提交作业
sbatch script.sh

# 查看作业
squeue -u $USER

# 查看作业详情
scontrol show job <job_id>

# 取消作业
scancel <job_id>

# 查看分区信息
sinfo

# 查看账户信息
sacct -u $USER
```

---

**祝您训练顺利！🚀**

