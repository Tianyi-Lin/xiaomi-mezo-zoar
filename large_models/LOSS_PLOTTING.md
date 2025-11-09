# Loss 记录和绘图功能

## 功能说明

训练过程中会自动记录 loss 历史，并在训练结束时保存到文件，方便后续绘图分析。

## 自动保存的文件

训练完成后，会在 `result/{TASK}-{MODEL}/` 目录下自动保存：

1. **Torch 格式**（用于绘图脚本）：
   - `{tag}-train_loss.pt` - 训练 loss 历史
   - `{tag}-eval_loss.pt` - 评估 loss 历史（如果有）

2. **CSV 格式**（用于 wandb 导出兼容）：
   - `train_loss.csv` - 所有训练运行的 loss（追加模式）
   - `eval_loss.csv` - 所有评估运行的 loss（追加模式）

### 文件命名格式

```
mezo-{model_name}-{opt_name}-{task}-{mode}-{steps}-{batch_size}-{lr}-{eps}-{opt_type}-{num_histories}-s{seed}-{mode_type}_loss.pt
```

示例：
```
mezo-opt-1.3b-zoar-SST2-lora-5000-16-5e-5-1e-2-radazo-15-s456-train_loss.pt
```

## 使用绘图脚本

### 基本用法

```bash
python plot_loss.py \
    --result_dir result \
    --model opt-1.3b \
    --tasks SST2 Copa \
    --seeds 456 457 458 \
    --num_iterations 5000 \
    --eps_str 1e-2 \
    --opt_type radazo \
    --mode lora \
    --mode_type train \
    --output_file figures/loss_curves.pdf
```

### 参数说明

- `--result_dir`: 结果文件目录（默认：`result`）
- `--model`: 模型名称（如：`opt-1.3b`, `opt-13b`）
- `--tasks`: 要绘制的任务列表（如：`SST2 Copa`）
- `--seeds`: 用于平均的种子列表（默认：`456 457 458`）
- `--num_iterations`: 训练迭代次数（默认：`5000`）
- `--eps_str`: Epsilon 字符串（如：`1e-2`, `1e-3`）
- `--opt_type`: 优化器类型（`adam` 或 `radazo`，默认：`radazo`）
- `--mode`: 训练模式（`ft`, `lora`, `prefix`，默认：`lora`）
- `--mode_type`: Loss 类型（`train` 或 `eval`，默认：`train`）
- `--smoothing`: 平滑方法（`simple`, `ema`, `time_weighted`，默认：`simple`）
- `--n_points`: 绘图点数（用于降采样，默认：`12`）
- `--y_lims`: Y 轴限制（可选，为每个任务指定）
- `--output_file`: 输出文件路径（可选，不指定则显示）

### 示例

#### 绘制训练 loss 曲线

```bash
python plot_loss.py \
    --result_dir result \
    --model opt-1.3b \
    --tasks SST2 Copa \
    --seeds 456 457 458 \
    --num_iterations 5000 \
    --eps_str 1e-2 \
    --opt_type radazo \
    --mode lora \
    --output_file figures/train_loss.pdf
```

#### 绘制评估 loss 曲线

```bash
python plot_loss.py \
    --result_dir result \
    --model opt-1.3b \
    --tasks SST2 Copa \
    --seeds 456 457 458 \
    --num_iterations 5000 \
    --eps_str 1e-2 \
    --opt_type radazo \
    --mode lora \
    --mode_type eval \
    --output_file figures/eval_loss.pdf
```

#### 使用 EMA 平滑

```bash
python plot_loss.py \
    --result_dir result \
    --model opt-1.3b \
    --tasks SST2 \
    --smoothing ema \
    --output_file figures/train_loss_ema.pdf
```

## 绘图脚本配置的优化器

默认会绘制以下优化器的对比：
- `vanilla` (15 histories) - Vanilla MeZO
- `zoar` (15 histories) - ZoAR
- `zoar` (50 histories) - ZoAR with 50 histories

如需修改，请编辑 `plot_loss.py` 中的 `optimizers_config` 变量。

## 注意事项

1. **文件路径**：确保 `--result_dir` 指向正确的结果目录
2. **文件存在性**：如果某个优化器/种子的文件不存在，会跳过并显示警告
3. **种子数量**：多个种子会自动平均，建议至少 3 个种子以获得稳定的曲线
4. **平滑方法**：
   - `simple`: 简单移动平均（默认，适合快速查看）
   - `ema`: 指数移动平均（更平滑）
   - `time_weighted`: 时间加权 EMA（最平滑）

## 与 ZoAR-main 的兼容性

保存的文件格式与 ZoAR-main 的 `figures.ipynb` 兼容，可以直接使用相同的绘图代码。

