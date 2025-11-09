#!/usr/bin/env python3
"""
Plot loss curves from saved loss history files.
Based on figures.ipynb from ZoAR-main.
"""

import os
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from pathlib import Path

# Set matplotlib parameters
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.size'] = 12
matplotlib.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams["figure.figsize"] = (3.5, 3)


def curve_smooth_ema(y, alpha=0.9):
    """
    Smooth the curve using exponential moving average.
    """
    smoothed_y = []
    for i in range(len(y)):
        if i == 0:
            smoothed_y.append(y[i])
        else:
            smoothed_y.append((alpha * smoothed_y[i - 1] + (1 - alpha) * y[i]) / (1 - alpha ** (i + 1)))
    return smoothed_y


def curve_smooth_simple(y):
    """
    Smooth the curve using simple moving average.
    """
    smoothed_y = []
    sum_y = 0
    for i in range(len(y)):
        sum_y += y[i]
        smoothed_y.append(sum_y / (i + 1))
    return smoothed_y


def curve_smooth_time_weighted_ema(y_values, x_values=None, smoothing_param=0.5, viewport_scale=1.0):
    """
    Time-weighted exponential moving average.
    """
    if isinstance(y_values, torch.Tensor):
        y_values = y_values.cpu().numpy()
    else:
        y_values = np.array(y_values)
        
    if x_values is None:
        x_values = np.arange(len(y_values))
    elif isinstance(x_values, torch.Tensor):
        x_values = x_values.cpu().numpy()
    else:
        x_values = np.array(x_values)
    
    smoothing_weight = min(np.sqrt(smoothing_param), 0.999)
    last_y = 0 if len(y_values) > 0 else float('nan')
    debias_weight = 0
    range_of_x = 1
    
    smoothed_values = []
    
    for i, y_point in enumerate(y_values):
        prev_x_idx = i - 1 if i > 0 else 0
        change_in_x = ((x_values[i] - x_values[prev_x_idx]) / range_of_x) * viewport_scale
        smoothing_weight_adj = smoothing_weight ** change_in_x
        last_y = last_y * smoothing_weight_adj + y_point
        debias_weight = debias_weight * smoothing_weight_adj + 1
        smoothed_values.append(last_y / debias_weight)
    
    if isinstance(y_values, torch.Tensor):
        return torch.tensor(smoothed_values)
    
    return smoothed_values


def load_loss_history(result_dir, model, optimizer_name, task, mode, num_iterations, 
                      lr, eps_str, opt_type, num_histories, seed, mode_type="train"):
    """
    Load loss history from saved .pt file.
    """
    tag_parts = [
        f"mezo-{model}",
        optimizer_name,
        task,
        mode,
        num_iterations,
        16,  # batch size (default)
        lr,
        eps_str,
    ]
    if opt_type:
        tag_parts.append(opt_type)
    if num_histories > 0:
        tag_parts.append(str(num_histories))
    tag_parts.append(f"s{seed}")
    
    tag = "-".join(map(str, tag_parts))
    loss_file = os.path.join(result_dir, f"{tag}-{mode_type}_loss.pt")
    
    if not os.path.exists(loss_file):
        return None
    
    try:
        loss = torch.load(loss_file)
        if isinstance(loss, list):
            loss = torch.tensor(loss)
        return loss
    except Exception as e:
        print(f"Error loading {loss_file}: {e}")
        return None


def plot_loss_curves(result_dir, model, tasks, optimizers_config, seeds, 
                    num_iterations, eps_str, opt_type, mode="lora", 
                    mode_type="train", smoothing="simple", n_points=12, 
                    y_lims=None, output_file=None):
    """
    Plot loss curves for multiple optimizers and tasks.
    
    Args:
        result_dir: Directory containing result files
        model: Model name (e.g., "opt-1.3b")
        tasks: List of task names
        optimizers_config: List of (optimizer_name, num_histories, label) tuples
        seeds: List of seeds to average over
        num_iterations: Number of training iterations
        eps_str: Epsilon string (e.g., "1e-3")
        opt_type: Optimizer type (e.g., "adam", "radazo")
        mode: Training mode ("ft", "lora", "prefix")
        mode_type: Loss type ("train" or "eval")
        smoothing: Smoothing method ("simple", "ema", "time_weighted")
        n_points: Number of points to plot (for downsampling)
        y_lims: List of y-axis limits for each task
        output_file: Output file path for the figure
    """
    # Convert lr to string format
    lr = "5e-5"  # Default, can be made configurable
    
    plt.figure(figsize=(4 * len(tasks), 4))
    
    for t, task in enumerate(tasks):
        plt.subplot(1, len(tasks), 1 + t)
        
        for i, (optimizer_name, num_histories, label) in enumerate(optimizers_config):
            histories = []
            
            for seed in seeds:
                loss = load_loss_history(
                    result_dir, model, optimizer_name, task, mode,
                    num_iterations, lr, eps_str, opt_type, num_histories, seed, mode_type
                )
                
                if loss is None:
                    print(f"Warning: Could not load loss for {optimizer_name}, seed {seed}")
                    continue
                
                # Apply smoothing
                if smoothing == "ema":
                    loss = curve_smooth_ema(loss, alpha=0.99)
                elif smoothing == "time_weighted":
                    loss = curve_smooth_time_weighted_ema(loss, smoothing_param=0.9)
                elif smoothing == "simple":
                    loss = curve_smooth_simple(loss)
                
                histories.append(loss)
            
            if len(histories) == 0:
                continue
            
            # Average over seeds
            histories_tensor = torch.stack(histories)
            mean_history = histories_tensor.mean(dim=0)
            
            # Downsample for plotting
            start = 0
            end = len(mean_history)
            if mode_type == "train":
                interval = max(1, (end - start) // n_points)
                xs = torch.arange(start, end, interval)
                ys = mean_history[start:end:interval]
            else:
                xs = torch.arange(start, end)
                ys = mean_history
            
            # Plot
            markers = [r'$\triangle$', r'$\boxdot$', 'x', r'$\circ$', r'$\heartsuit$', 's']
            colors = [
                '#EDC948',  # Yellow/Gold
                '#4E79A7',  # Steel Blue
                '#AF7AA1',  # Muted Purple/Pink
                '#59A14F',  # Green
                '#E15759'   # Strong Coral Red
            ]
            
            marker = markers[i % len(markers)]
            color = colors[i % len(colors)]
            
            plt.plot(xs, ys, marker=marker, color=color, label=label, 
                    linestyle='--', markersize=6.0)
        
        plt.xlabel('Iters ($T$)', fontsize=16)
        plt.xticks([0, num_iterations // 2, num_iterations], fontsize=12)
        plt.yticks(fontsize=12)
        if y_lims and t < len(y_lims):
            plt.ylim(None, y_lims[t])
        if t == 0:
            plt.ylabel(f"{mode_type.capitalize()} Loss", fontsize=16)
            plt.legend(fontsize=12)
        plt.title(f"{model.upper()} + {task}", fontsize=20)
    
    plt.tight_layout(rect=[0, 0.07, 1, 0.99], h_pad=0, w_pad=0.0)
    
    if output_file:
        output_dir = os.path.dirname(output_file) if os.path.dirname(output_file) else '.'
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        plt.savefig(output_file, bbox_inches='tight', dpi=300)
        print(f"Saved figure to {output_file}")
    else:
        plt.show()
    
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot loss curves from training results")
    parser.add_argument("--result_dir", type=str, default="result", 
                       help="Directory containing result files")
    parser.add_argument("--model", type=str, default="opt-1.3b",
                       help="Model name (e.g., opt-1.3b, opt-13b)")
    parser.add_argument("--tasks", type=str, nargs="+", default=["SST2", "Copa"],
                       help="List of tasks to plot")
    parser.add_argument("--seeds", type=int, nargs="+", default=[456, 457, 458],
                       help="List of seeds to average over")
    parser.add_argument("--num_iterations", type=int, default=5000,
                       help="Number of training iterations")
    parser.add_argument("--eps_str", type=str, default="1e-2",
                       help="Epsilon string (e.g., 1e-2, 1e-3)")
    parser.add_argument("--opt_type", type=str, default="radazo",
                       help="Optimizer type (adam, radazo)")
    parser.add_argument("--mode", type=str, default="lora",
                       help="Training mode (ft, lora, prefix)")
    parser.add_argument("--mode_type", type=str, default="train",
                       choices=["train", "eval"],
                       help="Loss type to plot (train or eval)")
    parser.add_argument("--smoothing", type=str, default="simple",
                       choices=["simple", "ema", "time_weighted"],
                       help="Smoothing method")
    parser.add_argument("--n_points", type=int, default=12,
                       help="Number of points to plot (for downsampling)")
    parser.add_argument("--y_lims", type=float, nargs="+", default=None,
                       help="Y-axis limits for each task")
    parser.add_argument("--output_file", type=str, default=None,
                       help="Output file path for the figure")
    
    args = parser.parse_args()
    
    # Default optimizers configuration
    # Format: (optimizer_name, num_histories, label)
    optimizers_config = [
        ("vanilla", 15, "Vanilla"),
        ("zoar", 15, "ZoAR"),
        ("zoar", 50, "ZoAR w/ 50 histories"),
    ]
    
    plot_loss_curves(
        result_dir=args.result_dir,
        model=args.model,
        tasks=args.tasks,
        optimizers_config=optimizers_config,
        seeds=args.seeds,
        num_iterations=args.num_iterations,
        eps_str=args.eps_str,
        opt_type=args.opt_type,
        mode=args.mode,
        mode_type=args.mode_type,
        smoothing=args.smoothing,
        n_points=args.n_points,
        y_lims=args.y_lims,
        output_file=args.output_file
    )


if __name__ == "__main__":
    main()

