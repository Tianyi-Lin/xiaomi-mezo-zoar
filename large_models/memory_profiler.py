"""
显存监控工具：用于统计和记录训练过程中的激活值显存占用

使用方法：
1. 在训练开始前初始化 MemoryProfiler
2. 使用 register_hooks 注册钩子来监控各层的激活值
3. 在训练循环中定期调用 log_memory_stats 记录显存统计信息
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional
import logging
from collections import defaultdict
import json
import time

logger = logging.getLogger(__name__)


class MemoryProfiler:
    """监控模型训练过程中的显存使用情况，特别是激活值的显存占用"""
    
    def __init__(self, model: nn.Module, enabled: bool = True, max_history_steps: int = 100):
        """
        Args:
            model: 要监控的模型
            enabled: 是否启用监控（可以在不需要时关闭以减少开销）
            max_history_steps: 最多保留多少步的激活值历史记录（防止显存泄漏）
        """
        self.model = model
        self.enabled = enabled
        self.hooks = []
        self.activation_memory = defaultdict(list)  # 存储每层激活值的显存占用
        self.layer_names = []
        self.memory_snapshots = []  # 存储显存快照
        self.max_history_steps = max_history_steps  # 防止无限累积导致显存泄漏
        self.forward_pass_count = 0  # 记录前向传播次数
        
    def register_hooks(self, monitor_layers: Optional[List[str]] = None):
        """
        注册前向传播钩子来监控激活值
        
        Args:
            monitor_layers: 要监控的层名称列表，None表示监控所有层
        """
        if not self.enabled:
            return
        
        def get_activation_size(tensor):
            """计算张量占用的显存大小（单位：MB）"""
            if tensor is None:
                return 0
            # 计算元素数量 * 每个元素的字节数
            num_elements = tensor.numel()
            bytes_per_element = tensor.element_size()
            return (num_elements * bytes_per_element) / (1024 ** 2)  # MB
        
        def forward_hook(module, input, output):
            """前向传播钩子函数"""
            layer_name = None
            for name, mod in self.model.named_modules():
                if mod is module:
                    layer_name = name
                    break
            
            if layer_name is None:
                return
            
            # 计算输入和输出的显存占用
            input_size = 0
            if isinstance(input, tuple):
                for inp in input:
                    if isinstance(inp, torch.Tensor):
                        input_size += get_activation_size(inp)
            elif isinstance(input, torch.Tensor):
                input_size = get_activation_size(input)
            
            output_size = 0
            if isinstance(output, tuple):
                for out in output:
                    if isinstance(out, torch.Tensor):
                        output_size += get_activation_size(out)
            elif isinstance(output, torch.Tensor):
                output_size = get_activation_size(output)
            
            # 记录显存占用
            self.activation_memory[layer_name].append({
                'input_size_mb': input_size,
                'output_size_mb': output_size,
                'total_size_mb': input_size + output_size
            })
            
            # 防止显存泄漏：限制每层保留的历史记录数量
            # MeZO 每个 step 有 2 次前向传播，所以实际 step 数 = forward_pass_count / 2
            if len(self.activation_memory[layer_name]) > self.max_history_steps * 2:
                # 只保留最近的记录，删除旧的
                self.activation_memory[layer_name] = self.activation_memory[layer_name][-self.max_history_steps:]
        
        # 注册钩子
        for name, module in self.model.named_modules():
            # 跳过容器模块
            if len(list(module.children())) > 0:
                continue
            
            # 如果指定了特定层，只监控这些层
            if monitor_layers is not None and name not in monitor_layers:
                continue
            
            self.layer_names.append(name)
            hook = module.register_forward_hook(forward_hook)
            self.hooks.append(hook)
        
        logger.info(f"Memory profiler: registered {len(self.hooks)} hooks")
    
    def snapshot(self, tag: str = ""):
        """
        记录当前显存快照
        
        Args:
            tag: 快照标签（如 "forward_start", "forward_end", "backward_end"）
        """
        if not self.enabled or not torch.cuda.is_available():
            return
        
        snapshot = {
            'tag': tag,
            'timestamp': time.time(),
            'memory_allocated_mb': torch.cuda.memory_allocated() / (1024 ** 2),
            'memory_reserved_mb': torch.cuda.memory_reserved() / (1024 ** 2),
            'max_memory_allocated_mb': torch.cuda.max_memory_allocated() / (1024 ** 2),
            'max_memory_reserved_mb': torch.cuda.max_memory_reserved() / (1024 ** 2),
        }
        self.memory_snapshots.append(snapshot)
        
        # 防止显存泄漏：限制快照数量
        if len(self.memory_snapshots) > self.max_history_steps * 2:
            self.memory_snapshots = self.memory_snapshots[-self.max_history_steps:]
        
        return snapshot
    
    def get_activation_summary(self) -> Dict:
        """
        获取激活值显存占用的汇总统计
        
        Returns:
            包含各层激活值显存占用统计的字典
        """
        summary = {}
        total_activation_size = 0
        
        for layer_name, records in self.activation_memory.items():
            if not records:
                continue
            
            # 计算平均值
            avg_input = sum(r['input_size_mb'] for r in records) / len(records)
            avg_output = sum(r['output_size_mb'] for r in records) / len(records)
            avg_total = sum(r['total_size_mb'] for r in records) / len(records)
            
            summary[layer_name] = {
                'avg_input_mb': avg_input,
                'avg_output_mb': avg_output,
                'avg_total_mb': avg_total,
                'call_count': len(records)
            }
            total_activation_size += avg_total
        
        summary['_total_activation_size_mb'] = total_activation_size
        return summary
    
    def log_memory_stats(self, step: int = 0, wandb_log: bool = False):
        """
        记录显存统计信息
        
        Args:
            step: 当前训练步数
            wandb_log: 是否记录到 wandb
        """
        if not self.enabled:
            return {}
        
        stats = {
            'step': step,
        }
        
        # CUDA 显存统计
        if torch.cuda.is_available():
            stats.update({
                'memory/allocated_gb': torch.cuda.memory_allocated() / (1024 ** 3),
                'memory/reserved_gb': torch.cuda.memory_reserved() / (1024 ** 3),
                'memory/max_allocated_gb': torch.cuda.max_memory_allocated() / (1024 ** 3),
                'memory/max_reserved_gb': torch.cuda.max_memory_reserved() / (1024 ** 3),
            })
        
        # 激活值统计
        if self.activation_memory:
            summary = self.get_activation_summary()
            stats['memory/total_activation_mb'] = summary.get('_total_activation_size_mb', 0)
            stats['memory/total_activation_gb'] = summary.get('_total_activation_size_mb', 0) / 1024
        
        # 记录到 wandb
        if wandb_log:
            try:
                import wandb
                wandb.log(stats, step=step)
            except ImportError:
                logger.warning("wandb not available, skipping wandb logging")
        
        return stats
    
    def get_detailed_report(self) -> str:
        """
        生成详细的显存使用报告
        
        Returns:
            格式化的报告字符串
        """
        if not self.enabled:
            return "Memory profiler is disabled"
        
        report = ["=" * 80]
        report.append("显存使用详细报告")
        report.append("=" * 80)
        
        # 整体显存统计
        if torch.cuda.is_available():
            report.append(f"\n整体显存使用:")
            report.append(f"  已分配: {torch.cuda.memory_allocated() / (1024 ** 3):.2f} GB")
            report.append(f"  已保留: {torch.cuda.memory_reserved() / (1024 ** 3):.2f} GB")
            report.append(f"  峰值分配: {torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GB")
            report.append(f"  峰值保留: {torch.cuda.max_memory_reserved() / (1024 ** 3):.2f} GB")
        
        # 激活值统计
        if self.activation_memory:
            summary = self.get_activation_summary()
            total_activation = summary.pop('_total_activation_size_mb', 0)
            
            report.append(f"\n激活值显存占用 (总计: {total_activation:.2f} MB = {total_activation/1024:.2f} GB):")
            report.append(f"{'层名称':<50} {'输入(MB)':<12} {'输出(MB)':<12} {'总计(MB)':<12}")
            report.append("-" * 80)
            
            # 按显存占用排序
            sorted_layers = sorted(summary.items(), 
                                 key=lambda x: x[1]['avg_total_mb'], 
                                 reverse=True)
            
            for layer_name, stats in sorted_layers[:20]:  # 只显示前20层
                report.append(
                    f"{layer_name[:48]:<50} "
                    f"{stats['avg_input_mb']:>10.2f}  "
                    f"{stats['avg_output_mb']:>10.2f}  "
                    f"{stats['avg_total_mb']:>10.2f}"
                )
        
        # 显存快照
        if self.memory_snapshots:
            report.append(f"\n显存快照 (共 {len(self.memory_snapshots)} 个):")
            report.append(f"{'标签':<20} {'已分配(GB)':<15} {'已保留(GB)':<15}")
            report.append("-" * 50)
            for snapshot in self.memory_snapshots[-10:]:  # 只显示最后10个
                report.append(
                    f"{snapshot['tag']:<20} "
                    f"{snapshot['memory_allocated_mb']/1024:>13.2f}  "
                    f"{snapshot['memory_reserved_mb']/1024:>13.2f}"
                )
        
        report.append("=" * 80)
        return "\n".join(report)
    
    def save_report(self, filepath: str):
        """将报告保存到文件"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(self.get_detailed_report())
            
            # 同时保存 JSON 格式的详细数据
            json_data = {
                'activation_summary': self.get_activation_summary(),
                'memory_snapshots': self.memory_snapshots
            }
            f.write("\n\n")
            f.write(json.dumps(json_data, indent=2, ensure_ascii=False))
        
        logger.info(f"Memory report saved to {filepath}")
    
    def reset(self):
        """重置所有统计数据"""
        self.activation_memory.clear()
        self.memory_snapshots.clear()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    
    def remove_hooks(self):
        """移除所有钩子"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
    
    def __del__(self):
        """析构函数，自动清理钩子"""
        self.remove_hooks()


def print_memory_summary():
    """打印当前 CUDA 显存使用摘要"""
    if not torch.cuda.is_available():
        print("CUDA 不可用")
        return
    
    print("\n" + "=" * 60)
    print("CUDA 显存使用摘要")
    print("=" * 60)
    
    for i in range(torch.cuda.device_count()):
        print(f"\nGPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  已分配: {torch.cuda.memory_allocated(i) / (1024 ** 3):.2f} GB")
        print(f"  已缓存: {torch.cuda.memory_reserved(i) / (1024 ** 3):.2f} GB")
        print(f"  峰值分配: {torch.cuda.max_memory_allocated(i) / (1024 ** 3):.2f} GB")
        print(f"  峰值缓存: {torch.cuda.max_memory_reserved(i) / (1024 ** 3):.2f} GB")
    
    print("=" * 60 + "\n")


if __name__ == "__main__":
    # 测试示例
    print("Memory Profiler 工具已加载")
    print_memory_summary()

