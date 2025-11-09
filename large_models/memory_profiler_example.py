"""
显存监控工具使用示例

演示如何在训练循环中使用 MemoryProfiler 来监控激活值的显存占用
"""

import torch
import torch.nn as nn
from memory_profiler import MemoryProfiler, print_memory_summary


def example_training_with_memory_profiling():
    """
    完整的训练示例，展示如何集成显存监控
    """
    
    print("=" * 80)
    print("示例：在训练中监控激活值显存占用")
    print("=" * 80)
    
    # 假设你已经加载了模型
    # model = load_model()  # 这里用一个简单的模型代替
    model = nn.Sequential(
        nn.Linear(1024, 2048),
        nn.ReLU(),
        nn.Linear(2048, 2048),
        nn.ReLU(),
        nn.Linear(2048, 1024)
    ).cuda()
    
    # 1. 初始化显存监控器
    profiler = MemoryProfiler(model, enabled=True)
    
    # 2. 注册钩子（可以选择只监控特定层）
    # profiler.register_hooks()  # 监控所有层
    # 或者只监控特定层
    profiler.register_hooks(monitor_layers=None)  # None = 监控所有层
    
    # 3. 在训练循环中使用
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    print("\n开始训练并监控显存...")
    
    for step in range(10):
        # 前向传播前的快照
        profiler.snapshot(tag=f"step_{step}_before_forward")
        
        # 生成假数据
        inputs = torch.randn(32, 1024).cuda()
        targets = torch.randn(32, 1024).cuda()
        
        # 前向传播
        outputs = model(inputs)
        loss = nn.functional.mse_loss(outputs, targets)
        
        # 前向传播后的快照
        profiler.snapshot(tag=f"step_{step}_after_forward")
        
        # 反向传播
        loss.backward()
        
        # 反向传播后的快照
        profiler.snapshot(tag=f"step_{step}_after_backward")
        
        optimizer.step()
        optimizer.zero_grad()
        
        # 每隔几步记录一次显存统计
        if step % 5 == 0:
            stats = profiler.log_memory_stats(step=step, wandb_log=False)
            print(f"\nStep {step} 显存统计:")
            print(f"  已分配: {stats.get('memory/allocated_gb', 0):.3f} GB")
            print(f"  激活值: {stats.get('memory/total_activation_gb', 0):.3f} GB")
            print(f"  峰值: {stats.get('memory/max_allocated_gb', 0):.3f} GB")
    
    # 4. 训练结束后生成详细报告
    print("\n\n" + profiler.get_detailed_report())
    
    # 5. 保存报告到文件
    profiler.save_report("memory_report.txt")
    
    # 6. 清理
    profiler.remove_hooks()
    
    print("\n\n显存监控完成！报告已保存到 memory_report.txt")


def example_integration_with_lora():
    """
    展示如何在 LoRA 训练中集成显存监控
    """
    print("\n" + "=" * 80)
    print("示例：在 LoRA 训练中监控显存")
    print("=" * 80)
    
    # 这里展示如何在实际的训练代码中添加监控
    code_example = """
# 在你的训练脚本（如 run.py）中添加以下代码：

from memory_profiler import MemoryProfiler

# 1. 在模型加载后，初始化显存监控器
model = load_model(...)  # 你的模型加载代码
profiler = MemoryProfiler(model, enabled=True)

# 2. 只监控关键层（可选，减少开销）
# 例如，只监控 attention 层和 LoRA 层
attention_layers = [name for name, _ in model.named_modules() 
                   if 'attn' in name or 'lora' in name]
profiler.register_hooks(monitor_layers=attention_layers)

# 3. 在训练循环中添加快照
for step, batch in enumerate(train_dataloader):
    # 前向传播前
    profiler.snapshot(f"step_{step}_start")
    
    # 你的训练代码
    loss = training_step(model, batch)
    
    # 反向传播后
    profiler.snapshot(f"step_{step}_end")
    
    # 定期记录统计信息
    if step % args.logging_steps == 0:
        stats = profiler.log_memory_stats(step=step, wandb_log=True)
        logger.info(f"Step {step}: Activation memory = {stats.get('memory/total_activation_gb', 0):.2f} GB")

# 4. 训练结束后生成报告
profiler.save_report(os.path.join(args.output_dir, "memory_report.txt"))
profiler.remove_hooks()
"""
    
    print(code_example)


def compare_memory_with_without_gradient_checkpointing():
    """
    对比使用和不使用梯度检查点时的显存占用
    """
    print("\n" + "=" * 80)
    print("对比：梯度检查点对激活值显存的影响")
    print("=" * 80)
    
    # 创建一个简单的模型
    class SimpleModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([
                nn.Linear(1024, 1024) for _ in range(10)
            ])
        
        def forward(self, x):
            for layer in self.layers:
                x = torch.relu(layer(x))
            return x
    
    # 测试 1: 不使用梯度检查点
    print("\n【测试 1】不使用梯度检查点:")
    model1 = SimpleModel().cuda()
    profiler1 = MemoryProfiler(model1, enabled=True)
    profiler1.register_hooks()
    
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(64, 1024).cuda()
    y = model1(x)
    loss = y.sum()
    loss.backward()
    
    stats1 = profiler1.log_memory_stats()
    print(f"  激活值显存: {stats1.get('memory/total_activation_gb', 0):.3f} GB")
    print(f"  峰值显存: {stats1.get('memory/max_allocated_gb', 0):.3f} GB")
    
    profiler1.remove_hooks()
    del model1, profiler1, x, y, loss
    torch.cuda.empty_cache()
    
    # 测试 2: 使用梯度检查点
    print("\n【测试 2】使用梯度检查点:")
    
    class CheckpointedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([
                nn.Linear(1024, 1024) for _ in range(10)
            ])
        
        def forward(self, x):
            for layer in self.layers:
                # 使用梯度检查点
                x = torch.utils.checkpoint.checkpoint(
                    lambda inp: torch.relu(layer(inp)), 
                    x,
                    use_reentrant=False
                )
            return x
    
    model2 = CheckpointedModel().cuda()
    profiler2 = MemoryProfiler(model2, enabled=True)
    profiler2.register_hooks()
    
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(64, 1024).cuda()
    y = model2(x)
    loss = y.sum()
    loss.backward()
    
    stats2 = profiler2.log_memory_stats()
    print(f"  激活值显存: {stats2.get('memory/total_activation_gb', 0):.3f} GB")
    print(f"  峰值显存: {stats2.get('memory/max_allocated_gb', 0):.3f} GB")
    
    # 显示对比
    saved_memory = stats1.get('memory/max_allocated_gb', 0) - stats2.get('memory/max_allocated_gb', 0)
    print(f"\n节省显存: {saved_memory:.3f} GB ({saved_memory/stats1.get('memory/max_allocated_gb', 1)*100:.1f}%)")
    
    profiler2.remove_hooks()


if __name__ == "__main__":
    # 运行示例
    if torch.cuda.is_available():
        print("检测到 CUDA，开始运行示例...\n")
        
        # 示例 1: 基础使用
        example_training_with_memory_profiling()
        
        # 示例 2: LoRA 集成示例
        example_integration_with_lora()
        
        # 示例 3: 梯度检查点对比
        # compare_memory_with_without_gradient_checkpointing()
        
    else:
        print("未检测到 CUDA，仅显示代码示例")
        example_integration_with_lora()

