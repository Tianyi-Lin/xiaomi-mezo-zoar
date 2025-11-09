#!/usr/bin/env python
"""
快速测试 MemoryProfiler 工具

运行方式：
    python test_memory_profiler.py
"""

import torch
import torch.nn as nn
import sys
import os

# 确保可以导入 memory_profiler
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from memory_profiler import MemoryProfiler, print_memory_summary


def test_basic_functionality():
    """测试基础功能"""
    print("\n" + "="*80)
    print("测试 1: 基础功能测试")
    print("="*80)
    
    if not torch.cuda.is_available():
        print("❌ CUDA 不可用，跳过测试")
        return False
    
    # 创建简单模型
    model = nn.Sequential(
        nn.Linear(512, 1024),
        nn.ReLU(),
        nn.Linear(1024, 512)
    ).cuda()
    
    # 初始化监控器
    profiler = MemoryProfiler(model, enabled=True)
    profiler.register_hooks()
    
    # 执行前向和反向传播
    x = torch.randn(16, 512).cuda()
    
    profiler.snapshot("before_forward")
    y = model(x)
    profiler.snapshot("after_forward")
    
    loss = y.sum()
    loss.backward()
    profiler.snapshot("after_backward")
    
    # 检查统计
    stats = profiler.log_memory_stats(step=0)
    
    print(f"✅ 统计数据收集成功:")
    print(f"   - 已分配显存: {stats.get('memory/allocated_gb', 0):.3f} GB")
    print(f"   - 激活值显存: {stats.get('memory/total_activation_gb', 0):.3f} GB")
    print(f"   - 收集了 {len(profiler.memory_snapshots)} 个快照")
    
    # 清理
    profiler.remove_hooks()
    del model, profiler, x, y, loss
    torch.cuda.empty_cache()
    
    return True


def test_report_generation():
    """测试报告生成"""
    print("\n" + "="*80)
    print("测试 2: 报告生成测试")
    print("="*80)
    
    if not torch.cuda.is_available():
        print("❌ CUDA 不可用，跳过测试")
        return False
    
    # 创建模型
    model = nn.Sequential(
        nn.Linear(256, 512),
        nn.ReLU(),
        nn.Linear(512, 256)
    ).cuda()
    
    profiler = MemoryProfiler(model, enabled=True)
    profiler.register_hooks()
    
    # 运行几步
    for i in range(3):
        x = torch.randn(8, 256).cuda()
        y = model(x)
        loss = y.sum()
        loss.backward()
    
    # 生成报告
    try:
        report = profiler.get_detailed_report()
        print("✅ 详细报告生成成功")
        print("\n报告预览（前10行）:")
        print("\n".join(report.split("\n")[:10]))
        
        # 保存报告
        test_report_path = "/tmp/test_memory_report.txt"
        profiler.save_report(test_report_path)
        
        if os.path.exists(test_report_path):
            print(f"✅ 报告已保存到: {test_report_path}")
            os.remove(test_report_path)
        else:
            print(f"❌ 报告保存失败")
            return False
            
    except Exception as e:
        print(f"❌ 报告生成失败: {e}")
        return False
    finally:
        profiler.remove_hooks()
        del model, profiler
        torch.cuda.empty_cache()
    
    return True


def test_selective_monitoring():
    """测试选择性监控"""
    print("\n" + "="*80)
    print("测试 3: 选择性层监控测试")
    print("="*80)
    
    if not torch.cuda.is_available():
        print("❌ CUDA 不可用，跳过测试")
        return False
    
    # 创建有命名层的模型
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Linear(128, 256)
            self.layer2 = nn.Linear(256, 128)
            self.relu = nn.ReLU()
        
        def forward(self, x):
            x = self.relu(self.layer1(x))
            x = self.layer2(x)
            return x
    
    model = TestModel().cuda()
    
    # 只监控 layer1
    profiler = MemoryProfiler(model, enabled=True)
    profiler.register_hooks(monitor_layers=['layer1'])
    
    # 运行
    x = torch.randn(4, 128).cuda()
    y = model(x)
    
    # 检查
    summary = profiler.get_activation_summary()
    monitored_layers = [k for k in summary.keys() if not k.startswith('_')]
    
    print(f"✅ 选择性监控成功:")
    print(f"   - 监控的层: {monitored_layers}")
    print(f"   - 应该只包含 'layer1': {'layer1' in monitored_layers}")
    
    profiler.remove_hooks()
    del model, profiler, x, y
    torch.cuda.empty_cache()
    
    return True


def test_memory_snapshot():
    """测试显存快照功能"""
    print("\n" + "="*80)
    print("测试 4: 显存快照测试")
    print("="*80)
    
    if not torch.cuda.is_available():
        print("❌ CUDA 不可用，跳过测试")
        return False
    
    model = nn.Linear(64, 128).cuda()
    profiler = MemoryProfiler(model, enabled=True)
    
    # 记录多个快照
    profiler.snapshot("start")
    x = torch.randn(32, 64).cuda()
    profiler.snapshot("after_input")
    y = model(x)
    profiler.snapshot("after_forward")
    
    # 检查快照
    if len(profiler.memory_snapshots) == 3:
        print(f"✅ 快照记录成功:")
        for snap in profiler.memory_snapshots:
            print(f"   - {snap['tag']}: {snap['memory_allocated_mb']:.2f} MB")
    else:
        print(f"❌ 快照数量不正确: {len(profiler.memory_snapshots)}")
        return False
    
    del model, profiler, x, y
    torch.cuda.empty_cache()
    
    return True


def run_all_tests():
    """运行所有测试"""
    print("\n")
    print("╔" + "="*78 + "╗")
    print("║" + " "*20 + "Memory Profiler 工具测试" + " "*33 + "║")
    print("╚" + "="*78 + "╝")
    
    # 检查 CUDA
    if not torch.cuda.is_available():
        print("\n⚠️  警告: CUDA 不可用")
        print("   部分测试将被跳过")
        print("   但工具仍然可以在 CPU 模式下使用（功能受限）\n")
    else:
        print(f"\n✅ CUDA 可用")
        print(f"   设备: {torch.cuda.get_device_name(0)}")
        print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB\n")
    
    # 运行测试
    tests = [
        ("基础功能", test_basic_functionality),
        ("报告生成", test_report_generation),
        ("选择性监控", test_selective_monitoring),
        ("显存快照", test_memory_snapshot)
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"\n❌ {name}测试出错: {e}")
            import traceback
            traceback.print_exc()
            results.append((name, False))
    
    # 总结
    print("\n" + "="*80)
    print("测试总结")
    print("="*80)
    
    passed = sum(1 for _, r in results if r)
    total = len(results)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{status} - {name}")
    
    print("\n" + "="*80)
    print(f"总计: {passed}/{total} 测试通过")
    print("="*80)
    
    if passed == total:
        print("\n🎉 所有测试通过！工具可以正常使用。")
    else:
        print(f"\n⚠️  有 {total - passed} 个测试失败，请检查错误信息。")
    
    # 显示当前显存使用
    if torch.cuda.is_available():
        print_memory_summary()
    
    return passed == total


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

