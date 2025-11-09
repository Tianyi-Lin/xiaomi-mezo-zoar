#!/usr/bin/env python3
"""
详细的激活值计算示例 - 展示每一步的计算过程
"""

def format_bytes(bytes_size):
    """格式化字节数"""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} TB"

def detailed_activation_calculation(batch_size=4, seq_len=2048, hidden_size=2048, 
                                   num_heads=32, num_layers=24, ffn_dim=None, 
                                   precision='fp16', use_checkpointing=False):
    """
    详细展示激活值的计算过程
    """
    if ffn_dim is None:
        ffn_dim = 4 * hidden_size  # 默认是hidden_size的4倍
    
    bytes_per_element = 2 if precision in ['fp16', 'bf16'] else 4
    precision_name = precision.upper()
    
    print("="*70)
    print("激活值显存占用详细计算")
    print("="*70)
    print(f"\n配置参数:")
    print(f"  - Batch Size: {batch_size}")
    print(f"  - 序列长度: {seq_len}")
    print(f"  - Hidden Size: {hidden_size}")
    print(f"  - Attention Heads: {num_heads}")
    print(f"  - 层数: {num_layers}")
    print(f"  - FFN维度: {ffn_dim} (通常是 {hidden_size} × 4)")
    print(f"  - 精度: {precision_name} ({bytes_per_element} 字节/元素)")
    print(f"  - Gradient Checkpointing: {use_checkpointing}")
    
    print("\n" + "="*70)
    print("单层Transformer激活值计算")
    print("="*70)
    
    # 1. Attention部分
    print("\n【1. Attention模块】")
    print("-" * 70)
    
    # Q, K, V
    qkv_shape = f"[{batch_size}, {seq_len}, {hidden_size}]"
    qkv_size = 3 * batch_size * seq_len * hidden_size * bytes_per_element
    print(f"  Q, K, V矩阵:")
    print(f"    - Shape: {qkv_shape} × 3")
    print(f"    - 元素数: {3 * batch_size * seq_len * hidden_size:,}")
    print(f"    - 显存: {format_bytes(qkv_size)}")
    
    # Attention Scores
    scores_shape = f"[{batch_size}, {num_heads}, {seq_len}, {seq_len}]"
    scores_size = batch_size * num_heads * seq_len * seq_len * bytes_per_element
    print(f"\n  Attention Scores矩阵 (最大占用!):")
    print(f"    - Shape: {scores_shape}")
    print(f"    - 元素数: {batch_size * num_heads * seq_len * seq_len:,}")
    print(f"    - 显存: {format_bytes(scores_size)}")
    print(f"    ⚠️  注意: 这是平方复杂度！seq_len翻倍，显存翻4倍")
    
    # Attention Output
    attn_out_shape = f"[{batch_size}, {seq_len}, {hidden_size}]"
    attn_out_size = batch_size * seq_len * hidden_size * bytes_per_element
    print(f"\n  Attention Output:")
    print(f"    - Shape: {attn_out_shape}")
    print(f"    - 元素数: {batch_size * seq_len * hidden_size:,}")
    print(f"    - 显存: {format_bytes(attn_out_size)}")
    
    attention_total = qkv_size + scores_size + attn_out_size
    print(f"\n  Attention模块总计: {format_bytes(attention_total)}")
    
    # 2. FFN部分
    print("\n【2. Feed-Forward Network (FFN)】")
    print("-" * 70)
    
    # FFN Intermediate
    ffn_inter_shape = f"[{batch_size}, {seq_len}, {ffn_dim}]"
    ffn_inter_size = batch_size * seq_len * ffn_dim * bytes_per_element
    print(f"  FFN中间层 (GELU激活前):")
    print(f"    - Shape: {ffn_inter_shape}")
    print(f"    - 元素数: {batch_size * seq_len * ffn_dim:,}")
    print(f"    - 显存: {format_bytes(ffn_inter_size)}")
    
    # FFN Output
    ffn_out_shape = f"[{batch_size}, {seq_len}, {hidden_size}]"
    ffn_out_size = batch_size * seq_len * hidden_size * bytes_per_element
    print(f"\n  FFN输出层:")
    print(f"    - Shape: {ffn_out_shape}")
    print(f"    - 元素数: {batch_size * seq_len * hidden_size:,}")
    print(f"    - 显存: {format_bytes(ffn_out_size)}")
    
    ffn_total = ffn_inter_size + ffn_out_size
    print(f"\n  FFN模块总计: {format_bytes(ffn_total)}")
    
    # 3. LayerNorm
    print("\n【3. LayerNorm】")
    print("-" * 70)
    
    ln_shape = f"[{batch_size}, {seq_len}, {hidden_size}]"
    ln_size = 2 * batch_size * seq_len * hidden_size * bytes_per_element  # 输入和输出
    print(f"  LayerNorm (输入 + 输出):")
    print(f"    - Shape: {ln_shape} × 2")
    print(f"    - 元素数: {2 * batch_size * seq_len * hidden_size:,}")
    print(f"    - 显存: {format_bytes(ln_size)}")
    
    # 单层总计
    print("\n" + "="*70)
    print("单层Transformer总计")
    print("="*70)
    
    per_layer_total = attention_total + ffn_total + ln_size
    print(f"\n单层激活值显存: {format_bytes(per_layer_total)}")
    print(f"\n组成:")
    print(f"  - Attention: {format_bytes(attention_total)} ({attention_total/per_layer_total*100:.1f}%)")
    print(f"  - FFN: {format_bytes(ffn_total)} ({ffn_total/per_layer_total*100:.1f}%)")
    print(f"  - LayerNorm: {format_bytes(ln_size)} ({ln_size/per_layer_total*100:.1f}%)")
    
    # 所有层
    print("\n" + "="*70)
    print("所有层激活值")
    print("="*70)
    
    all_layers_total = per_layer_total * num_layers
    print(f"\n{num_layers}层总激活值: {format_bytes(all_layers_total)}")
    print(f"  = 单层 {format_bytes(per_layer_total)} × {num_layers} 层")
    
    # MeZO特殊情况
    print("\n" + "="*70)
    print("MeZO特殊情况（两次前向传播）")
    print("="*70)
    
    print("\nMeZO需要两次前向传播:")
    print("  1. f(θ + εz) - 第一次前向")
    print("  2. f(θ - εz) - 第二次前向")
    print("\n由于可以部分复用内存，实际占用约为单次前向的1.5倍")
    
    mezo_activation = all_layers_total * 1.5
    print(f"\nMeZO激活值显存: {format_bytes(mezo_activation)}")
    print(f"  = 单次前向 {format_bytes(all_layers_total)} × 1.5")
    
    # Gradient Checkpointing
    if use_checkpointing:
        print("\n" + "="*70)
        print("Gradient Checkpointing优化")
        print("="*70)
        
        checkpointed = mezo_activation * 0.3
        print(f"\n使用Gradient Checkpointing后:")
        print(f"  优化前: {format_bytes(mezo_activation)}")
        print(f"  优化后: {format_bytes(checkpointed)}")
        print(f"  节省: {format_bytes(mezo_activation - checkpointed)} ({70:.0f}%)")
        mezo_activation = checkpointed
    
    # 总结
    print("\n" + "="*70)
    print("总结")
    print("="*70)
    
    print(f"\n最终激活值显存占用: {format_bytes(mezo_activation)}")
    print(f"\n主要占用来源:")
    print(f"  1. Attention Scores矩阵: {format_bytes(scores_size * num_layers * 1.5)}")
    print(f"     (占总激活值的 {scores_size/per_layer_total*100:.1f}%)")
    print(f"  2. FFN中间层: {format_bytes(ffn_inter_size * num_layers * 1.5)}")
    print(f"  3. 其他激活值: {format_bytes((per_layer_total - scores_size - ffn_inter_size) * num_layers * 1.5)}")
    
    return mezo_activation

def compare_different_configs():
    """对比不同配置下的激活值占用"""
    print("\n\n" + "="*70)
    print("不同配置对比")
    print("="*70)
    
    configs = [
        {"batch_size": 1, "seq_len": 1024, "name": "小配置"},
        {"batch_size": 4, "seq_len": 2048, "name": "当前配置"},
        {"batch_size": 8, "seq_len": 2048, "name": "大batch"},
        {"batch_size": 4, "seq_len": 4096, "name": "长序列"},
    ]
    
    base_params = {
        "hidden_size": 2048,
        "num_heads": 32,
        "num_layers": 24,
        "precision": "fp16"
    }
    
    print(f"\n{'配置':<15} {'Batch':<8} {'Seq':<8} {'激活值显存':<15} {'相对当前':<10}")
    print("-" * 70)
    
    baseline = None
    for config in configs:
        params = {**base_params, **{k: v for k, v in config.items() if k != "name"}}
        activation = detailed_activation_calculation(**params, use_checkpointing=False)
        
        if baseline is None:
            baseline = activation
            relative = "100%"
        else:
            relative = f"{activation/baseline*100:.0f}%"
        
        print(f"{config['name']:<15} {config['batch_size']:<8} {config['seq_len']:<8} "
              f"{format_bytes(activation):<15} {relative:<10}")

if __name__ == '__main__':
    import sys
    
    # 默认使用OPT-1.3B的配置
    detailed_activation_calculation(
        batch_size=4,
        seq_len=2048,
        hidden_size=2048,
        num_heads=32,
        num_layers=24,
        precision='fp16',
        use_checkpointing=False
    )
    
    if len(sys.argv) > 1 and sys.argv[1] == '--compare':
        compare_different_configs()


