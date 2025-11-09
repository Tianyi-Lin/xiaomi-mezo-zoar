#!/usr/bin/env python3
"""
显存占用计算脚本 - 用于MeZO训练
根据模型配置和训练参数自动计算显存占用
"""

import argparse
import torch
from transformers import AutoConfig
import sys
import os

def format_bytes(bytes_size):
    """格式化字节数为可读格式"""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"

def calculate_model_params_memory(num_params, precision='fp16'):
    """计算模型参数显存占用"""
    bytes_per_param = 2 if precision in ['fp16', 'bf16'] else 4
    return num_params * bytes_per_param

def estimate_activation_memory(batch_size, seq_len, hidden_size, num_layers, 
                               num_attention_heads, precision='fp16', 
                               use_checkpointing=False):
    """
    估算激活值显存占用
    
    对于Transformer模型，激活值主要包括：
    1. Attention激活值: Q, K, V, attention scores, attention output
    2. FFN激活值: 中间层(通常是4×hidden_size)和输出
    3. LayerNorm激活值
    """
    bytes_per_element = 2 if precision in ['fp16', 'bf16'] else 4
    
    # 每层的激活值估算
    # 1. Attention部分
    # Q, K, V: 3 × batch × seq × hidden
    attention_qkv = 3 * batch_size * seq_len * hidden_size * bytes_per_element
    
    # Attention scores: batch × num_heads × seq × seq
    attention_scores = batch_size * num_attention_heads * seq_len * seq_len * bytes_per_element
    
    # Attention output: batch × seq × hidden
    attention_output = batch_size * seq_len * hidden_size * bytes_per_element
    
    # 2. FFN部分
    # 中间层通常是 4×hidden_size
    ffn_intermediate = batch_size * seq_len * (4 * hidden_size) * bytes_per_element
    ffn_output = batch_size * seq_len * hidden_size * bytes_per_element
    
    # 3. LayerNorm等（简化估算）
    layernorm = batch_size * seq_len * hidden_size * bytes_per_element * 2  # 输入和输出
    
    # 单层总激活值
    activation_per_layer = (attention_qkv + attention_scores + attention_output + 
                           ffn_intermediate + ffn_output + layernorm)
    
    # 总激活值 = 单层 × 层数
    # MeZO需要两次前向传播，但第二次可以复用部分内存
    total_activation = activation_per_layer * num_layers * 1.5  # 1.5倍因为两次前向
    
    if use_checkpointing:
        total_activation *= 0.3  # Gradient checkpointing可以减少70%激活值内存
    
    return total_activation

def calculate_mezo_memory(model_name, batch_size, seq_len, precision='fp16',
                          use_checkpointing=False, use_lora=False, use_prefix=False):
    """
    计算MeZO训练的显存占用
    
    MeZO节省的部分：
    - 不需要存储梯度
    - 不需要优化器状态（Adam的momentum和variance）
    
    MeZO仍需要的部分：
    - 模型参数
    - 激活值（前向传播需要，MeZO需要两次前向）
    - 临时缓冲区
    """
    print(f"\n{'='*60}")
    print(f"MeZO 显存占用计算")
    print(f"{'='*60}\n")
    
    # 加载模型配置
    print(f"正在加载模型配置: {model_name}")
    try:
        config = AutoConfig.from_pretrained(model_name)
    except Exception as e:
        print(f"错误: 无法加载模型配置: {e}")
        return None
    
    # 获取模型参数
    hidden_size = getattr(config, 'hidden_size', getattr(config, 'd_model', None))
    num_layers = getattr(config, 'num_hidden_layers', getattr(config, 'num_layers', None))
    num_attention_heads = getattr(config, 'num_attention_heads', getattr(config, 'n_head', None))
    vocab_size = getattr(config, 'vocab_size', None)
    ffn_dim = getattr(config, 'ffn_dim', getattr(config, 'intermediate_size', None))
    
    if hidden_size is None or num_layers is None:
        print(f"警告: 无法从配置中获取完整信息")
        print(f"配置属性: {dir(config)}")
        # 尝试估算参数量
        if 'opt' in model_name.lower():
            # OPT模型参数量估算
            if '1.3b' in model_name.lower() or '1.3B' in model_name.lower():
                num_params = 1.3e9
                hidden_size = 2048
                num_layers = 24
                num_attention_heads = 32
            elif '2.7b' in model_name.lower() or '2.7B' in model_name.lower():
                num_params = 2.7e9
                hidden_size = 2560
                num_layers = 32
                num_attention_heads = 32
            elif '6.7b' in model_name.lower() or '6.7B' in model_name.lower():
                num_params = 6.7e9
                hidden_size = 4096
                num_layers = 32
                num_attention_heads = 32
            elif '13b' in model_name.lower() or '13B' in model_name.lower():
                num_params = 13e9
                hidden_size = 5120
                num_layers = 40
                num_attention_heads = 40
            elif '30b' in model_name.lower() or '30B' in model_name.lower():
                num_params = 30e9
                hidden_size = 7168
                num_layers = 48
                num_attention_heads = 56
            else:
                # 默认使用配置中的值或估算
                num_params = getattr(config, 'num_parameters', None)
                if num_params is None:
                    print("错误: 无法确定模型参数量")
                    return None
        else:
            num_params = getattr(config, 'num_parameters', None)
            if num_params is None:
                print("错误: 无法确定模型参数量")
                return None
    else:
        # 根据配置估算参数量
        # Transformer参数量 = embedding + layers + lm_head
        embedding_params = vocab_size * hidden_size if vocab_size else 0
        # 每层参数: attention (4×hidden²) + FFN (8×hidden²) + layernorm (2×hidden)
        params_per_layer = 12 * hidden_size * hidden_size + 2 * hidden_size
        layer_params = params_per_layer * num_layers
        lm_head_params = vocab_size * hidden_size if vocab_size else 0
        num_params = embedding_params + layer_params + lm_head_params
    
    if ffn_dim is None:
        ffn_dim = 4 * hidden_size  # 默认是hidden_size的4倍
    
    if num_attention_heads is None:
        num_attention_heads = hidden_size // 64  # 估算
    
    print(f"\n模型配置信息:")
    print(f"  - 模型名称: {model_name}")
    print(f"  - 参数量: {num_params/1e9:.2f}B")
    print(f"  - Hidden Size: {hidden_size}")
    print(f"  - 层数: {num_layers}")
    print(f"  - Attention Heads: {num_attention_heads}")
    print(f"  - FFN维度: {ffn_dim}")
    print(f"  - 精度: {precision.upper()}")
    
    print(f"\n训练配置:")
    print(f"  - Batch Size: {batch_size}")
    print(f"  - 序列长度: {seq_len}")
    print(f"  - Gradient Checkpointing: {use_checkpointing}")
    print(f"  - LoRA: {use_lora}")
    print(f"  - Prefix Tuning: {use_prefix}")
    
    # 计算各部分显存占用
    print(f"\n{'='*60}")
    print(f"显存占用明细:")
    print(f"{'='*60}\n")
    
    # 1. 模型参数
    model_memory = calculate_model_params_memory(num_params, precision)
    print(f"1. 模型参数: {format_bytes(model_memory)}")
    
    # 2. 激活值（MeZO的主要内存占用）
    activation_memory = estimate_activation_memory(
        batch_size, seq_len, hidden_size, num_layers, 
        num_attention_heads, precision, use_checkpointing
    )
    print(f"2. 激活值 (MeZO两次前向): {format_bytes(activation_memory)}")
    
    # 3. 临时缓冲区（CUDA上下文等）
    temp_buffer = 2 * 1024**3  # 约2GB
    print(f"3. 临时缓冲区: {format_bytes(temp_buffer)}")
    
    # 4. LoRA额外参数（如果使用）
    lora_memory = 0
    if use_lora:
        # LoRA参数通常占原模型的0.1-1%
        lora_params = num_params * 0.001  # 假设0.1%
        lora_memory = calculate_model_params_memory(lora_params, 'fp32')  # LoRA通常用FP32
        print(f"4. LoRA参数 (FP32): {format_bytes(lora_memory)}")
    
    # 5. Prefix Tuning额外参数（如果使用）
    prefix_memory = 0
    if use_prefix:
        # Prefix通常很小，假设5个prefix tokens
        prefix_params = 5 * hidden_size * 2  # 5个prefix，每层2个（key和value）
        prefix_memory = calculate_model_params_memory(prefix_params, 'fp32')
        print(f"5. Prefix参数 (FP32): {format_bytes(prefix_memory)}")
    
    # 总显存占用
    total_memory = model_memory + activation_memory + temp_buffer + lora_memory + prefix_memory
    
    print(f"\n{'='*60}")
    print(f"总显存占用: {format_bytes(total_memory)} ({total_memory/1024**3:.2f} GB)")
    print(f"{'='*60}\n")
    
    # 对比Adam优化器
    print(f"对比: 如果使用Adam优化器 (FP16):")
    gradient_memory = calculate_model_params_memory(num_params, precision)
    optimizer_memory = num_params * 4  # FP16 Adam: 4字节/参数 (momentum + variance)
    adam_total = model_memory + gradient_memory + optimizer_memory + activation_memory + temp_buffer
    print(f"  - 梯度: {format_bytes(gradient_memory)}")
    print(f"  - 优化器状态: {format_bytes(optimizer_memory)}")
    print(f"  - 总显存: {format_bytes(adam_total)} ({adam_total/1024**3:.2f} GB)")
    print(f"\nMeZO节省: {format_bytes(adam_total - total_memory)} "
          f"({(adam_total - total_memory)/1024**3:.2f} GB, "
          f"{(1 - total_memory/adam_total)*100:.1f}%)\n")
    
    return {
        'model_memory': model_memory,
        'activation_memory': activation_memory,
        'temp_buffer': temp_buffer,
        'lora_memory': lora_memory,
        'prefix_memory': prefix_memory,
        'total_memory': total_memory,
        'adam_total': adam_total
    }

def main():
    parser = argparse.ArgumentParser(description='计算MeZO训练的显存占用')
    parser.add_argument('--model_name', type=str, default='facebook/opt-1.3b',
                       help='模型名称')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='Batch size')
    parser.add_argument('--seq_len', type=int, default=2048,
                       help='序列长度 (max_length)')
    parser.add_argument('--precision', type=str, default='fp16', choices=['fp16', 'bf16', 'fp32'],
                       help='精度')
    parser.add_argument('--use_checkpointing', action='store_true',
                       help='是否使用gradient checkpointing')
    parser.add_argument('--use_lora', action='store_true',
                       help='是否使用LoRA')
    parser.add_argument('--use_prefix', action='store_true',
                       help='是否使用Prefix Tuning')
    
    args = parser.parse_args()
    
    calculate_mezo_memory(
        model_name=args.model_name,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        precision=args.precision,
        use_checkpointing=args.use_checkpointing,
        use_lora=args.use_lora,
        use_prefix=args.use_prefix
    )

if __name__ == '__main__':
    main()


