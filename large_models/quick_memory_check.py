#!/usr/bin/env python3
"""
快速显存检查脚本 - 从实际代码中读取参数并计算显存占用
可以直接在训练前运行，自动读取mezo.sh中的参数
"""

import os
import sys
import subprocess
import re

def get_env_var(var_name, default=None):
    """从环境变量获取值"""
    return os.environ.get(var_name, default)

def parse_sh_file(sh_file='mezo.sh'):
    """解析mezo.sh文件获取参数"""
    params = {}
    if not os.path.exists(sh_file):
        return params
    
    with open(sh_file, 'r') as f:
        content = f.read()
    
    # 提取MODEL
    match = re.search(r'MODEL=\$\{MODEL:-([^}]+)\}', content)
    if match:
        params['model'] = match.group(1)
    
    # 提取BS
    match = re.search(r'BS=\$\{BS:-(\d+)\}', content)
    if match:
        params['batch_size'] = int(match.group(1))
    
    # 提取MODE
    match = re.search(r'MODE=\$\{MODE:-([^}]+)\}', content)
    if match:
        params['mode'] = match.group(1)
    
    # 检查gradient_checkpointing
    if '--gradient_checkpointing' in content:
        params['use_checkpointing'] = True
    
    # 检查LoRA或Prefix
    if '--lora' in content or 'MODE.*lora' in content:
        params['use_lora'] = True
    if '--prefix_tuning' in content or 'MODE.*prefix' in content:
        params['use_prefix'] = True
    
    return params

def main():
    print("="*60)
    print("MeZO 显存占用快速检查")
    print("="*60)
    print()
    
    # 优先从环境变量读取，否则从mezo.sh读取
    model = get_env_var('MODEL') or parse_sh_file().get('model', 'facebook/opt-1.3b')
    batch_size = int(get_env_var('BS') or parse_sh_file().get('batch_size', 4))
    mode = get_env_var('MODE') or parse_sh_file().get('mode', 'ft')
    seq_len = 2048  # 默认值，对应run.py中的max_length
    
    use_checkpointing = '--gradient_checkpointing' in ' '.join(sys.argv) or parse_sh_file().get('use_checkpointing', False)
    use_lora = mode == 'lora' or parse_sh_file().get('use_lora', False)
    use_prefix = mode == 'prefix' or parse_sh_file().get('use_prefix', False)
    
    print(f"检测到的参数:")
    print(f"  - 模型: {model}")
    print(f"  - Batch Size: {batch_size}")
    print(f"  - 模式: {mode}")
    print(f"  - 序列长度: {seq_len} (默认)")
    print(f"  - Gradient Checkpointing: {use_checkpointing}")
    print(f"  - LoRA: {use_lora}")
    print(f"  - Prefix: {use_prefix}")
    print()
    
    # 构建命令
    cmd = [
        sys.executable, 'calculate_memory.py',
        '--model_name', model,
        '--batch_size', str(batch_size),
        '--seq_len', str(seq_len),
        '--precision', 'fp16'
    ]
    
    if use_checkpointing:
        cmd.append('--use_checkpointing')
    if use_lora:
        cmd.append('--use_lora')
    if use_prefix:
        cmd.append('--use_prefix')
    
    print("运行显存计算...")
    print()
    
    # 运行计算脚本
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"错误: 计算脚本运行失败: {e}")
        sys.exit(1)
    except FileNotFoundError:
        print(f"错误: 找不到 calculate_memory.py 文件")
        print(f"请确保在 large_models 目录下运行此脚本")
        sys.exit(1)

if __name__ == '__main__':
    main()


