#!/usr/bin/env python3
"""
诊断 LoRA 训练问题的脚本
检查：梯度流、参数更新、学习率、模型状态等
"""

import torch
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer
from torch.utils.data import Dataset
import sys

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SimpleDataset(Dataset):
    def __init__(self, tokenizer, num_samples=10):
        self.data = []
        for i in range(num_samples):
            text = f"This is a test sentence number {i}. The answer is positive."
            encoding = tokenizer(text, truncation=True, max_length=128, padding='max_length')
            encoding['labels'] = encoding['input_ids'].copy()
            self.data.append(encoding)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return {k: torch.tensor(v) for k, v in self.data[idx].items()}

def diagnose_lora_training():
    """诊断 LoRA 训练问题"""
    
    logger.info("=" * 60)
    logger.info("LoRA 训练诊断工具")
    logger.info("=" * 60)
    
    # 1. 加载模型
    logger.info("\n1. 加载 INT8 模型...")
    model_name = "facebook/opt-125m"
    
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map='auto',
            load_in_8bit=True,
            torch_dtype=torch.float16,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("✓ 模型加载成功")
    except Exception as e:
        logger.error(f"✗ 模型加载失败: {e}")
        return False
    
    # 2. 准备 INT8 训练
    logger.info("\n2. 准备 INT8 训练...")
    try:
        try:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model)
            logger.info("✓ 使用 prepare_model_for_kbit_training")
        except ImportError:
            from peft import prepare_model_for_int8_training
            model = prepare_model_for_int8_training(model)
            logger.info("✓ 使用 prepare_model_for_int8_training")
    except Exception as e:
        logger.error(f"✗ 准备训练失败: {e}")
        return False
    
    # 3. 应用 LoRA
    logger.info("\n3. 应用 LoRA...")
    try:
        from lora import LoRA
        LoRA(model, r=8, alpha=16, float16=True)
        logger.info("✓ LoRA 应用成功")
    except Exception as e:
        logger.error(f"✗ LoRA 应用失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 4. 检查可训练参数
    logger.info("\n4. 检查可训练参数...")
    trainable_params = []
    trainable_param_count = 0
    total_param_count = 0
    
    for name, param in model.named_parameters():
        total_param_count += param.numel()
        if param.requires_grad:
            trainable_params.append(name)
            trainable_param_count += param.numel()
            logger.info(f"  ✓ {name}: shape={param.shape}, dtype={param.dtype}")
    
    logger.info(f"\n可训练参数: {trainable_param_count:,} / {total_param_count:,} ({100*trainable_param_count/total_param_count:.4f}%)")
    
    if trainable_param_count == 0:
        logger.error("✗ 没有可训练参数！")
        return False
    
    # 5. 测试前向传播
    logger.info("\n5. 测试前向传播...")
    model.train()
    
    try:
        dummy_input = torch.randint(0, 1000, (2, 10)).to(model.device)
        dummy_labels = dummy_input.clone()
        
        outputs = model(input_ids=dummy_input, labels=dummy_labels)
        loss = outputs.loss
        
        logger.info(f"✓ 前向传播成功")
        logger.info(f"  Loss: {loss.item():.6f}")
        logger.info(f"  Loss dtype: {loss.dtype}")
        
        if loss.item() == 0.0 or torch.isnan(loss):
            logger.error("✗ Loss 异常（0 或 NaN）")
            return False
            
    except Exception as e:
        logger.error(f"✗ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 6. 测试反向传播
    logger.info("\n6. 测试反向传播...")
    try:
        loss.backward()
        logger.info("✓ 反向传播成功")
        
        # 检查梯度
        has_grad = False
        grad_info = []
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                has_grad = True
                grad_norm = param.grad.norm().item()
                grad_info.append((name, grad_norm))
                if len(grad_info) <= 5:
                    logger.info(f"  ✓ {name}: grad_norm={grad_norm:.6f}")
        
        if not has_grad:
            logger.error("✗ 没有参数有梯度！")
            return False
        else:
            logger.info(f"✓ {len(grad_info)} 个参数有梯度")
            
    except Exception as e:
        logger.error(f"✗ 反向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 7. 测试优化器更新
    logger.info("\n7. 测试优化器更新...")
    try:
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-4
        )
        
        # 保存更新前的参数值
        param_before = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                param_before[name] = param.data.clone()
        
        optimizer.step()
        optimizer.zero_grad()
        
        # 检查参数是否更新
        updated_count = 0
        for name, param in model.named_parameters():
            if param.requires_grad:
                diff = (param.data - param_before[name]).abs().max().item()
                if diff > 1e-10:
                    updated_count += 1
                    if updated_count <= 3:
                        logger.info(f"  ✓ {name}: 参数变化={diff:.10f}")
        
        if updated_count > 0:
            logger.info(f"✓ {updated_count} 个参数被更新")
        else:
            logger.error("✗ 没有参数被更新！")
            return False
            
    except Exception as e:
        logger.error(f"✗ 优化器更新失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 8. 测试多步训练
    logger.info("\n8. 测试多步训练...")
    try:
        model.train()
        losses = []
        
        for step in range(5):
            dummy_input = torch.randint(0, 1000, (2, 10)).to(model.device)
            dummy_labels = dummy_input.clone()
            
            outputs = model(input_ids=dummy_input, labels=dummy_labels)
            loss = outputs.loss
            losses.append(loss.item())
            
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            logger.info(f"  Step {step+1}: loss={loss.item():.6f}")
        
        # 检查 loss 是否下降
        if losses[0] > losses[-1]:
            logger.info(f"✓ Loss 下降: {losses[0]:.6f} → {losses[-1]:.6f}")
        else:
            logger.warning(f"⚠ Loss 未明显下降: {losses[0]:.6f} → {losses[-1]:.6f}")
            logger.warning("  这可能是正常的（样本太少），但在实际训练中应该下降")
            
    except Exception as e:
        logger.error(f"✗ 多步训练失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 9. 学习率诊断
    logger.info("\n9. 学习率诊断...")
    current_lr = optimizer.param_groups[0]['lr']
    logger.info(f"  当前学习率: {current_lr}")
    
    if current_lr < 1e-6:
        logger.warning("⚠ 学习率太小，可能导致 loss 不下降")
        logger.warning("  建议：增加学习率到 1e-5 ~ 1e-4")
    elif current_lr > 1e-3:
        logger.warning("⚠ 学习率较大，可能导致训练不稳定")
        logger.warning("  建议：降低学习率到 1e-5 ~ 1e-4")
    else:
        logger.info("✓ 学习率在合理范围内")
    
    logger.info("\n" + "=" * 60)
    logger.info("✓✓✓ 所有诊断检查通过！LoRA 训练配置正常 ✓✓✓")
    logger.info("=" * 60)
    
    return True

if __name__ == "__main__":
    try:
        success = diagnose_lora_training()
        sys.exit(0 if success else 1)
    except KeyboardInterrupt:
        logger.info("\n用户中断")
        sys.exit(1)
    except Exception as e:
        logger.error(f"诊断过程出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

