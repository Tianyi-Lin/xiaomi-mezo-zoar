#!/usr/bin/env python3
"""
Quick verification script for INT8 + LoRA support
Tests model loading, LoRA injection, and parameter initialization
"""

import torch
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def verify_int8_lora():
    """Verify INT8 + LoRA functionality"""
    
    logger.info("=" * 60)
    logger.info("Verifying INT8 + LoRA Support")
    logger.info("=" * 60)
    
    # Check dependencies
    logger.info("\n1. Checking dependencies...")
    try:
        import bitsandbytes
        logger.info(f"✓ bitsandbytes: {bitsandbytes.__version__}")
    except ImportError:
        logger.error("✗ bitsandbytes not found")
        return False
    
    try:
        import peft
        logger.info(f"✓ peft: {peft.__version__}")
    except ImportError:
        logger.error("✗ peft not found")
        return False
    
    try:
        from transformers import AutoModelForCausalLM, AutoConfig
        logger.info("✓ transformers available")
    except ImportError:
        logger.error("✗ transformers not found")
        return False
    
    # Load INT8 model
    logger.info("\n2. Loading INT8 model...")
    model_name = "facebook/opt-125m"
    try:
        config = AutoConfig.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map='auto',
            load_in_8bit=True,
            torch_dtype=torch.float16,
        )
        logger.info("✓ INT8 model loaded successfully")
    except Exception as e:
        logger.error(f"✗ Failed to load INT8 model: {e}")
        return False
    
    # Check for INT8 layers
    logger.info("\n3. Checking for INT8 quantized layers...")
    has_int8 = False
    for name, module in model.named_modules():
        if 'Linear8bitLt' in str(type(module)):
            logger.info(f"  Found INT8 layer: {name}")
            has_int8 = True
            break
    
    if has_int8:
        logger.info("✓ INT8 quantized layers detected")
    else:
        logger.warning("⚠ No INT8 layers found (unexpected)")
    
    # Prepare model for training
    logger.info("\n4. Preparing model for INT8 training...")
    try:
        try:
            from peft import prepare_model_for_kbit_training
            model = prepare_model_for_kbit_training(model)
            logger.info("✓ Model prepared using prepare_model_for_kbit_training")
        except ImportError:
            from peft import prepare_model_for_int8_training
            model = prepare_model_for_int8_training(model)
            logger.info("✓ Model prepared using prepare_model_for_int8_training")
    except Exception as e:
        logger.error(f"✗ Failed to prepare model: {e}")
        return False
    
    # Apply LoRA
    logger.info("\n5. Applying LoRA to INT8 model...")
    try:
        from lora import LoRA
        lora = LoRA(model, r=8, alpha=16, float16=True)
        logger.info("✓ LoRA applied successfully")
    except Exception as e:
        logger.error(f"✗ Failed to apply LoRA: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Check trainable parameters
    logger.info("\n6. Checking trainable parameters...")
    trainable_params = 0
    total_params = 0
    lora_params = []
    
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
            if 'lora' in name:
                lora_params.append(name)
    
    logger.info(f"  Total parameters: {total_params:,}")
    logger.info(f"  Trainable parameters: {trainable_params:,}")
    logger.info(f"  Trainable percentage: {100 * trainable_params / total_params:.2f}%")
    logger.info(f"  LoRA parameters found: {len(lora_params)}")
    
    if len(lora_params) > 0:
        logger.info(f"  Sample LoRA params: {lora_params[:5]}")
        logger.info("✓ LoRA parameters are trainable")
    else:
        logger.error("✗ No LoRA parameters found!")
        return False
    
    # Check parameter dtypes
    logger.info("\n7. Checking parameter dtypes...")
    for name, param in model.named_parameters():
        if 'lora' in name and param.requires_grad:
            logger.info(f"  {name}: dtype={param.dtype}, device={param.device}, shape={param.shape}")
            if param.dtype != torch.float16:
                logger.warning(f"⚠ LoRA parameter {name} is not FP16!")
            break
    
    # Test forward pass
    logger.info("\n8. Testing forward pass...")
    try:
        model.eval()
        dummy_input = torch.randint(0, 1000, (1, 10)).to(model.device)
        with torch.no_grad():
            output = model(dummy_input)
        logger.info(f"✓ Forward pass successful, output shape: {output.logits.shape}")
    except Exception as e:
        logger.error(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    logger.info("\n" + "=" * 60)
    logger.info("✓✓✓ All verification checks passed! ✓✓✓")
    logger.info("=" * 60)
    
    return True


if __name__ == "__main__":
    success = verify_int8_lora()
    exit(0 if success else 1)


