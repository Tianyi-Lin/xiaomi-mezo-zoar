#!/usr/bin/env python3
"""
Test script to verify INT8 + LoRA functionality
"""
import os
import sys
import torch
from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 80)
print("Testing INT8 Model Loading + LoRA")
print("=" * 80)

# Test 1: Load INT8 model
print("\n[Test 1] Loading model with INT8 quantization...")
model_name = "facebook/opt-125m"  # Use small model for testing

try:
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map='auto',
        load_in_8bit=True,
        torch_dtype=torch.float16,
    )
    print("✓ Successfully loaded INT8 model")
    print(f"  Model type: {type(model)}")
    
    # Check for INT8 layers
    int8_layers = []
    for name, module in model.named_modules():
        if 'Linear8bitLt' in str(type(module)):
            int8_layers.append(name)
    
    if int8_layers:
        print(f"✓ Found {len(int8_layers)} INT8 quantized layers")
        print(f"  Sample: {int8_layers[:3]}")
    else:
        print("✗ No INT8 quantized layers found!")
        sys.exit(1)
    
except Exception as e:
    print(f"✗ Failed to load INT8 model: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 2: Apply LoRA to INT8 model
print("\n[Test 2] Applying LoRA to INT8 model...")
try:
    from lora import LoRA
    
    # Count parameters before LoRA
    params_before = sum(p.numel() for p in model.parameters())
    trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  Before LoRA: {trainable_before:,} / {params_before:,} trainable")
    
    # Apply LoRA
    LoRA(model, r=8, alpha=16, float16=True)
    
    # Count parameters after LoRA
    params_after = sum(p.numel() for p in model.parameters())
    trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"  After LoRA: {trainable_after:,} / {params_after:,} trainable")
    print(f"✓ LoRA added {trainable_after:,} trainable parameters")
    
    if trainable_after == 0:
        print("✗ ERROR: No trainable parameters after applying LoRA!")
        sys.exit(1)
    
    # Check for LoRA layers
    lora_layers = []
    for name, module in model.named_modules():
        if 'LoRALinear8bit' in str(type(module)):
            lora_layers.append(name)
    
    if lora_layers:
        print(f"✓ Found {len(lora_layers)} LoRALinear8bit layers")
        print(f"  Sample: {lora_layers[:3]}")
    else:
        print("✗ No LoRALinear8bit layers found!")
        sys.exit(1)
    
except Exception as e:
    print(f"✗ Failed to apply LoRA: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 3: Forward pass
print("\n[Test 3] Testing forward pass with INT8 + LoRA...")
try:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False)
    input_text = "Hello, this is a test."
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(model.device)
    
    # Set to eval mode for inference
    model.eval()
    
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits
    
    print(f"✓ Forward pass successful")
    print(f"  Input shape: {input_ids.shape}")
    print(f"  Output shape: {logits.shape}")
    print(f"  Output dtype: {logits.dtype}")
    print(f"  Output range: [{logits.min():.2f}, {logits.max():.2f}]")
    
except Exception as e:
    print(f"✗ Forward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 4: Backward pass (training mode)
print("\n[Test 4] Testing backward pass with INT8 + LoRA...")
try:
    model.train()
    
    # Forward pass
    outputs = model(input_ids, labels=input_ids)
    loss = outputs.loss
    
    print(f"✓ Forward pass in training mode successful")
    print(f"  Loss: {loss.item():.4f}")
    
    # Backward pass
    loss.backward()
    
    # Check gradients
    grad_count = 0
    total_grad_norm = 0.0
    for name, param in model.named_parameters():
        if param.requires_grad and param.grad is not None:
            grad_count += 1
            total_grad_norm += param.grad.norm().item()
    
    print(f"✓ Backward pass successful")
    print(f"  Parameters with gradients: {grad_count}")
    print(f"  Total gradient norm: {total_grad_norm:.4f}")
    
    if grad_count == 0:
        print("✗ ERROR: No gradients computed!")
        sys.exit(1)
    
except Exception as e:
    print(f"✗ Backward pass failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("\n" + "=" * 80)
print("✓ All tests passed! INT8 + LoRA is working correctly.")
print("=" * 80)

