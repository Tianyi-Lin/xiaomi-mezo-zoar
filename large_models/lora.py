import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

import torch
from torch import nn
from torch.nn import functional as F
import math

try:
    import bitsandbytes as bnb
    HAS_BITSANDBYTES = True
except ImportError:
    HAS_BITSANDBYTES = False
    logger.warning("bitsandbytes not available. INT8 LoRA will not work.")

def find_module(root_module: nn.Module, key: str):
    """
    Find a module with a specific name in a Transformer model
    From OpenDelta https://github.com/thunlp/OpenDelta
    """
    sub_keys = key.split(".")
    parent_module = root_module
    for sub_key in sub_keys[:-1]:
        parent_module = getattr(parent_module, sub_key)
    module = getattr(parent_module, sub_keys[-1])
    return parent_module, sub_keys[-1], module


class LoRALinear(nn.Linear):
    """
    LoRA implemented in a dense layer
    From https://github.com/microsoft/LoRA/blob/main/loralib/layers.py
    """
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        r: int = 0, 
        lora_alpha: int = 1, 
        lora_dropout: float = 0.,
        fan_in_fan_out: bool = False, # Set this to True if the layer to replace stores weight like (fan_in, fan_out)
        merge_weights: bool = False, # Not sure if this will affect saving/loading models so just set it to be False
        **kwargs
    ):
        nn.Linear.__init__(self, in_features, out_features, **kwargs)

        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights = merge_weights
        self.fan_in_fan_out = fan_in_fan_out
        # Actual trainable parameters
        # Note: LoRA parameters are ALWAYS FP32 for maximum training stability,
        # regardless of the base model precision (FP16/BF16/INT8)
        if r > 0:
            # Get device from base weight
            device = self.weight.device
            # Explicitly create FP32 LoRA parameters (do NOT inherit base weight dtype)
            self.lora_A = nn.Parameter(torch.zeros((r, in_features), dtype=torch.float32, device=device))
            self.lora_B = nn.Parameter(torch.zeros((out_features, r), dtype=torch.float32, device=device))
            self.scaling = self.lora_alpha / self.r
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.transpose(0, 1)

    def reset_parameters(self):
        nn.Linear.reset_parameters(self)
        if hasattr(self, 'lora_A'):
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)

    def train(self, mode: bool = True):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        nn.Linear.train(self, mode)
        if mode:
            if self.merge_weights and self.merged:
                # Make sure that the weights are not merged
                if self.r > 0:
                    self.weight.data -= T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = False
        else:
            if self.merge_weights and not self.merged:
                # Merge the weights and mark it
                if self.r > 0:
                    self.weight.data += T(self.lora_B @ self.lora_A) * self.scaling
                self.merged = True       

    def forward(self, x: torch.Tensor):
        def T(w):
            return w.transpose(0, 1) if self.fan_in_fan_out else w
        if self.r > 0 and not self.merged:
            # Base layer forward (weight may be FP16/BF16 in mixed precision)
            result = F.linear(x, T(self.weight), bias=self.bias)
            
            # LoRA forward (parameters are ALWAYS FP32 for maximum stability)
            # This works with any base model precision: FP32, FP16, BF16
            if self.r > 0:
                # Convert input to FP32 to match LoRA parameter dtype
                x_lora = x.to(self.lora_A.dtype) if x.dtype != self.lora_A.dtype else x
                
                # Compute LoRA output in FP32
                lora_out = (self.lora_dropout(x_lora) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
                
                # Convert LoRA output back to result dtype for addition
                if lora_out.dtype != result.dtype:
                    lora_out = lora_out.to(result.dtype)
                
                result += lora_out
            return result
        else:
            return F.linear(x, T(self.weight), bias=self.bias)


class LoRALinear8bit(nn.Module):
    """
    LoRA for INT8 quantized layers (bitsandbytes)
    Wraps the original INT8 layer and adds LoRA adapters on top
    
    This allows training INT8 quantized models by adding trainable FP32 LoRA parameters
    while keeping the base INT8 weights frozen.
    
    Note: LoRA parameters are FP32 (not FP16) for consistency and stability.
    """
    def __init__(
        self, 
        base_layer,  # The original INT8 quantized layer
        r: int = 8, 
        lora_alpha: int = 16, 
        lora_dropout: float = 0.
    ):
        super().__init__()
        
        if not HAS_BITSANDBYTES:
            raise ImportError("bitsandbytes is required for INT8 LoRA. Install with: pip install bitsandbytes")
        
        self.base_layer = base_layer  # Keep the original INT8 layer
        self.r = r
        self.lora_alpha = lora_alpha
        
        # Get dimensions from the base layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        
        # Optional dropout
        if lora_dropout > 0.:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        
        # LoRA trainable parameters (FP32 for maximum stability and consistency)
        if r > 0:
            # Get device from base layer
            device = next(base_layer.parameters()).device
            
            # Create FP32 LoRA parameters on the same device as the base layer
            # Note: Changed from FP16 to FP32 for consistency with standard LoRA
            self.lora_A = nn.Parameter(torch.zeros((r, self.in_features), dtype=torch.float32, device=device))
            self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), dtype=torch.float32, device=device))
            self.scaling = self.lora_alpha / self.r
            
            # Initialize LoRA parameters
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
        
        # Freeze the base INT8 layer
        for param in self.base_layer.parameters():
            param.requires_grad = False
        
        logger.info(f"Created LoRALinear8bit: {self.in_features} -> {self.out_features}, rank={r}, alpha={lora_alpha}")
    
    def forward(self, x: torch.Tensor):
        # Forward through the frozen INT8 base layer
        # bitsandbytes INT8 layers output FP16
        result = self.base_layer(x)
        
        # Add LoRA adaptation
        if self.r > 0:
            # Convert input to FP32 to match LoRA parameter dtype
            # INT8 base layer outputs FP16, input x might be FP16/FP32
            x_lora = x.to(self.lora_A.dtype) if x.dtype != self.lora_A.dtype else x
            
            # Compute LoRA output in FP32
            # x shape: (batch, seq_len, in_features)
            # A shape: (r, in_features), A^T: (in_features, r)
            # B shape: (out_features, r), B^T: (r, out_features)
            lora_out = (self.lora_dropout(x_lora) @ self.lora_A.transpose(0, 1) @ self.lora_B.transpose(0, 1)) * self.scaling
            
            # Convert LoRA output to match result dtype (FP16) for addition
            if lora_out.dtype != result.dtype:
                lora_out = lora_out.to(result.dtype)
            
            result = result + lora_out
        
        return result
    
    def train(self, mode: bool = True):
        # Set module to train mode
        super().train(mode)
        # Keep base layer in eval mode to maintain INT8 behavior
        self.base_layer.eval()
        return self


class LoRA:

    def __init__(self, model, r, alpha, float16):
        """
        Input:
        r, alpha: LoRA hyperparameters
        float16: Whether the model parameters are float16 or not
        """

        self.model = model
        self.hidden_dim = model.config.hidden_size
        self.float16 = float16

        if model.config.model_type == "opt":
            attention_name = "attn"
        elif model.config.model_type == "roberta":
            attention_name = "attention"
        else:
            raise NotImplementedError

        # Insert LoRA
        for key, _ in model.named_modules():
            if key[-len(attention_name):] == attention_name:
                logger.info(f"Inject lora to: {key}")
                parent, child_name, attn = find_module(model, key)

                if model.config.model_type == "opt":
                    # Check if layers are INT8 quantized
                    is_int8_q = 'Linear8bitLt' in str(type(attn.q_proj))
                    is_int8_v = 'Linear8bitLt' in str(type(attn.v_proj))
                    
                    if is_int8_q or is_int8_v:
                        logger.info(f"  Detected INT8 quantized layers in {key}, using LoRALinear8bit wrapper")
                        
                        # Wrap INT8 layers with LoRA adapters (FP16 LoRA on top of INT8 base)
                        if is_int8_q:
                            attn.q_proj = LoRALinear8bit(attn.q_proj, r=r, lora_alpha=alpha)
                        if is_int8_v:
                            attn.v_proj = LoRALinear8bit(attn.v_proj, r=r, lora_alpha=alpha)
                    else:
                        # Standard LoRA for non-quantized layers
                        logger.info(f"  Using standard LoRALinear for {key}")
                        original_q_weight = attn.q_proj.weight.data
                        original_q_bias = attn.q_proj.bias.data if attn.q_proj.bias is not None else None
                        original_v_weight = attn.v_proj.weight.data
                        original_v_bias = attn.v_proj.bias.data if attn.v_proj.bias is not None else None
                        
                        attn.q_proj = LoRALinear(
                            model.config.hidden_size, 
                            model.config.hidden_size, 
                            r=r, 
                            lora_alpha=alpha, 
                            bias=model.config.enable_bias
                        ).to(original_q_weight.device)
                        
                        attn.v_proj = LoRALinear(
                            model.config.hidden_size, 
                            model.config.hidden_size, 
                            r=r, 
                            lora_alpha=alpha, 
                            bias=model.config.enable_bias
                        ).to(original_v_weight.device)
                        
                        # Copy original weights (maintaining their dtype)
                        attn.q_proj.weight.data = original_q_weight
                        if original_q_bias is not None:
                            attn.q_proj.bias.data = original_q_bias
                        attn.v_proj.weight.data = original_v_weight
                        if original_v_bias is not None:
                            attn.v_proj.bias.data = original_v_bias
                        
                        # Note: Do NOT call .half() on LoRA layers when using --fp16 training
                        # LoRA parameters should remain FP32 for compatibility with GradScaler
                        # The base weights will be in the same dtype as the original model
                else:
                    raise NotImplementedError
        
        # Freeze non-LoRA parameters
        for n, p in model.named_parameters():
            if "lora" not in n:
                p.requires_grad = False
        
        # Log trainable parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        all_params = sum(p.numel() for p in model.parameters())
        trainable_percent = 100 * trainable_params / all_params if all_params > 0 else 0
        logger.info(f"LoRA trainable parameters: {trainable_params:,} / {all_params:,} ({trainable_percent:.4f}%)")