# LoRA 在 run.py 中的使用说明

## LoRA 应用位置总览

LoRA 在 `run.py` 中主要在 **模型加载阶段** 应用，具体位置如下：

```
run.py
├── 参数定义 (第95-98行)
│   └── OurArguments 类中定义 LoRA 相关参数
│
└── 模型加载 (第216-218行)
    └── Framework.load_model() 方法中应用 LoRA
        └── 在模型加载后、返回前执行
```

## 详细位置说明

### 1. 参数定义位置

```python:95:98:large_models/run.py
# LoRA
lora: bool = False # whether to use LoRA
lora_alpha: int = 16 # alpha in LoRA
lora_r: int = 8 # r in LoRA
```

**位置**：`OurArguments` 类中（第95-98行）

**作用**：
- `lora`: 是否启用 LoRA（布尔值）
- `lora_alpha`: LoRA 的缩放系数（默认16）
- `lora_r`: LoRA 的秩（rank，默认8）

### 2. LoRA 应用位置

```python:212:218:large_models/run.py
# Prefix tuning/LoRA
if self.args.prefix_tuning:
    from prefix import PrefixTuning
    PrefixTuning(model, num_prefix=self.args.num_prefix, reparam=not self.args.no_reparam, float16=self.args.load_float16, init_by_real_act=self.args.prefix_init_by_real_act)
if self.args.lora:
    from lora import LoRA
    LoRA(model, r=self.args.lora_r, alpha=self.args.lora_alpha, float16=self.args.load_float16)
```

**位置**：`Framework.load_model()` 方法中（第216-218行）

**执行时机**：
1. ✅ 模型已加载到内存
2. ✅ Tokenizer 已加载
3. ✅ 模型配置已设置
4. ❌ 训练尚未开始

**执行顺序**：
```
模型加载 → Tokenizer加载 → Prefix/LoRA应用 → Head Tuning设置 → 返回模型
```

## LoRA 具体应用到哪些部分？

### 应用到的模块

根据 `lora.py` 的实现，LoRA 被应用到：

#### 1. **注意力层（Attention Layers）**

对于 OPT 模型，LoRA 应用到每一层的注意力模块中的：

- **`q_proj`** (Query 投影层)
- **`v_proj`** (Value 投影层)

**注意**：只应用到 `q_proj` 和 `v_proj`，**不**应用到：
- `k_proj` (Key 投影层)
- `out_proj` (输出投影层)

#### 2. 具体层数

对于 OPT 模型，LoRA 会应用到**所有 Transformer 层**的注意力模块：

```
decoder.layers.0.attn.q_proj  ← LoRA 应用
decoder.layers.0.attn.v_proj  ← LoRA 应用
decoder.layers.1.attn.q_proj  ← LoRA 应用
decoder.layers.1.attn.v_proj  ← LoRA 应用
...
decoder.layers.23.attn.q_proj ← LoRA 应用（对于OPT-1.3B，24层）
decoder.layers.23.attn.v_proj ← LoRA 应用
```

### LoRA 的工作原理

#### 原始线性层
```
y = x @ W + b
```

#### 应用 LoRA 后
```
y = x @ W + b + x @ (A @ B) * scaling
```

其中：
- `W`: 原始权重矩阵（冻结，不训练）
- `A`: LoRA 矩阵 A，形状 `[r, in_features]`
- `B`: LoRA 矩阵 B，形状 `[out_features, r]`
- `scaling = lora_alpha / r`

**参数数量对比**：
- 原始：`in_features × out_features` 参数
- LoRA：`r × in_features + out_features × r = r × (in_features + out_features)` 参数

**示例**（OPT-1.3B, hidden_size=2048, r=8）：
- 原始 `q_proj`：2048 × 2048 = 4,194,304 参数
- LoRA `q_proj`：8 × (2048 + 2048) = 32,768 参数
- **减少约 99.2%** 的可训练参数！

### 参数冻结

应用 LoRA 后，代码会冻结所有非 LoRA 参数：

```python:144:147:large_models/lora.py
# Freeze non-LoRA parameters
for n, p in model.named_parameters():
    if "lora" not in n:
        p.requires_grad = False
```

这意味着：
- ✅ **可训练**：所有 `lora_A` 和 `lora_B` 参数
- ❌ **冻结**：所有原始模型参数（W, b等）

## 代码执行流程

### 完整的模型加载流程

```python
def load_model(self):
    # 1. 加载模型配置和权重
    config = AutoConfig.from_pretrained(self.args.model_name)
    model = AutoModelForCausalLM.from_pretrained(...)
    
    # 2. 加载 Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(...)
    
    # 3. 【LoRA 应用位置】← 这里！
    if self.args.lora:
        from lora import LoRA
        LoRA(model, r=self.args.lora_r, alpha=self.args.lora_alpha, ...)
        # 这会：
        # - 找到所有注意力层
        # - 替换 q_proj 和 v_proj 为 LoRALinear
        # - 冻结所有非 LoRA 参数
    
    # 4. 其他设置（如 head_tuning）
    
    # 5. 返回模型和 tokenizer
    return model, tokenizer
```

### LoRA 应用详细过程

```python
# 在 lora.py 的 LoRA.__init__() 中

# 1. 遍历模型的所有模块
for key, _ in model.named_modules():
    # 2. 找到所有以 "attn" 结尾的模块（注意力层）
    if key[-len("attn"):] == "attn":
        # 例如: "decoder.layers.0.attn"
        
        # 3. 获取注意力模块
        _, _, attn = find_module(model, key)
        
        # 4. 保存原始权重
        original_q_weight = attn.q_proj.weight.data
        original_v_weight = attn.v_proj.weight.data
        
        # 5. 替换为 LoRALinear
        attn.q_proj = LoRALinear(..., r=r, lora_alpha=alpha)
        attn.v_proj = LoRALinear(..., r=r, lora_alpha=alpha)
        
        # 6. 恢复原始权重（但设置为不可训练）
        attn.q_proj.weight.data = original_q_weight
        attn.v_proj.weight.data = original_v_weight
        # weight.requires_grad = False (在 LoRALinear.__init__ 中设置)
```

## 如何启用 LoRA？

### 方法1：通过命令行参数

```bash
python run.py \
    --lora \
    --lora_r 8 \
    --lora_alpha 16 \
    ...
```

### 方法2：通过 mezo.sh 脚本

```bash
# 在 mezo.sh 中设置
MODE=lora
bash mezo.sh
```

这会在运行时添加 `--lora` 参数。

### 方法3：在代码中直接设置

```python
args.lora = True
args.lora_r = 8
args.lora_alpha = 16
```

## LoRA 的影响

### 1. 显存占用

**减少**：
- ✅ 模型参数（因为大部分参数被冻结）
- ✅ 梯度显存（只计算 LoRA 参数的梯度）
- ✅ 优化器状态（只存储 LoRA 参数的优化器状态）

**不变**：
- ⚠️ 激活值显存（因为仍需要完整的前向传播）

### 2. 训练速度

- ✅ **更快**：因为可训练参数大幅减少
- ✅ **更省显存**：可以用更大的 batch size

### 3. 模型性能

- ✅ **通常接近全量微调**：LoRA 在大多数任务上表现良好
- ⚠️ **依赖超参数**：`r` 和 `alpha` 的选择很重要

## 总结

| 项目 | 说明 |
|------|------|
| **应用位置** | `Framework.load_model()` 方法，第216-218行 |
| **应用时机** | 模型加载后，训练开始前 |
| **应用模块** | 所有 Transformer 层的注意力模块 |
| **具体层** | `q_proj` 和 `v_proj`（Query 和 Value 投影层） |
| **参数数量** | 只训练 LoRA 参数（约原参数的 0.1-1%） |
| **其他参数** | 全部冻结（`requires_grad = False`） |

## 相关文件

- `run.py`: LoRA 的调用位置
- `lora.py`: LoRA 的具体实现
- `mezo.sh`: 可以通过 `MODE=lora` 启用 LoRA

