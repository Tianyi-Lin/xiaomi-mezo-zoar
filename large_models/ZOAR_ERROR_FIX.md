# ZoAR 错误修复说明

## 问题描述

运行 ZoAR 时出现错误：
```
RuntimeError: The size of tensor a (2) must match the size of tensor b (2048) at non-singleton dimension 1
```

错误发生在 `zo_update` 方法的第1079行：
```python
param.data = param.data - self._get_learning_rate() * (self.projected_grad * z + args.weight_decay * param.data)
```

## 根本原因

在之前的修复中，我将 `zo_update` 方法简化为只支持原始 MeZO 的标量 `projected_grad`，但是：

1. **MeZO**: `projected_grad` 是一个标量（float）
2. **ZoAR**: `projected_grad` 是一个张量（tensor），包含多个历史梯度值

当 ZoAR 调用 `zo_update` 时，张量 `projected_grad` 与参数张量 `z` 的维度不匹配，导致广播错误。

## 修复方案

修改 `zo_update` 方法以支持两种模式：

### 1. 检测 `projected_grad` 类型

```python
if isinstance(self.projected_grad, (int, float)):
    # Vanilla MeZO: 使用原始简单实现
else:
    # ZoAR: 使用复杂的 Adam/RadAZO 实现
```

### 2. MeZO 模式（标量 projected_grad）

```python
# 原始 MeZO 实现
torch.manual_seed(self.zo_random_seed)     
for name, param in self.named_parameters_to_optim:
    z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
    if "bias" not in name and "layer_norm" not in name and "layernorm" not in name:
        param.data = param.data - self._get_learning_rate() * (self.projected_grad * z + args.weight_decay * param.data)
    else:
        param.data = param.data - self._get_learning_rate() * (self.projected_grad * z)
```

### 3. ZoAR 模式（张量 projected_grad）

```python
# ZoAR 实现：支持 Adam/RadAZO 优化器
for name, param in self.named_parameters_to_optim:
    grad = torch.zeros_like(param)
    for seed, pgrad in zip(self.projected_seeds, self.projected_grad):
        torch.manual_seed(seed)
        z = torch.normal(mean=0, std=1, size=param.size(), device=param.device, dtype=param.dtype)
        grad += pgrad * z  # pgrad 是张量中的一个元素（标量）
    grad /= len(self.projected_seeds)
    # ... Adam/SGD 更新逻辑 ...
```

## 关键区别

| 特性 | MeZO | ZoAR |
|------|------|------|
| `projected_grad` 类型 | 标量 (float) | 张量 (tensor) |
| `projected_seeds` | 不使用 | 列表，包含多个种子 |
| 优化器 | 简单SGD | Adam/RadAZO/SGD |
| 梯度计算 | 单次采样 | 多次采样累积 |
| 内存优化 | 无 | 显式 `del` 和 `empty_cache()` |

## 修复后的行为

### 运行 MeZO
```bash
TASK=SST2 bash mezo.sh
```
- 使用原始简单的 MeZO 实现
- `projected_grad` 是标量
- 直接 SGD 更新

### 运行 ZoAR
```bash
TASK=SST2 bash zoar.sh
```
- 使用复杂的 ZoAR 实现
- `projected_grad` 是张量
- 支持 Adam/RadAZO 优化器
- 包含内存优化

## 验证

修复后，两种算法都应该正常工作：
1. **MeZO**: 保持原始性能和收敛行为
2. **ZoAR**: 支持多历史记录和高级优化器

错误 `RuntimeError: The size of tensor a (2) must match the size of tensor b (2048)` 应该被完全解决。
