# ZoAR 不收敛问题修复

## 问题描述

使用 `zoar.sh` 训练时，loss 不下降不收敛，但在 `zoar/ZoAR-main` 下可以正常收敛。

## 根本原因

在 `trainer.py` 的 `zo_perturb_parameters` 方法中，`torch.manual_seed()` 的位置错误。

### 错误的实现（修复前）

```python
def zo_perturb_parameters(self, random_seed=None, scaling_factor=1):
    # Set the random seed to ensure that we sample the same z for perturbation/update
    torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)  # ❌ 在循环外！
    
    for name, param in self.named_parameters_to_optim:
        z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
        param.data = param.data + scaling_factor * z * self.args.zo_eps
```

### 正确的实现（修复后）

```python
def zo_perturb_parameters(self, random_seed=None, scaling_factor=1):
    # Set the random seed to ensure that we sample the same z for perturbation/update
    # CRITICAL: torch.manual_seed must be inside the loop for each parameter (from ZoAR-main)
    for name, param in self.named_parameters_to_optim:
        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)  # ✅ 在循环内！
        z = torch.normal(mean=0, std=1, size=param.size(), device=param.device, dtype=param.dtype)
        param.add_(scaling_factor * z * self.args.zo_eps)
```

## 为什么会导致不收敛

### 错误实现的问题

1. **种子只设置一次**：所有参数共享一个随机数生成器的序列
2. **每个参数得到不同的噪声**：
   - 第1个参数：使用序列中的第 1-N₁ 个随机数
   - 第2个参数：使用序列中的第 N₁+1 到 N₁+N₂ 个随机数
   - 以此类推...
3. **无法在 `zo_update` 中重现噪声**：
   - 在 `zoar_step` 中：参数1使用随机数序列的某个位置
   - 在 `zo_update` 中：由于循环顺序相同，参数1理论上可以重现
   - **但是**：如果参数列表顺序有任何变化，或者在不同步骤之间有任何不一致，噪声就会错位

### 正确实现的原理

1. **每个参数都重置相同的种子**：确保每个参数独立使用相同的起始种子
2. **每个参数都得到相同的噪声序列**：
   - 参数1：种子 S → 生成 z₁
   - 参数2：种子 S → 生成 z₁（与参数1相同的起始随机数）
   - 每个参数都从相同的起点开始，获得确定性的噪声
3. **在 `zo_update` 中可以精确重现**：
   - 使用相同的种子 S，每个参数都能生成完全相同的 z
   - 这对 ZoAR 的历史重用机制至关重要

## ZoAR 算法对种子管理的要求

ZoAR 算法维护一个历史记录 `rl_past`，存储多个 `(reward, seed)` 对：

```python
# zoar_step 中
self.rl_past.append([reward_p, seed])
self.rl_past.append([reward_m, seed])

# zo_update 中
for seed, pgrad in zip(self.projected_seeds, self.projected_grad):
    torch.manual_seed(seed)  # 重现历史中的噪声
    z = torch.normal(...)
    grad += pgrad * z
```

这要求：
- ✅ **每次使用相同的 seed，必须能生成完全相同的 z**
- ✅ **每个参数必须独立使用 seed，不能受其他参数的影响**

错误的实现破坏了这两个要求！

## 修复验证

修复后的代码已经与 `zoar/ZoAR-main/mezo/trainer.py` 中的实现完全一致：

### 对比验证

**ZoAR-main (第752-755行)：**
```python
for name, param in self.named_parameters_to_optim:
    torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
    z = torch.normal(mean=0, std=1, size=param.size(), device=param.device, dtype=param.dtype)
    param.add_(scaling_factor * z * self.args.zo_eps)
```

**large_models (修复后)：**
```python
for name, param in self.named_parameters_to_optim:
    torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
    z = torch.normal(mean=0, std=1, size=param.size(), device=param.device, dtype=param.dtype)
    param.add_(scaling_factor * z * self.args.zo_eps)
```

✅ **完全一致！**

## 影响范围

### 受影响的算法

- ✅ **vanilla MeZO**: 也会受影响，但影响较小（因为只使用单个种子）
- ❌ **ZoAR**: 严重受影响，完全无法收敛

### 不受影响的部分

- `zo_update` 方法（已经是正确的）
- `zoar_step` 方法（逻辑正确）
- 其他训练流程

## 测试建议

修复后，建议进行以下测试：

```bash
# 测试 vanilla MeZO（应该比修复前收敛更好）
TASK=SST2 STEPS=1000 bash mezo.sh

# 测试 ZoAR（应该能正常收敛）
TASK=SST2 STEPS=1000 bash zoar.sh
```

观察 loss 曲线是否正常下降。

## 经验教训

1. **种子管理很关键**：在随机优化算法中，种子的设置位置会显著影响结果
2. **严格对照参考实现**：集成算法时，必须逐行对比，不能做"优化"
3. **理解算法原理**：了解 ZoAR 为什么需要重现历史噪声，才能正确实现

## 修复日期

2025-11-09

