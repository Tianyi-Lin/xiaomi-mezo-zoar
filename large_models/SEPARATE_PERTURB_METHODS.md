# 分离种子设置方法

## 问题描述

ZoAR 不收敛的根本原因是 `zo_perturb_parameters` 方法中种子设置的位置不正确：

- **MeZO**: 需要种子在循环**外部**设置（所有参数使用不同的随机噪声）
- **ZoAR**: 需要种子在循环**内部**设置（所有参数使用相同的随机噪声）

## 解决方案

创建两个独立的参数扰动方法：

### 1. `zo_perturb_parameters` (MeZO专用)

```python
def zo_perturb_parameters(self, random_seed=None, scaling_factor=1):
    """
    Vanilla MeZO: Perturb the parameters with random vector z.
    Seed is set OUTSIDE the loop (original MeZO implementation).
    """
    # 种子在循环外设置 - MeZO的正确方式
    torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
    
    for name, param in self.named_parameters_to_optim:
        z = torch.normal(mean=0, std=1, size=param.data.size(), device=param.data.device, dtype=param.data.dtype)
        param.data = param.data + scaling_factor * z * self.args.zo_eps
```

### 2. `zoar_perturb_parameters` (ZoAR专用)

```python
def zoar_perturb_parameters(self, random_seed=None, scaling_factor=1):
    """
    ZoAR: Perturb the parameters with random vector z.
    Seed is set INSIDE the loop (each parameter gets the same noise).
    """
    for name, param in self.named_parameters_to_optim:
        # 种子在循环内设置 - ZoAR的正确方式
        torch.manual_seed(random_seed if random_seed is not None else self.zo_random_seed)
        z = torch.normal(mean=0, std=1, size=param.size(), device=param.device, dtype=param.dtype)
        param.add_(scaling_factor * z * self.args.zo_eps)
```

## 调用修改

### MeZO (`zo_step`)
```python
# 使用 zo_perturb_parameters
self.zo_perturb_parameters(scaling_factor=1)
loss1 = self.zo_forward(model, inputs)
self.zo_perturb_parameters(scaling_factor=-2)
loss2 = self.zo_forward(model, inputs)
self.zo_perturb_parameters(scaling_factor=1)
```

### ZoAR (`zoar_step`)
```python
# 使用 zoar_perturb_parameters
self.zoar_perturb_parameters(random_seed=seed, scaling_factor=1)
reward_p = self.zo_forward(model, inputs)
self.zoar_perturb_parameters(random_seed=seed, scaling_factor=-2)
reward_m = self.zo_forward(model, inputs)
self.zoar_perturb_parameters(random_seed=seed, scaling_factor=1)
```

## 关键区别

| 特性 | MeZO | ZoAR |
|------|------|------|
| 种子位置 | 循环外 | 循环内 |
| 参数访问 | `param.data` | `param` |
| 更新方式 | 直接赋值 | `param.add_()` |
| 噪声特性 | 每个参数不同噪声 | 每个参数相同噪声 |

## 为什么这样设计

### MeZO的需求
- 每个参数需要**不同**的随机噪声
- 种子设置一次，随机数生成器产生连续的不同值
- 这样可以正确估计梯度

### ZoAR的需求  
- 每个参数需要**相同**的随机噪声
- 每个参数都重新设置相同种子，生成相同的随机值
- 这样可以在 `zo_update` 中重现相同的噪声进行梯度累积

## 验证

修复后：
1. **MeZO**: 使用原始实现，收敛性能恢复
2. **ZoAR**: 使用正确的种子设置，收敛性能恢复

两个算法现在都应该正确工作。
