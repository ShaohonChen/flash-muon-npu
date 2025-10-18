# flash-muon-npu

使用Ascend C实现的muon算法，目前还没写完，属于慢速版...

> 笔者参考了Ascend C官方案例，然而由于水平有限、以及Ascend C官方案例大多数针对310设备，因此整体性能很低，只能用于学习参考

## 安装方法：

```bash
export SOC_VERSION=Ascend910B2  # NPU芯片名称
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/ascend-toolkit/latest # 安装目录
pip install --no-build-isolation .
```

## 使用方法：

使用Muon优化器代码如下（注意，比用@KellerJordan的实现慢70%，该项目主要用于学习Ascend C代码，未来笔者会尝试提速）：

```python
from flash_muon_npu import Muon

# Find ≥2D parameters in the body of the network -- these should be optimized by Muon
muon_params = [p for p in model.body.parameters() if p.ndim >= 2]
# Find everything else -- these should be optimized by AdamW
adamw_params = ([p for p in model.body.parameters() if p.ndim < 2]
              + [*model.head.parameters(), *model.embed.parameters()])
# Create the optimizer
optimizers = [Muon(muon_params, lr=0.02, momentum=0.95, rank=0, world_size=1),
              torch.optim.AdamW(adamw_params, lr=3e-4, betas=(0.90, 0.95), weight_decay=0.01)]
...

# in the training step
for opt in optimizers:
    opt.step()
```

## 测速结果：

**使用Ascend C实现的矩阵乘法，以1024x1024的矩阵自乘 X@X.T（Muon算法中牛顿迭代法的核心公式）测速结果**

在910B2运行`python test/test_matmul_transpose.py`，结果如下：

```text
 Acc:
Max absolute difference: 0.00e+00
Max relative difference: 0.00e+00

 Performance:
Custom matmul_transpose: 0.659 ms
Native (g @ g.T):        0.185 ms
Speedup:                 0.28x
```

> 属于反向优化了T_T

**使用Ascend C实现的newton-schulz迭代法与@KellerJordan的实现在step=5、910B2设备下的测速结果**

```text
 Acc:
Max absolute difference: 4.88e-03
Max relative difference: 1.71e+05
 Performance:
fast_newtonschulz time:   2.902 ms
baseline_newtonschulz time: 1.072 ms
Speedup: 0.37x
```

## 参考：


Muon实现参考了@KellerJordan和@nil0x9大神的项目：
- https://github.com/KellerJordan/Muon
- https://github.com/nil0x9/flash-muon

Ascend C进行矩乘的算法参考了Ascend官方案例，不过好像因为只是案例代码（且主要针对310实现），实际执行效率不高...
- https://gitee.com/ascend/samples/tree/v1.5-8.2.RC1/operator/ascendc/0_introduction/11_matmul_kernellaunch
