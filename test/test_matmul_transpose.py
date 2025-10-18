import time
import torch
from flash_muon_npu import matmul_transpose

# 确保使用 NPU
device = "npu"
g = torch.rand(2048, 2048, dtype=torch.bfloat16).to(device)

# Warm-up（避免首次运行包含编译/初始化开销）


torch.npu.synchronize()  # 确保 NPU 完成所有操作

# -------------------------
# 测速：自定义算子
# -------------------------
_ = matmul_transpose(g)
torch.npu.synchronize()
start = time.perf_counter()
h = matmul_transpose(g)
torch.npu.synchronize()
custom_time = time.perf_counter() - start

# -------------------------
# 测速：PyTorch 原生 matmul
# -------------------------
_ = g @ g.T
torch.npu.synchronize()
start = time.perf_counter()
h1 = g @ g.T
torch.npu.synchronize()
native_time = time.perf_counter() - start

# 打印结果
print("Input tensor (first 3x3):")
print(g[:3, :3])
print("\nCustom output (first 3x3):")
print(h[:3, :3])
print("\nNative output (first 3x3):")
print(h1[:3, :3])

# 正确性验证
if torch.allclose(h, h1, atol=1e-2, rtol=1e-3):
    print("\n RIGHT: Results are approximately equal.")
else:
    print("\n ERR:Results differ significantly!")

# 性能对比
print(f"\n Performance:")
print(f"Custom matmul_transpose: {custom_time * 1000:.3f} ms")
print(f"Native (g @ g.T):        {native_time * 1000:.3f} ms")
print(f"Speedup:                 {native_time / custom_time:.2f}x")
