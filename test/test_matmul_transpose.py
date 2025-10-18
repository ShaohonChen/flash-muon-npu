import time
import torch
from flash_muon_npu import matmul_transpose

# 确保使用 NPU
device = "npu"
g = torch.rand(1024, 1024, dtype=torch.bfloat16).to(device)


torch.npu.synchronize()  # 确保 NPU 完成所有操作

# -------------------------
# 测速：自定义算子
# -------------------------
_ = matmul_transpose(g)  # Warm-up（避免首次运行包含编译/初始化开销）
torch.npu.synchronize()
start = time.perf_counter()
h = matmul_transpose(g)
torch.npu.synchronize()
custom_time = time.perf_counter() - start

# -------------------------
# 测速：PyTorch 原生 matmul
# -------------------------
_ = g @ g.T
torch.npu.synchronize()  # Warm-up（避免首次运行包含编译/初始化开销）
start = time.perf_counter()
h1 = g @ g.T
torch.npu.synchronize()
native_time = time.perf_counter() - start


# 打印结果
print("Input tensor (last 3x3):")
print(g[-3:, -3:])
print("\nCustom output (last 3x3):")
print(h[-3:, -3:])
print("\nNative output (last 3x3):")
print(h1[-3:, -3:])

# 正确性验证
# Move to CPU for comparison (optional, but safer for .abs() etc.)
h_cpu = h.cpu().float()
h1_cpu = h1.cpu().float()

abs_diff = (h_cpu - h1_cpu).abs()
max_abs_diff = abs_diff.max().item()
# Avoid division by zero in relative error
rel_diff = abs_diff / (h1_cpu.abs() + 1e-8)
max_rel_diff = rel_diff.max().item()

print(f"\n Acc:")
print(f"Max absolute difference: {max_abs_diff:.2e}")
print(f"Max relative difference: {max_rel_diff:.2e}")

# 性能对比
print(f"\n Performance:")
print(f"Custom matmul_transpose: {custom_time * 1000:.3f} ms")
print(f"Native (g @ g.T):        {native_time * 1000:.3f} ms")
print(f"Speedup:                 {native_time / custom_time:.2f}x")
