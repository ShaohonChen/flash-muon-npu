import torch
import torch_npu
from torch import Tensor
import flash_muon_npu
import time


def baseline_newtonschulz(G: Tensor, steps: int = 5) -> Tensor:
    """
    adapted from https://github.com/KellerJordan/Muon/blob/master/muon.py
    Arguments:
        G: The gradient or momentum matrix to be orthogonalized.
        steps: Number of Newton-Schulz iterations.
    """
    assert len(G.shape) == 2  # for CANN
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    # Perform the NS iterations
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X


# -------------------------------
# Setup
# -------------------------------
torch.npu.set_device(0)  # 如果有多个 NPU，选择设备 0
g = torch.rand(1024, 512, dtype=torch.bfloat16).to("npu")

# -------------------------------
# Timing & Accuracy
# -------------------------------
N_RUNS = 5

# Time fast_newtonschulz
_ = flash_muon_npu.fast_newtonschulz(g)  # Warm-up
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(N_RUNS):
    g1 = flash_muon_npu.fast_newtonschulz(g)
torch.npu.synchronize()
t1 = time.perf_counter()
time_fast = (t1 - t0) / N_RUNS

# Time baseline_newtonschulz
_ = baseline_newtonschulz(g)  # Warm-up
torch.npu.synchronize()
t0 = time.perf_counter()
for _ in range(N_RUNS):
    g2 = baseline_newtonschulz(g)
torch.npu.synchronize()
t2 = time.perf_counter()
time_baseline = (t2 - t0) / N_RUNS

# Move to CPU for comparison (optional, but safer for .abs() etc.)
g1_cpu = g1.cpu().float()
g2_cpu = g2.cpu().float()

abs_diff = (g1_cpu - g2_cpu).abs()
max_abs_diff = abs_diff.max().item()

# Avoid division by zero in relative error
rel_diff = abs_diff / (g2_cpu.abs() + 1e-8)
max_rel_diff = rel_diff.max().item()

# -------------------------------
# Print Results
# -------------------------------
print(f"\n Acc:")
print(f"Max absolute difference: {max_abs_diff:.2e}")
print(f"Max relative difference: {max_rel_diff:.2e}")
print(f"\n Performance:")
print(f"fast_newtonschulz time:   {time_fast * 1000:.3f} ms")
print(f"baseline_newtonschulz time: {time_baseline * 1000:.3f} ms")
print(f"Speedup: {time_baseline / time_fast:.2f}x")
