import torch
import flash_muon_npu


g = torch.rand(1024, 513, dtype=torch.bfloat16)

g = flash_muon_npu.fast_newtonschulz(g)

print(g)
