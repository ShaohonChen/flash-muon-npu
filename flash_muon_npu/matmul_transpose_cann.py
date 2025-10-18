from torch import Tensor
from . import _C


def matmul_transpose(x: Tensor):
    if x.dim() != 2:
        raise ValueError(
            f"matmul_transpose expects a 2D tensor, but got input with shape {x.shape} (ndim={x.dim()})."
        )

    if x.device.type != "npu":
        raise RuntimeError(
            f"matmul_transpose requires input tensor to be on NPU, but got device '{x.device}'."
        )

    return _C.run_matmul_transpose(x)
