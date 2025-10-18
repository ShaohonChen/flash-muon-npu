/**
 * @file pybind11.cpp
 *
 * Copyright (C) 2024. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
 */
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include "acl/acl.h"
#include "kernel_tiling/kernel_tiling.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "tiling/platform/platform_ascendc.h"

#include "aclrtlaunch_matmul_transpose_custom.h" // Ascend C编译后自动生成

extern uint8_t *GenerateTiling(const char *socVersion, int X_dim0, int X_dim1);

at::Tensor run_matmul_transpose(const at::Tensor &x)
{
    auto acl_stream = c10_npu::getCurrentNPUStream().stream(false);
    auto output =
        at::empty({x.sizes()[0], x.sizes()[0]}, at::TensorOptions().dtype(x.dtype()).device(x.options().device()));

    auto ascendc_platform = platform_ascendc::PlatformAscendCManager::GetInstance();
    size_t user_workspace_size = 0;
    size_t system_workspace_size = static_cast<size_t>(ascendc_platform->GetLibApiWorkSpaceSize());
    size_t workspace_size = user_workspace_size + system_workspace_size;
    auto workspace_tensor =
        at::empty({(long int)workspace_size}, at::TensorOptions().dtype(at::kByte).device(x.options().device()));

    const char *socVersion = SOC_VERSION;
    size_t tilingFileSize = sizeof(TCubeTiling);
    uint8_t *tilingHost;
    uint8_t *tilingDevice;

    aclrtMallocHost((void **)(&tilingHost), tilingFileSize);
    aclrtMalloc((void **)&tilingDevice, tilingFileSize, ACL_MEM_MALLOC_HUGE_FIRST);
    aclrtMemcpy(tilingHost, tilingFileSize, GenerateTiling(socVersion, x.sizes()[0], x.sizes()[1]), tilingFileSize, ACL_MEMCPY_HOST_TO_HOST);
    aclrtMemcpy(tilingDevice, tilingFileSize, tilingHost, tilingFileSize, ACL_MEMCPY_HOST_TO_DEVICE);

    uint32_t blockDim = 1;
    ACLRT_LAUNCH_KERNEL(matmul_transpose_custom)
    (blockDim, acl_stream, const_cast<void *>(x.storage().data()), const_cast<void *>(x.storage().data()), const_cast<void *>(output.storage().data()),
     const_cast<void *>(workspace_tensor.storage().data()), tilingDevice);
    return output;
}

PYBIND11_MODULE(_C, m)
{
    m.doc() = "_C pybind11 interfaces"; // optional module docstring
    m.def("run_matmul_transpose", &run_matmul_transpose, "");
}
