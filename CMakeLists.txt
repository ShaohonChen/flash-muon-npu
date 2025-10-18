cmake_minimum_required(VERSION 3.16)
project(Ascend_C)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ----------------------------
# 用户配置
# ----------------------------
set(SOC_VERSION "Ascend910B2" CACHE STRING "system on chip type")
set(ASCEND_CANN_PACKAGE_PATH "/usr/local/Ascend/ascend-toolkit/latest" CACHE PATH "ASCEND CANN package installation directory")
set(RUN_MODE "npu" CACHE STRING "run mode: npu")
set(CMAKE_BUILD_TYPE "Debug" CACHE STRING "Build type Release/Debug (default Debug)" FORCE)

# ----------------------------
# 查找 Ascend C CMake 模块
# ----------------------------
if(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake)
elseif(EXISTS ${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/samples/cmake)
    set(ASCENDC_CMAKE_DIR ${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/samples/cmake)
else()
    message(FATAL_ERROR "ascendc_kernel_cmake does not exist, please check whether the cann package is installed.")
endif()

include(${ASCENDC_CMAKE_DIR}/ascendc.cmake)

# ----------------------------
# 构建 Ascend C 内核库
# ----------------------------
ascendc_library(kernels STATIC
    flash_muon_npu/csrc/matmul_transpose_custom.cpp
)

ascendc_compile_definitions(kernels PRIVATE
    HAVE_WORKSPACE
    HAVE_TILING
)

# ----------------------------
# 集成 pybind11
# ----------------------------
add_compile_definitions(_GLIBCXX_USE_CXX11_ABI=0)
find_package(pybind11 REQUIRED)
find_package(Python COMPONENTS Interpreter Development REQUIRED)

# 获取 torch / torch_npu 路径
execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import torch; print(torch.__file__.replace('__init__.py', ''))"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_PATH
)
execute_process(
    COMMAND ${Python_EXECUTABLE} -c "import torch_npu; print(torch_npu.__file__.replace('__init__.py', ''))"
    OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE TORCH_NPU_PATH
)

message(STATUS "TORCH_PATH: ${TORCH_PATH}")
message(STATUS "TORCH_NPU_PATH: ${TORCH_NPU_PATH}")

# ----------------------------
# 构建 Python 扩展模块（命名为 _C，输出到 flash_muon_npu/）
# ----------------------------
pybind11_add_module(_C
    flash_muon_npu/csrc/pybind11.cpp
    flash_muon_npu/csrc/matmul_transpose_custom_tiling.cpp
)

target_compile_definitions(_C PRIVATE
    SOC_VERSION="${SOC_VERSION}"
)

# 链接
target_link_libraries(_C PRIVATE
    kernels
    torch_npu
    ascendcl
    tiling_api
    register
    platform
    ascendalog
    dl
)

# 包含目录
target_include_directories(_C PRIVATE
    ${TORCH_NPU_PATH}/include
    ${TORCH_PATH}/include
    ${TORCH_PATH}/include/torch/csrc/api/include
)

# 设置链接库
target_link_directories(_C PRIVATE
  ${TORCH_PATH}/lib
  ${TORCH_NPU_PATH}/lib
)

# # 将生成的 .so 文件输出到 flash_muon_npu 目录
# set_target_properties(_C PROPERTIES
#     LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/flash_muon_npu
#     PREFIX ""
# )