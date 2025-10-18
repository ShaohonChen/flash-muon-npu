#!/bin/bash

# 默认值
SOC_VERSION="Ascend910B2"
CANN_PATH="/usr/local/Ascend/ascend-toolkit/latest"

# 帮助信息
usage() {
    echo "Usage: $0 [OPTIONS]"
    echo "Options:"
    echo "  --soc VERSION          Set SOC version (default: $SOC_VERSION)"
    echo "  --cann PATH            Set ASCEND_CANN_PACKAGE_PATH (default: $CANN_PATH)"
    echo "  -h, --help             Show this help message"
}

# 解析命令行参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --soc)
            SOC_VERSION="$2"
            shift 2
            ;;
        --cann)
            CANN_PATH="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            usage
            exit 1
            ;;
    esac
done

# 检查 CANN 路径是否存在
if [ ! -d "$CANN_PATH" ]; then
    echo "Error: CANN path not found: $CANN_PATH"
    exit 1
fi

echo "Building with:"
echo "  SOC_VERSION = $SOC_VERSION"
echo "  ASCEND_CANN_PACKAGE_PATH = $CANN_PATH"

# 清理并构建
rm -rf build
cmake -S . -B build \
    -DSOC_VERSION="$SOC_VERSION" \
    -DASCEND_CANN_PACKAGE_PATH="$CANN_PATH"

cmake --build build -j

# 复制生成的 .so 文件（支持不同 Python 版本的命名）
SO_FILE=$(find build -name "_C.cpython-*.so" | head -n1)
if [ -z "$SO_FILE" ]; then
    echo "Error: _C.so not found in build directory!"
    exit 1
fi

cp "$SO_FILE" flash_muon_npu/_C.so
echo "Copied $SO_FILE to flash_muon_npu/_C.so"