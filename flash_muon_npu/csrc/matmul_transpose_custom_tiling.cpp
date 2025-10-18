#include <cassert>
#include <fstream>
#include <iostream>
#include <map>
#include <string>

#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
using namespace matmul_tiling;
using namespace std;

/**
 * @brief  Generate matmul tiling.
 * @param  socVersion: Platform socversion.
 * @param  tilingBuf data buffer.
 */
uint8_t *GenerateTiling(const char *socVersion, int X_dim0, int X_dim1)
{
    int32_t M = X_dim0;
    int32_t N = X_dim0;
    int32_t K = X_dim1;

    TPosition leftPosition = TPosition::GM;
    CubeFormat leftFormat = CubeFormat::ND;
    DataType leftDtype = DataType::DT_BFLOAT16;
    bool isTransA = false;

    TPosition rightPosition = TPosition::GM;
    CubeFormat rightFormat = CubeFormat::ND;
    DataType rightDtype = DataType::DT_BFLOAT16;
    bool isTransB = true;

    TPosition resultPosition = TPosition::GM;
    CubeFormat resultFormat = CubeFormat::ND;
    DataType resultDtype = DataType::DT_BFLOAT16;

    bool isBias = false;

    constexpr int32_t SINGLECORE_M = 512;
    constexpr int32_t SINGLECORE_N = 512;

    optiling::TCubeTiling tilingData;
    auto ascendcPlatform = platform_ascendc::PlatformAscendCManager::GetInstance(socVersion);
    MultiCoreMatmulTiling tilingApi(*ascendcPlatform);

    tilingApi.SetDim(ascendcPlatform->GetCoreNumAiv()); // Set the number of cores that participate in multi-core computaion is 48.
    tilingApi.SetAType(leftPosition, leftFormat, leftDtype, isTransA);
    tilingApi.SetBType(rightPosition, rightFormat, rightDtype, isTransB);
    tilingApi.SetCType(resultPosition, resultFormat, resultDtype);

    tilingApi.SetOrgShape(M, N, K);
    tilingApi.SetShape(M, N, K);

    tilingApi.SetBias(isBias);
    tilingApi.SetBufferSpace(-1, -1, -1);

    int64_t res = tilingApi.GetTiling(tilingData); // Get matmul tiling data.
    if (res == -1)
    {
        std::cerr << "Error: Failed to generate tiling for matmul_transpose_custom op. " << std::endl;
        std::abort();
    }

    uint32_t tcubeTilingSize = tilingData.GetDataSize();
    uint8_t *tilingBuf = (uint8_t *)malloc(tcubeTilingSize);
    tilingData.SaveToBuffer(tilingBuf, tcubeTilingSize);
    return tilingBuf;
}
