#pragma once
#include "kernel_operator.h"

namespace batched_gesvdj {
// [row=32][lane=8][column=32] -> [column][lane][row]. FP32 b32
// consumes sixteen eight-float blocks and emits eight pairs of blocks.
// The repeat walks the eight matrix lanes, at four 32-byte blocks per lane.
__aicore__ inline void TransposeOrder32Panels(AscendC::LocalTensor<float> dst,
    AscendC::LocalTensor<float> src)
{
    using namespace AscendC;
    uint64_t dstList[16], srcList[16];
    for (int32_t row = 0; row < 32; row += 16) {
        for (int32_t col = 0; col < 32; col += 8) {
            for (int32_t i = 0; i < 16; ++i)
                srcList[i] = (uint64_t)src[(row + i) * 256 + col].GetPhyAddr();
            for (int32_t i = 0; i < 8; ++i) {
                dstList[2 * i] = (uint64_t)dst[(col + i) * 256 + row].GetPhyAddr();
                dstList[2 * i + 1] = (uint64_t)dst[(col + i) * 256 + row + 8].GetPhyAddr();
            }
            TransDataTo5HD<float>(dstList, srcList, {false, false, 8, 4, 4});
        }
    }
}
}
