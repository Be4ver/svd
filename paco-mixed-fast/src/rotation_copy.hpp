#pragma once
#include "kernel_operator.h"

namespace blocked_jacobi {
// Rotation workspaces use 32 FP32 elements or a multiple of 64, at most
// 8192 elements. Copy's mask is per repeat; it has no count-only overload.
// Every call has disjoint accessed source/destination elements. In-place
// row shifts still go through the existing tile scratch, never a memmove.
__aicore__ inline void CopyRotationBuffer(AscendC::LocalTensor<float> dst,
    AscendC::LocalTensor<float> src, int32_t count)
{
    AscendC::Copy(dst, src, static_cast<uint64_t>(count < 64 ? count : 64),
        static_cast<uint8_t>((count + 63) / 64), {1, 1, 8, 8});
}

__aicore__ inline void CopyRotationBufferHalf(AscendC::LocalTensor<half> dst,
    AscendC::LocalTensor<half> src, int32_t count)
{
    const int32_t full = count / 128;
    if (full > 0)
        AscendC::Copy(dst, src, uint64_t(128), static_cast<uint8_t>(full), {1, 1, 8, 8});
    const int32_t tail = count - full * 128;
    if (tail > 0)
        AscendC::Copy(dst[full * 128], src[full * 128], static_cast<uint64_t>(tail), 1, {1, 1, 8, 8});
}

// Transpose d x d row-major half matrix src -> dst (disjoint) using hardware
// 16x16 vnchwconv (TransDataTo5HD<half>). d must be in {32, 64, 128}.
// permMode: 0 = plain transpose (src^T)
//           1 = crossOnly fused row-shift transpose ((P_cross * src)^T)
//           2 = full Jacobi fused row-permutation transpose ((P_full * src)^T)
__aicore__ inline void TransposeHalfMatrix(AscendC::LocalTensor<half> dst,
    AscendC::LocalTensor<half> src, int32_t d, int32_t permMode)
{
    const int32_t blocks = d / 16;
    const int32_t halfRows = d / 2;
    const int32_t maskQ = halfRows - 1;
    const AscendC::TransDataTo5HDParams params(false, false, static_cast<uint8_t>(blocks),
        static_cast<uint16_t>(16 * blocks), 1);
    uint64_t srcList[16];
    uint64_t dstList[16];
    const uint64_t srcBase = src.GetPhyAddr();
    const uint64_t dstBase = dst.GetPhyAddr();
    const uint64_t rowBytes = static_cast<uint64_t>(d) * sizeof(half);
    for (int32_t sr = 0; sr < d; sr += 16) {
        if (permMode == 0 || (permMode == 1 && sr < halfRows)) {
            for (int32_t r = 0; r < 16; ++r)
                srcList[r] = srcBase + static_cast<uint64_t>(sr + r) * rowBytes;
        } else if (permMode == 1) {
            for (int32_t r = 0; r < 16; ++r) {
                const int32_t oldRow = halfRows + ((sr - halfRows + r + 1) & maskQ);
                srcList[r] = srcBase + static_cast<uint64_t>(oldRow) * rowBytes;
            }
        } else {
            for (int32_t r = 0; r < 16; ++r) {
                const int32_t nr = sr + r;
                int32_t oldRow;
                if (nr == 0) oldRow = 0;
                else if (nr == 1) oldRow = halfRows;
                else if (nr < halfRows) oldRow = nr - 1;
                else if (nr < d - 1) oldRow = nr + 1;
                else oldRow = halfRows - 1;
                srcList[r] = srcBase + static_cast<uint64_t>(oldRow) * rowBytes;
            }
        }
        for (int32_t c = 0; c < 16; ++c)
            dstList[c] = dstBase + static_cast<uint64_t>(c) * rowBytes +
                         static_cast<uint64_t>(sr) * sizeof(half);
        AscendC::TransDataTo5HD<half>(dstList, srcList, params);
    }
}

// Permute rows of d x d half matrix from disjoint src into dst.
__aicore__ inline void PermuteHalfRowsToDst(AscendC::LocalTensor<half> dst,
    AscendC::LocalTensor<half> src, int32_t d, bool crossOnly)
{
    const int32_t dd = d * d;
    const int32_t halfElems = dd / 2;
    if (crossOnly) {
        CopyRotationBufferHalf(dst, src, halfElems);
        CopyRotationBufferHalf(dst[halfElems], src[halfElems + d], halfElems - d);
        CopyRotationBufferHalf(dst[dd - d], src[halfElems], d);
        return;
    }
    CopyRotationBufferHalf(dst, src, d);
    CopyRotationBufferHalf(dst[d], src[halfElems], d);
    CopyRotationBufferHalf(dst[2 * d], src[d], halfElems - 2 * d);
    CopyRotationBufferHalf(dst[halfElems], src[halfElems + d], halfElems - d);
    CopyRotationBufferHalf(dst[dd - d], src[halfElems - d], d);
}

// Rotate rows [0..d/2) paired with [d/2..d) of src into disjoint dst using FMA (Mul + MulAddDst).
__aicore__ inline void RotateHalfRowsToDst(AscendC::LocalTensor<half> dst,
    AscendC::LocalTensor<half> src, AscendC::LocalTensor<half> cosH,
    AscendC::LocalTensor<half> sinH, AscendC::LocalTensor<half> negSinH, int32_t d)
{
    const int32_t pairs = d / 2;
    const int32_t halfElems = pairs * d;
    const auto rowBlocks = static_cast<uint8_t>(d / 16);
    const AscendC::BinaryRepeatParams br{1, 1, 0, rowBlocks, rowBlocks, 1};
    auto p = src, q = src[halfElems];
    auto dp = dst, dq = dst[halfElems];
    AscendC::Mul(dp, p, cosH, static_cast<uint64_t>(d), static_cast<uint8_t>(pairs), br);
    AscendC::MulAddDst(dp, q, negSinH, static_cast<uint64_t>(d), static_cast<uint8_t>(pairs), br);
    AscendC::Mul(dq, p, sinH, static_cast<uint64_t>(d), static_cast<uint8_t>(pairs), br);
    AscendC::MulAddDst(dq, q, cosH, static_cast<uint64_t>(d), static_cast<uint8_t>(pairs), br);
}

// In-place FMA row rotation of two disjoint segments p[0..rows) and q[0..rows) using scratch tmp1/tmp2.
__aicore__ inline void RotateHalfRowSegmentInPlace(AscendC::LocalTensor<half> p,
    AscendC::LocalTensor<half> q, AscendC::LocalTensor<half> c,
    AscendC::LocalTensor<half> s, AscendC::LocalTensor<half> ns,
    AscendC::LocalTensor<half> tmp1, AscendC::LocalTensor<half> tmp2,
    int32_t d, int32_t rows)
{
    const auto rowBlocks = static_cast<uint8_t>(d / 16);
    const AscendC::BinaryRepeatParams br{1, 1, 0, rowBlocks, rowBlocks, 1};
    const int32_t elems = rows * d;
    AscendC::Mul(tmp1, p, c, static_cast<uint64_t>(d), static_cast<uint8_t>(rows), br);
    AscendC::MulAddDst(tmp1, q, ns, static_cast<uint64_t>(d), static_cast<uint8_t>(rows), br);
    AscendC::Mul(tmp2, p, s, static_cast<uint64_t>(d), static_cast<uint8_t>(rows), br);
    AscendC::MulAddDst(tmp2, q, c, static_cast<uint64_t>(d), static_cast<uint8_t>(rows), br);
    CopyRotationBufferHalf(p, tmp1, elems);
    CopyRotationBufferHalf(q, tmp2, elems);
}
}
