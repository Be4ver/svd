#pragma once
#include "kernel_operator.h"

namespace batched_gesvdj
{
using namespace AscendC;

// Adjacent row rotations for a single QR wave. All lanes own distinct
// rows. Compute the new upper row in scratch before overwriting the lower.
__aicore__ inline void ApplyQrWave(LocalTensor<float> top, LocalTensor<float> bottom, LocalTensor<float> temp,
                                   LocalTensor<float> coeff, int rows, int length)
{
    uint8_t step = length / 8;
    const BinaryRepeatParams pack{1, 1, 0, step, step, 1};
    auto cs = coeff, sn = coeff[1024], neg = coeff[2048];
    Mul(temp, top, cs, uint64_t(length), rows, pack);
    MulAddDst(temp, bottom, sn, uint64_t(length), rows, pack);
    Mul(bottom, bottom, cs, uint64_t(length), rows, pack);
    MulAddDst(bottom, top, neg, uint64_t(length), rows, pack);
    Copy(top, temp, uint64_t(length), rows, {1, 1, step, step});
}

// Compact [row, matrix, column] B and optional Q stay in this AIV's UB.
// Wave t annihilates (N-1-t+2*j,j) for j in [max(0,t-N+2),t/2].
// Both rows are final for all preceding columns before the wave starts.
template <int N>
__aicore__ inline void SquareQr(LocalTensor<float> b, LocalTensor<float> temp, LocalTensor<float> coeff,
                                LocalTensor<float> params, LocalTensor<uint8_t> mask, int count,
                                bool computeQ, LocalTensor<float> ub, LocalTensor<float> uq, TEventID event)
{
    auto offsets = params[1280].ReinterpretCast<int32_t>();

    auto x = params, y = params[128], radius = params[256], one = params[384];
    auto cs = params[512], sn = params[640], neg = params[768];
    Duplicate(one, 1.0f, 128);
    Duplicate(x, 0.0f, 384);
    Duplicate(cs, 0.0f, 256);
    // Pack even and odd rows separately. Each lane carries [B | Q] or just B.
    // The original compact B area becomes temporary storage once packed.
    int length = computeQ ? 2 * N : N;
    uint8_t step = length / 8;
    uint8_t dstStep = count * step, srcStep = count * N / 4;
    int halfSize = N / 2 * count * length;
    for (int side = 0; side < 2; ++side) {
        for (int k = 0; k < count; ++k) {
            auto dest = b[side * halfSize + k * length];
            int source = (side * count + k) * N;
            Copy(dest, ub[source], uint64_t(N), N / 2, {1, 1, dstStep, srcStep});
            if (computeQ) Copy(dest[N], uq[source], uint64_t(N), N / 2, {1, 1, dstStep, srcStep});
        }
    }
    for (int i = 0; i < N / 2 * count; ++i)
        offsets.SetValue(i, (i * length + i / count) * 4);
    // The local vector gathers consume this AIV's scalar offset writes.
    SetFlag<HardEvent::S_V>(event);
    WaitFlag<HardEvent::S_V>(event);
    for (int t = 0; t < 2 * N - 3; ++t) {
        int first = t < N - 2 ? 0 : t - N + 2;
        int row = N - 2 - t + 2 * first;
        int start = (t % 2) * halfSize + (row / 2) * count * length;
        int lower = (1 - t % 2) * halfSize + ((row + 1) / 2) * count * length;
        int rows = (t / 2 + 1 - first) * count;
        int size = rows;
        uint8_t repeats = (rows + 63) / 64;
        const UnaryRepeatParams un{1, 1, 8, 8};
        const BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};

        Gather(x, b[start], offsets.ReinterpretCast<uint32_t>(), first * 4, rows);
        Gather(y, b[lower], offsets.ReinterpretCast<uint32_t>(), first * 4, rows);
        Muls(x, x, 0x1p40f, size);
        Muls(y, y, 0x1p40f, size);
        Mul(radius, x, x, size);
        MulAddDst(radius, y, y, size);
        Sqrt(radius, radius, size);
        // On C220 the count overload compares only complete 64-float repeats.
        // Use explicit repeats even for a single pivot. Only rows live entries
        // are applied. Zero or tiny pivots use the identity.
        CompareScalar(mask, radius, 1e-17f, CMPMODE::GT, uint64_t(64), repeats, un);
        Maxs(radius, radius, 1e-17f, size);
        Div(radius, one, radius, size);
        Mul(cs, x, radius, size);
        Mul(sn, y, radius, size);
        Select(cs, mask, cs, one, SELMODE::VSEL_TENSOR_TENSOR_MODE, uint64_t(64), repeats, bin);
        Select(sn, mask, sn, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, uint64_t(64), repeats, bin);
        Muls(neg, sn, -1.0f, size);
        Brcb(coeff, cs, (rows + 7) / 8, {1, 8});
        Brcb(coeff[1024], sn, (rows + 7) / 8, {1, 8});
        Brcb(coeff[2048], neg, (rows + 7) / 8, {1, 8});
        ApplyQrWave(b[start], b[lower], temp, coeff, rows, length);
    }
}
} // namespace batched_gesvdj
