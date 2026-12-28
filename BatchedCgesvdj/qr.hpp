#pragma once
#include "kernel_operator.h"

namespace bcj {
using namespace AscendC;

// For pivot entries x and y, apply [conj(x) conj(y); -y x] / hypot(|x|,|y|)
// to the complete rows, including any appended H. Coefficients are already
// normalized. Each repeat owns a distinct row pair of one matrix.
__aicore__ inline void ApplyQrWave(LocalTensor<float> top, LocalTensor<float> bottom,
    LocalTensor<float> work, LocalTensor<float> coeff, int pitch, int plane, int rows, int length, int workRows)
{
    auto ar = top, ai = top[plane], br = bottom, bi = bottom[plane];
    auto ur = work, ui = work[workRows * length], vr = work[2 * workRows * length];
    const int stride = pitch * 8;
    auto xr = coeff, xi = coeff[stride], yr = coeff[2 * stride], yi = coeff[3 * stride];
    auto nxi = coeff[4 * stride], nyr = coeff[5 * stride], nyi = coeff[6 * stride];
    const uint8_t step = length / 8;
    const uint64_t mask = length;
    const BinaryRepeatParams rep{1, 1, 0, step, step, 1};
    Mul(ur, ar, xr, mask, rows, rep);
    Mul(ui, ai, xr, mask, rows, rep);
    Mul(vr, br, xr, mask, rows, rep);
    MulAddDst(ur, bi, yi, mask, rows, rep);
    MulAddDst(ui, bi, yr, mask, rows, rep);
    MulAddDst(vr, bi, nxi, mask, rows, rep);
    // All other outputs have consumed bi, so the last row can update in place.
    Mul(bi, bi, xr, mask, rows, rep);
    MulAddDst(ur, ai, xi, mask, rows, rep);
    MulAddDst(ui, ar, nxi, mask, rows, rep);
    MulAddDst(vr, ai, yi, mask, rows, rep);
    MulAddDst(bi, br, xi, mask, rows, rep);
    MulAddDst(ur, br, yr, mask, rows, rep);
    MulAddDst(ui, br, nyi, mask, rows, rep);
    MulAddDst(vr, ar, nyr, mask, rows, rep);
    MulAddDst(bi, ai, nyr, mask, rows, rep);
    MulAddDst(bi, ar, nyi, mask, rows, rep);
    Copy(br, vr, mask, rows, {1, 1, step, step});
    Copy(ar, ur, mask, rows, {1, 1, step, step});
    Copy(ai, ui, mask, rows, {1, 1, step, step});
}

// Private AIV panels: a and temp each hold [real/imag, n, width, length].
// n = 16, 24 or 32, length = n or 2*n, n/2*width <= 128. The 8192-word
// scratch holds 7 coefficient vectors, their 8-way broadcasts and offsets.
__aicore__ inline void SquareQr(LocalTensor<float> a, LocalTensor<float> temp,
    LocalTensor<float> scratch, int n, int width, int length, TEventID s2v, bool compact)
{
    const int slots = n / 2 * width, halfSize = slots * length, plane = 2 * halfSize;
    const int rowSize = width * length;
    const uint8_t step = length / 8, dstStep = rowSize / 8, srcStep = rowSize / 4;
    // As in BatchedGesvdj/square_qr.hpp, each parity occupies half a plane.
    // Adjacent pairs in a wave are then two contiguous runs of rows.
    // A compact panel has one spare plane. Reorder each component in
    // that plane before updating the original rows in place.
    for (int part = 0; part < 2; ++part) {
        for (int side = 0; side < 2; ++side) {
            for (int lane = 0; lane < width; ++lane) {
                const int base = part * plane + lane * length;
                Copy(temp[(compact ? 0 : part * plane) + lane * length + side * halfSize], a[base + side * rowSize],
                     uint64_t(length), n / 2, {1, 1, dstStep, srcStep});
            }
        }
        if (compact) Copy(a[part * plane], temp, 64, plane / 64, {1, 1, 8, 8});
    }
    if (compact) {
        auto swap = temp;
        temp = a;
        a = swap;
    }
    auto offsets = scratch[63 * 128].ReinterpretCast<uint32_t>();
    for (int i = 0; i < slots; ++i)
        offsets.SetValue(i, (i * length + i / width) * sizeof(float));
    SetFlag<HardEvent::S_V>(s2v);
    WaitFlag<HardEvent::S_V>(s2v); // Publish this AIV's scalar offsets to Gather.

    // Workspace for three temporary rows per pivot, followed by a vector of ones.
    const int workRows = compact ? slots / 2 : slots;
    auto radius = a, one = a[3 * workRows * length], coeff = scratch[7 * 128];
    auto active = a[128].ReinterpretCast<uint8_t>();
    Duplicate(one, 1.0f, 128);
    Duplicate(scratch, 0.0f, 7 * 128);
    const UnaryRepeatParams un{1, 1, 8, 8};
    const BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
    for (int t = 0; t < 2 * n - 3; ++t) {
        // Eliminate (n-1-t+2*j, j) for first <= j <= t/2.
        const int first = t < n - 2 ? 0 : t - n + 2;
        const int row = n - 2 - t + 2 * first;
        const int upper = (t % 2) * halfSize + (row / 2) * rowSize;
        const int lower = (1 - t % 2) * halfSize + ((row + 1) / 2) * rowSize;
        const int rows = (t / 2 + 1 - first) * width;
        const int pitch = rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 64 ? 64 : 128;
        const uint64_t lanes = pitch > 64 ? 64 : pitch;
        const uint8_t reps = pitch > 64 ? 2 : 1;
        auto xr = scratch, xi = scratch[pitch], yr = scratch[2 * pitch], yi = scratch[3 * pitch];
        Gather(xr, temp[upper], offsets, first * 4, rows);
        Gather(xi, temp[plane + upper], offsets, first * 4, rows);
        Gather(yr, temp[lower], offsets, first * 4, rows);
        Gather(yi, temp[plane + lower], offsets, first * 4, rows);
        // Pack scales the squared Frobenius norm below 2^91. For zero or
        // tiny pivots choose the identity to avoid normalizing subnormals.
        Mul(radius, xr, xr, lanes, reps, bin);
        MulAddDst(radius, xi, xi, lanes, reps, bin);
        MulAddDst(radius, yr, yr, lanes, reps, bin);
        MulAddDst(radius, yi, yi, lanes, reps, bin);
        Sqrt(radius, radius, lanes, reps, un);
        CompareScalar(active, radius, 1e-15f, CMPMODE::GT, lanes, reps, un);
        Maxs(radius, radius, 1e-15f, lanes, reps, un);
        Div(radius, one, radius, lanes, reps, bin);
        Select(radius, active, radius, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, lanes, reps, bin);
        Mul(xr, xr, radius, lanes, reps, bin);
        Mul(xi, xi, radius, lanes, reps, bin);
        Mul(yr, yr, radius, lanes, reps, bin);
        Mul(yi, yi, radius, lanes, reps, bin);
        Select(xr, active, xr, one, SELMODE::VSEL_TENSOR_TENSOR_MODE, lanes, reps, bin);
        Muls(scratch[4 * pitch], xi, -1.0f, 3 * pitch);
        Brcb(coeff, scratch, 7 * pitch / 8, {1, 8});
        for (int j = 0; j < rows; j += workRows) {
            const int count = rows - j < workRows ? rows - j : workRows;
            ApplyQrWave(temp[upper + j * length], temp[lower + j * length], a,
                        coeff[j * 8], pitch, plane, count, length, workRows);
        }
    }

    // Ring order from BatchedGesvdj/square_rotation.hpp. Multiplication by
    // n/2 divides by two modulo n-1, advancing one anti-diagonal per round.
    for (int part = 0; part < 2; ++part) {
        for (int i = 0; i < n; ++i) {
            const int pair = i % (n / 2);
            const int ring = i < n / 2 ? (pair ? pair : n - 1) : (pair ? n - 1 - pair : 0);
            // A cyclic shift changes the first anti-diagonal, preserving
            // every pair. Four gave a shorter tail on 32-row panels.
            const int startRow = n == 32 ? 4 : 0;
            const int row = ring == n - 1 ? ring : (ring * (n / 2) + startRow) % (n - 1);
            const int start = (row % 2) * halfSize + (row / 2) * rowSize;
            Copy(a[(compact ? 0 : part * plane) + i * rowSize], temp[part * plane + start],
                 uint64_t(length), width, {1, 1, step, step});
        }
        if (compact) Copy(temp[part * plane], a, 64, plane / 64, {1, 1, 8, 8});
    }
}
} // namespace bcj
