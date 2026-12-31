#pragma once
#include "contract.hpp"
#include "kernel_operator.h"

namespace bcj {
using namespace AscendC;

// Check all cyclic offsets of a 24- or 32-row panel, then apply a matching of
// the remaining pivots. Only an all-clear pass may certify convergence.
// The opposite-row comparison occurs twice, but a row can rotate only once.
template<int N>
__aicore__ inline void ReduceSparse(LocalTensor<float> out, LocalTensor<float> prod,
    LocalTensor<float> sums, LocalTensor<uint32_t> chunks, int rows)
{
    if constexpr (N == 32) {
        auto pairs = sums[4 * rows];
        BlockReduceSum(sums, prod, rows / 2, 64, 1, 1, 8);
        PairReduceSum(pairs, sums, rows / 16, 64, 1, 1, 8);
        // For odd widths the final repeat writes 16 extra words. The next
        // reduction overwrites the padding, and separate fields have a guard.
        PairReduceSum(out, pairs, (rows + 31) / 32, 64, 1, 1, 8);
    } else {
        // N == 24: pad each gathered chunk to an 8-float boundary so Add
        // operands are always 32-byte aligned for odd panel widths.
        const int step = (rows + 7) / 8 * 8;
        auto parts = sums[384];
        BlockReduceSum(sums, prod, (rows * 3 + 7) / 8, 64, 1, 1, 8);
        Gather(parts, sums, chunks, 0, 3 * step);
        Add(out, parts, parts[step], rows);
        Add(out, out, parts[2 * step], rows);
    }
}

// Read B in place, skipping the appended H. A cyclic shift by delta
// rows splits at most once for a half-panel. Both segments use contiguous
// N-word products. Temporary space is independent of the length of H.
template<int N, int Term>
__aicore__ inline void SparseProduct(LocalTensor<float> dst, LocalTensor<float> tmp,
    LocalTensor<float> src, int plane, int length, int x, int y, int rows)
{
    const uint8_t step = length / 8;
    const BinaryRepeatParams rep{1, 1, 1, static_cast<uint8_t>(N / 8), step, step};
    auto xr = src[x * length], yr = src[y * length];
    auto xi = xr[plane], yi = yr[plane];
    if constexpr (Term == 0) {
        Mul(dst, xr, yr, uint64_t(N), rows, rep);
        MulAddDst(dst, xi, yi, uint64_t(N), rows, rep);
    } else {
        Mul(dst, xi, yr, uint64_t(N), rows, rep);
        Mul(tmp, xr, yi, uint64_t(N), rows, rep);
    }
}

template<int N, int Term>
__aicore__ inline void ShiftedDot(LocalTensor<float> out, LocalTensor<float> src,
    LocalTensor<float> prod, LocalTensor<float> tmp, LocalTensor<float> sums,
    LocalTensor<uint32_t> chunks, int plane, int length, int slots, int side, int shift)
{
    const int x = side * slots;
    const int first = side == 0 ? slots : slots - shift;
    if (first)
        SparseProduct<N, Term>(prod, tmp, src, plane, length, x, x + shift, first);
    if (first < slots)
        SparseProduct<N, Term>(prod[first * N], tmp[first * N], src, plane, length,
                               x + first, 0, slots - first);
    if constexpr (Term == 1) Sub(prod, prod, tmp, slots * N);
    ReduceSparse<N>(out, prod, sums, chunks, slots);
}

template<int N>
__aicore__ inline bool SparsePanel(LocalTensor<float> src, LocalTensor<float> dst,
    LocalTensor<float> work, LocalTensor<uint32_t> chunks, int width, int length,
    float tol, int& sweeps, int limit, TEventID v2s, TEventID s2v)
{
    static_assert(N == 24 || N == 32, "unsupported sparse panel order");
    static_assert(kParams + kBroadcast >= 2 * 128 * 32, "Gram product scratch");
    static_assert(2 * (6 * 16 * 32) + 32 + 6 * 128 + 288 + 768 + 128 <= 4 * kPlane - 2 * 6 * 32 * 64,
                  "compact sparse scratch");
    constexpr int maxActive = 32;
    const int slots = (N / 2) * width;
    const int slotStride = (slots + 7) / 8 * 8;
    const int elems = N * slotStride;
    const int alignedElems = (elems + 63) / 64 * 64;
    const int plane = 2 * slots * length;
    auto gr = dst, gi = gr[alignedElems + 16], sums = gi[alignedElems + 16];
    auto prod = work, tmp = prod[alignedElems];
    auto norms = sums[6 * 128], roots = norms[288];
    auto r1 = roots[384];
    auto flags = r1[128].ReinterpretCast<uint8_t>();
    auto index = flags[512].ReinterpretCast<uint32_t>(); // 128 floats = 512 bytes >= alignedElems bits
    auto row = index[256].ReinterpretCast<float>();
    for (int j = 0; j < 2 * slots; ++j) index.SetValue(j, j * 4);
    SetFlag<HardEvent::S_V>(s2v);
    WaitFlag<HardEvent::S_V>(s2v); // Publish local scalar norm offsets to Gather.
    for (int pass = 0; pass < 5 && sweeps < limit; ++pass) {
        for (int side = 0; side < 2; ++side)
            ShiftedDot<N, 0>(norms[side * slotStride], src, prod, tmp, sums, chunks,
                             plane, length, slots, side, 0);
        if (slotStride > slots) {
            // Pack norms contiguously into roots for Gather while preserving
            // 32-byte alignment of norms[0] and norms[slotStride].
            SetFlag<HardEvent::V_S>(v2s);
            WaitFlag<HardEvent::V_S>(v2s);
            for (int j = 0; j < slots; ++j)
                norms.SetValue(slots + j, norms.GetValue(slotStride + j));
            SetFlag<HardEvent::S_V>(s2v);
            WaitFlag<HardEvent::S_V>(s2v);
        }
        Sqrt(roots, norms, 2 * slots);
        // Compute one reciprocal per row and reuse it for every partner.
        // Match the dense relative test for cancelled rows.
        Duplicate(tmp, 1.0f, 2 * slots);
        Maxs(roots, roots, kMinPivotNorm, 2 * slots);
        Div(roots, tmp, roots, 2 * slots);
        Adds(roots[2 * slots], roots, 0.f, slots);
        Gather(r1, roots, index, slots * 4, slots);
        for (int j = 0; j < N; ++j) {
            const int shift = (j / 2 + 1) * width;
            ShiftedDot<N, 0>(gr[j * slotStride], src, prod, tmp, sums, chunks,
                             plane, length, slots, j % 2, shift);
            ShiftedDot<N, 1>(gi[j * slotStride], src, prod, tmp, sums, chunks,
                             plane, length, slots, j % 2, shift);
        }
        // Normalize each dot by its two row norms before squaring. Zero
        // norms imply zero dots. Bounds fit by the host scaling contract.
        for (int delta = 1; delta <= N / 2; ++delta) {
            auto v0 = prod[(2 * delta - 2) * slotStride];
            auto v1 = prod[(2 * delta - 1) * slotStride];
            Gather(v0, roots, index, delta * width * 4, slots);
            Gather(v1, roots, index, (slots + delta * width) * 4, slots);
            Mul(v0, roots, v0, slots);
            Mul(v1, r1, v1, slots);
        }
        Mul(tmp, gr, prod, elems);
        Mul(prod, gi, prod, elems);
        Mul(tmp, tmp, tmp, elems);
        MulAddDst(tmp, prod, prod, elems);
        if (alignedElems > elems) Duplicate(tmp[elems], 0.0f, alignedElems - elems);
        CompareScalar(flags, tmp, tol * tol, CMPMODE::GT, alignedElems);
        SetFlag<HardEvent::V_S>(v2s);
        WaitFlag<HardEvent::V_S>(v2s); // Scalar consumes the complete mask, norms and dots.
        auto words = flags.ReinterpretCast<uint64_t>();
        uint32_t used[12]{};
        int active = 0;
        for (int word = 0; word < alignedElems / 64 && active < maxActive; ++word) {
            uint64_t bits = words.GetValue(word);
            while (bits && active < maxActive) {
                const int bit = 63 - ScalarCountLeadingZero(bits);
                bits ^= uint64_t(1) << bit;
                const int elem = 64 * word + bit;
                if (elem >= elems) continue;
                const int rowIdx = elem / slotStride, colIdx = elem % slotStride;
                if (colIdx >= slots) continue;
                const int compactElem = rowIdx * slots + colIdx;
                const int pair = compactElem / width, lane = compactElem % width;
                const int i = pair % N, j = (i + 1 + pair / N) % N;
                const uint32_t touch = (1u << i) | (1u << j);
                if (used[lane] & touch) continue;
                used[lane] |= touch;
                ++active;
                const int x = i * width + lane, y = j * width + lane;
                const float a = norms.GetValue(x), b = norms.GetValue(y);
                if (!(a > 0 && b > 0)) {
                    active = maxActive; // Recompute tiny pivots using the dense scaled formula.
                    break;
                }
                const float scale = 1.0f / (a > b ? a : b);
                const float d = 0.5f * (b - a) * scale;
                const float r = gr.GetValue(elem) * scale, v = gi.GetValue(elem) * scale;
                const float h = sqrt(d*d + r*r + v*v);
                const float f = d < 0 ? -1.0f / (h-d) : 1.0f / (h+d);
                const float tr = r*f, ti = v*f;
                const float c = 1.0f / sqrt(1.0f + tr*tr + ti*ti);
                const float sr = tr*c, si = ti*c;
                auto xr = src[x * length], xi = xr[plane], yr = src[y * length], yi = yr[plane];
                Muls(row, xr, c, length);
                Muls(row[64], xi, c, length);
                Axpy(row, yr, -sr, length);
                Axpy(row[64], yi, -sr, length);
                Axpy(row, yi, si, length);
                Axpy(row[64], yr, -si, length);
                Muls(yr, yr, c, length);
                Muls(yi, yi, c, length);
                Axpy(yr, xr, sr, length);
                Axpy(yi, xi, sr, length);
                Axpy(yr, xi, si, length);
                Axpy(yi, xr, -si, length);
                Copy(xr, row, uint64_t(length), 1, {1, 1, 8, 8});
                Copy(xi, row[64], uint64_t(length), 1, {1, 1, 8, 8});
            }
        }
        SetFlag<HardEvent::S_V>(s2v);
        WaitFlag<HardEvent::S_V>(s2v); // Release this AIV's mask and dot workspace.
        ++sweeps;
        if (!active) return true;
        if (active == maxActive) break;
    }
    return false;
}
} // namespace bcj
