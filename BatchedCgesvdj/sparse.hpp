#pragma once
#include "contract.hpp"
#include "kernel_operator.h"

namespace bcj {
using namespace AscendC;

// Check all cyclic offsets of a 32-row panel, then apply a matching of
// the remaining pivots. Only an all-clear pass may certify convergence.
// The opposite-row comparison occurs twice, but a row can rotate only once.
__aicore__ inline void Reduce32(LocalTensor<float> out, LocalTensor<float> prod,
    LocalTensor<float> sums, int rows)
{
    auto pairs = sums[4 * rows];
    BlockReduceSum(sums, prod, rows / 2, 64, 1, 1, 8);
    PairReduceSum(pairs, sums, rows / 16, 64, 1, 1, 8);
    // For odd widths the final repeat writes 16 extra words. The next
    // reduction overwrites the padding, and separate fields have a guard.
    PairReduceSum(out, pairs, (rows + 31) / 32, 64, 1, 1, 8);
}

// Read B in place, skipping the appended H. A cyclic shift by delta
// rows splits at most once for a half-panel. Both segments use contiguous
// 32-word products. Temporary space is independent of the length of H.
template<int Term>
__aicore__ inline void SparseProduct(LocalTensor<float> dst, LocalTensor<float> tmp,
    LocalTensor<float> src, int plane, int length, int x, int y, int rows)
{
    const uint8_t step = length / 8;
    const BinaryRepeatParams rep{1, 1, 1, 4, step, step};
    auto xr = src[x * length], yr = src[y * length];
    auto xi = xr[plane], yi = yr[plane];
    if constexpr (Term == 0) {
        Mul(dst, xr, yr, 32, rows, rep);
        MulAddDst(dst, xi, yi, 32, rows, rep);
    } else {
        Mul(dst, xi, yr, 32, rows, rep);
        Mul(tmp, xr, yi, 32, rows, rep);
    }
}

template<int Term>
__aicore__ inline void ShiftedDot(LocalTensor<float> out, LocalTensor<float> src,
    LocalTensor<float> prod, LocalTensor<float> tmp, LocalTensor<float> sums,
    int plane, int length, int slots, int side, int shift)
{
    const int x = side * slots;
    const int first = side == 0 ? slots : slots - shift;
    if (first)
        SparseProduct<Term>(prod, tmp, src, plane, length, x, x + shift, first);
    if (first < slots)
        SparseProduct<Term>(prod[first * 32], tmp[first * 32], src, plane, length,
                            x + first, 0, slots - first);
    if constexpr (Term == 1) Sub(prod, prod, tmp, slots * 32);
    Reduce32(out, prod, sums, slots);
}

__aicore__ inline bool Sparse32(LocalTensor<float> src, LocalTensor<float> dst,
    LocalTensor<float> work, int width, int length, float tol, int& sweeps, int limit,
    TEventID v2s, TEventID s2v)
{
    static_assert(kParams + kBroadcast >= 2 * 128 * 32, "Gram product scratch");
    static_assert(2 * (6 * 16 * 32) + 32 + 6 * 128 + 288 + 768 + 128 <= 4 * kPlane - 2 * 6 * 32 * 64,
                  "compact sparse scratch");
    // Up to eight lanes. At width 8, two product vectors use all
    // kParams+kBroadcast words. Even a six-lane in-place panel has
    // 12288 spare words for both dot planes and reduction scratch.
    const int slots = 16 * width, elems = slots * 32, plane = 2 * slots * length;
    auto gr = dst, gi = gr[elems + 16], sums = gi[elems + 16];
    auto prod = work, tmp = prod[elems];
    auto norms = sums[6 * 128], roots = norms[288];
    auto flags = roots[384].ReinterpretCast<uint8_t>();
    auto index = roots[512].ReinterpretCast<uint32_t>();
    auto row = roots[768];
    for (int j = 0; j < 2 * slots; ++j) index.SetValue(j, j * 4);
    SetFlag<HardEvent::S_V>(s2v);
    WaitFlag<HardEvent::S_V>(s2v); // Publish local scalar norm offsets to Gather.
    for (int pass = 0; pass < 5 && sweeps < limit; ++pass) {
        for (int side = 0; side < 2; ++side)
            ShiftedDot<0>(norms[side * slots], src, prod, tmp, sums,
                          plane, length, slots, side, 0);
        Sqrt(roots, norms, 2 * slots);
        // Compute one reciprocal per row and reuse it for every partner.
        // Match the dense relative test for cancelled rows.
        Duplicate(tmp, 1.0f, 2 * slots);
        Maxs(roots, roots, kMinPivotNorm, 2 * slots);
        Div(roots, tmp, roots, 2 * slots);
        Adds(roots[2 * slots], roots, 0.f, slots);
        for (int j = 0; j < 32; ++j) {
            const int shift = (j / 2 + 1) * width;
            ShiftedDot<0>(gr[j * slots], src, prod, tmp, sums,
                          plane, length, slots, j % 2, shift);
            ShiftedDot<1>(gi[j * slots], src, prod, tmp, sums,
                          plane, length, slots, j % 2, shift);
        }
        // Normalize each dot by its two row norms before squaring. Zero
        // norms imply zero dots. Bounds fit by the host scaling contract.
        for (int delta = 1; delta <= 16; ++delta) {
            auto v = prod[(delta - 1) * 2 * slots];
            Gather(v, roots, index, delta * width * 4, 2 * slots);
            Mul(v, roots, v, 2 * slots);
        }
        Mul(tmp, gr, prod, elems);
        Mul(prod, gi, prod, elems);
        Mul(tmp, tmp, tmp, elems);
        MulAddDst(tmp, prod, prod, elems);
        CompareScalar(flags, tmp, tol * tol, CMPMODE::GT, elems);
        SetFlag<HardEvent::V_S>(v2s);
        WaitFlag<HardEvent::V_S>(v2s); // Scalar consumes the complete mask, norms and dots.
        auto words = flags.ReinterpretCast<uint64_t>();
        uint32_t used[8]{};
        int active = 0;
        for (int word = 0; word < elems / 64 && active < 24; ++word) {
            uint64_t bits = words.GetValue(word);
            while (bits && active < 24) {
                const int bit = 63 - ScalarCountLeadingZero(bits);
                bits ^= uint64_t(1) << bit;
                const int elem = 64 * word + bit, pair = elem / width, lane = elem % width;
                const int i = pair % 32, j = (i + 1 + pair / 32) % 32;
                const uint32_t touch = (1u << i) | (1u << j);
                if (used[lane] & touch) continue;
                used[lane] |= touch;
                ++active;
                const int x = i * width + lane, y = j * width + lane;
                const float a = norms.GetValue(x), b = norms.GetValue(y);
                if (!(a > 0 && b > 0)) {
                    active = 24; // Recompute tiny pivots using the dense scaled formula.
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
        if (active == 24) break;
    }
    return false;
}
} // namespace bcj
