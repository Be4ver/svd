#pragma once
#include "rotation_copy.hpp"
#include "rotation_angles.hpp"

namespace batched_gesvdj
{
using namespace AscendC;

// Offsets in FP32 words. The inactive ping-pong panel is private to this
// AIV until the sparse pass finishes. Dots share the QR coefficient area
// with the product scratch, after the last dense rotation has consumed it.
template <int N> struct SparseLayout {
    static constexpr int capacity = N == 16 ? 16 : 8;
    static constexpr int norms = N == 32 ? 12288 : N == 24 ? 6912 : 6144;
    static constexpr int tmp = N == 32 ? 12672 : N == 24 ? 7296 : 6528;
    static constexpr int masks = N == 32 ? 13568 : N == 24 ? 8192 : 7168;
    static constexpr int index = N == 32 ? 13696 : N == 24 ? 8448 : 7232;
    static constexpr int row = N == 32 ? 14080 : N == 24 ? 8704 : 7488;
    static constexpr int dots = N == 32 ? 4096 : N == 24 ? 3072 : 2048;
    static_assert(3 * N * N * capacity / 2 <= norms && norms + 3 * N * capacity / 2 <= tmp);
    static_assert(tmp + 512 + (N == 32 ? 256 : N == 24 ? 288 : 0) <= masks);
    static_assert(masks + N * N * capacity / 64 <= index && index + capacity * N <= row);
    static_assert(row + 2 * N <= 2 * capacity * N * N && capacity * N * N / 2 <= dots);
};

template <int N>
__aicore__ inline void ReduceSparseRows(LocalTensor<float> dst, LocalTensor<float> scratch,
                                        LocalTensor<float> tmp, LocalTensor<float> stage,
                                        LocalTensor<uint32_t> map, int rows)
{
    if constexpr (N == 16) {
        WholeReduceSum(dst, scratch, N, rows, 1, 1, N / 8);
    } else if constexpr (N == 32) {
        BlockReduceSum(tmp, scratch, rows / 2, 64, 1, 1, 8);
        PairReduceSum(stage, tmp, rows / 16, 64, 1, 1, 8);
        PairReduceSum(dst, stage, (rows + 31) / 32, 64, 1, 1, 8);
    } else {
        BlockReduceSum(tmp, scratch, rows * 3 / 8, 64, 1, 1, 8);
        Gather(stage, tmp, map, 0, 3 * rows);

        Add(dst, stage, stage[rows], rows);
        Add(dst, dst, stage[2 * rows], rows);
    }
}

// Compare every pair using cyclic distances 1..N/2. Duplicate half the
// rows so a shifted window is contiguous. The antipodal pair occurs twice.
// Its second occurrence is ignored by the row ownership mask.
template <int N>
__aicore__ inline void CheckPanel(LocalTensor<float> src, LocalTensor<float> alt, LocalTensor<float> scratch,
                                  float tol, int width, int stride, LocalTensor<uint32_t> map)
{
    const int rows = N / 2 * width, elems = rows * N;
    const int len = N * rows;
    auto norms = alt[SparseLayout<N>::norms], tmp = alt[SparseLayout<N>::tmp], stage = tmp[512];
    auto dots = scratch[SparseLayout<N>::dots];
    for (int j = 0; j < 2; ++j) {
        Copy(alt[j * elems], src[j * rows * stride], uint64_t(N), rows,
             {1, 1, N / 8, static_cast<uint8_t>(stride / 8)});
        Mul(scratch, alt[j * elems], alt[j * elems], elems);
        ReduceSparseRows<N>(norms[j * rows], scratch, tmp, stage, map, rows);
    }
    CopyRotationBuffer(alt[2 * elems], alt, elems);
    CopyRotationBuffer(norms[2 * rows], norms, rows);
    for (int i = 0; i < N; ++i) {
        int first = (i % 2) * rows, second = first + (i / 2 + 1) * width;
        Mul(scratch, alt[first * N], alt[second * N], elems);
        ReduceSparseRows<N>(dots[i * rows], scratch, tmp, stage, map, rows);
    }
    // Preserve the actual norms for the scalar Jacobi angles.
    Maxs(tmp, norms, kMinGramDiagonal, 3 * rows);
    auto index = alt[SparseLayout<N>::index].template ReinterpretCast<uint32_t>();
    for (int delta = 1; delta <= N / 2; ++delta) {
        auto bound = scratch[(delta - 1) * 2 * rows];
        if (width % 8 == 0) {
            Mul(bound, tmp, tmp[delta * width], 2 * rows);
        } else {
            Gather(bound, tmp, index, delta * width * 4, 2 * rows);
            Mul(bound, bound, tmp, 2 * rows);
        }
    }
    Sqrt(scratch, scratch, len);
    Muls(scratch, scratch, tol, len);
    Adds(scratch, scratch, 1e-30f, len);
    Abs(alt, dots, len);
    Compare(alt[SparseLayout<N>::masks].template ReinterpretCast<uint8_t>(), alt, scratch, CMPMODE::GT, len);
}

// Return the passes including a certified idle pass, or minus the number
// of attempted rotation passes when falling back to the dense ring.
// Apply disjoint pivots only. New interactions are checked on the next pass.
template <int N>
__aicore__ inline int FinishSparse(LocalTensor<float> src, LocalTensor<float> alt, LocalTensor<float> scratch,
                                   float tol, int width, int stride, int v2s, int s2v, int maxPass,
                                   LocalTensor<uint32_t> map, const bool* done, int count)
{
    if (width % 8 != 0) {
        // Shifted norm windows can start inside a 32-byte block.
        auto index = alt[SparseLayout<N>::index].template ReinterpretCast<uint32_t>();
        for (int j = 0; j < N * width; ++j)
            index.SetValue(j, j * 4);
        SetFlag<HardEvent::S_V>(s2v);
        WaitFlag<HardEvent::S_V>(s2v);
    }
    for (int pass = 1; pass <= maxPass; ++pass) {
        CheckPanel<N>(src, alt, scratch, tol, width, stride, map);
        // All flags, norms and signed dots are complete before scalar inspection.
        SetFlag<HardEvent::V_S>(v2s);
        WaitFlag<HardEvent::V_S>(v2s);
        auto flags = alt[SparseLayout<N>::masks].template ReinterpretCast<uint64_t>();
        auto dots = scratch[SparseLayout<N>::dots], norms = alt[SparseLayout<N>::norms],
             temp = alt[SparseLayout<N>::row];
        uint32_t used[SparseLayout<N>::capacity]{};
        int active = 0;
        for (int word = 0; word < N * N * width / 128; ++word) {
            uint64_t bits = flags.GetValue(word);
            while (bits) {
                int pos = 63 - ScalarCountLeadingZero(bits);
                bits ^= uint64_t(1) << pos;
                int elem = word * 64 + pos;
                int pair = elem / width, lane = elem % width;
                if (lane >= count || done[lane]) continue;
                int delta = 1 + pair / N, i = pair % N, j = (i + delta) % N;
                uint32_t touch = (1u << i) | (1u << j);
                if (used[lane] & touch) continue;
                if (pass == maxPass || active == 32) {
                    // Complete scalar reads of the masks before the next dense pass.
                    SetFlag<HardEvent::S_V>(s2v);
                    WaitFlag<HardEvent::S_V>(s2v);
                    return active == 32 ? -pass : 1 - pass;
                }
                used[lane] |= touch;
                ++active;
                int a = i * width + lane, b = j * width + lane;
                float d = (norms.GetValue(b) - norms.GetValue(a)) * 0x1p39f;
                float c = dots.GetValue(elem) * 0x1p40f;
                float t = c / ((d < 0 ? -d : d) + sqrt(d * d + c * c));
                if (d < 0) t = -t;
                float cs = 1.0f / sqrt(1.0f + t * t), sn = t * cs;
                auto top = src[a * stride], bottom = src[b * stride];
                Muls(temp, top, cs, stride);
                Axpy(temp, bottom, -sn, stride);
                Muls(bottom, bottom, cs, stride);
                Axpy(bottom, top, sn, stride);

                Copy(top, temp, uint64_t(stride), 1, {1, 1, 8, 8});
            }
        }

        SetFlag<HardEvent::S_V>(s2v);
        WaitFlag<HardEvent::S_V>(s2v);
        if (!active) return pass;
    }
    return 0;
}

} // namespace batched_gesvdj
