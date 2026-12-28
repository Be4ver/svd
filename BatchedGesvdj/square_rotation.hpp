#pragma once

#include "square_qr.hpp"
#include "square_sparse.hpp"
#include "small_rotation.hpp"

namespace batched_gesvdj
{

// B is normalized by max(abs(A)) before the first rotation. Its squared
// Frobenius norm is bounded by N*N up to roundoff. Scaling delta and c by
// 2^40 keeps their squared sum below 2^103 and the square of every active
// |c| > 1e-30 above 2^-120. This avoids the max/min ratio division in hypot.
// The activity test uses the original, unscaled dot product and tolerance.
__aicore__ inline void SquareAngles(LocalTensor<float> params, LocalTensor<uint8_t> activeMask,
                                    LocalTensor<uint8_t> signMask, int32_t pitch, int32_t lanes,
                                    int32_t repeats, float tol)
{
    const uint64_t mask = lanes;
    const uint8_t step = lanes / 8;
    const BinaryRepeatParams bin{1, 1, 1, step, step, step};
    const UnaryRepeatParams un{1, 1, step, step};
    auto a = params, b = params[pitch], c = params[2 * pitch];
    auto d = params[3 * pitch], ad = params[4 * pitch], ac = params[5 * pitch];
    auto thr = params[6 * pitch], h = params[7 * pitch], v = params[8 * pitch];
    auto den = params[9 * pitch], t = params[10 * pitch];
    auto cs = params[11 * pitch], sn = params[12 * pitch], one = params[13 * pitch];
    auto accum = params[14 * pitch], active = params[15 * pitch];

    Maxs(thr, a, kMinGramDiagonal, mask, repeats, un);
    Maxs(h, b, kMinGramDiagonal, mask, repeats, un);
    Mul(thr, thr, h, mask, repeats, bin);
    Sub(d, b, a, mask, repeats, bin);
    Muls(v, c, 0x1p40f, mask, repeats, un);
    Sqrt(thr, thr, mask, repeats, un);
    Muls(d, d, 0x1p39f, mask, repeats, un);
    Abs(ac, c, mask, repeats, un);
    Mul(h, v, v, mask, repeats, bin);
    Muls(thr, thr, tol, mask, repeats, un);
    MulAddDst(h, d, d, mask, repeats, bin);
    Abs(ad, d, mask, repeats, un);
    Adds(thr, thr, 1e-30f, mask, repeats, un);
    CompareScalar(signMask, d, 0.0f, CMPMODE::GE, mask, repeats, un);
    Sqrt(h, h, mask, repeats, un);
    Muls(d, v, -1.0f, mask, repeats, un);
    Compare(activeMask, ac, thr, CMPMODE::GT, mask, repeats, bin);
    Select(v, signMask, v, d, SELMODE::VSEL_TENSOR_TENSOR_MODE, mask, repeats, bin);
    Add(den, ad, h, mask, repeats, bin);
    Select(v, activeMask, v, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeats, bin);
    Maxs(den, den, 1e-30f * 0x1p40f, mask, repeats, un);
    Div(t, v, den, mask, repeats, bin);
    Select(active, activeMask, one, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeats, bin);
    Mul(h, t, t, mask, repeats, bin);
    Add(accum, accum, active, mask, repeats, bin);
    Adds(h, h, 1.0f, mask, repeats, un);
    Sqrt(h, h, mask, repeats, un);
    Div(cs, one, h, mask, repeats, bin);
    Mul(sn, cs, t, mask, repeats, bin);
}

// Broadcast one FP32 coefficient per eight-float block. A zero source block
// stride reuses that block across a row, advancing by one block per repeat.
// The five destination ranges include the Jacobi ring permutation.
template <int32_t N>
__aicore__ inline void RotateCompact(LocalTensor<float> src, LocalTensor<float> dst, LocalTensor<float> cs,
                                     LocalTensor<float> sn, LocalTensor<float> negSn, int32_t width,
                                     int length)
{
    const BinaryRepeatParams rep{1, 1, 0, static_cast<uint8_t>(length / 8), static_cast<uint8_t>(length / 8),
                                 1};
    const int32_t rows = N / 2 * width;
    const int32_t last = rows - width;
    auto v = src[rows * length], outV = dst[rows * length];

    Mul(dst[last * length], v[last * length], cs[last * 8], uint64_t(length), width, rep);
    Mul(outV[width * length], v, cs, uint64_t(length), last, rep);
    MulAddDst(dst[last * length], src[last * length], sn[last * 8], uint64_t(length), width, rep);
    MulAddDst(outV[width * length], src, sn, uint64_t(length), last, rep);

    Mul(dst, src, cs, uint64_t(length), width, rep);
    Mul(outV, src[width * length], cs[width * 8], uint64_t(length), width, rep);
    Mul(dst[width * length], src[2 * width * length], cs[2 * width * 8], uint64_t(length), last - width, rep);
    MulAddDst(dst, v, negSn, uint64_t(length), width, rep);
    MulAddDst(outV, v[width * length], negSn[width * 8], uint64_t(length), width, rep);
    MulAddDst(dst[width * length], v[2 * width * length], negSn[2 * width * 8], uint64_t(length),
              last - width, rep);
}

// A whole idle sweep leaves both panels unchanged. Check all cyclic
// distances in the current B order with the same FP32 dot products.
template <int32_t N>
__aicore__ inline LocalTensor<float> SingleMaxExcess(LocalTensor<float> src, LocalTensor<float> scratch,
                                                     float tol)
{
    constexpr int32_t rows = N / 2, size = N * N, count = N * rows;
    auto dup = scratch;
    auto products = scratch[2 * size];
    auto norms = scratch[3 * size];
    auto dots = norms[2 * N];
    auto bounds = dots[count];
    auto maxima = bounds[count];
    auto partners = maxima[32];
    static_assert(3 * size + 2 * N + 3 * count + 32 <= 8 * N * 32,
                  "Single check must fit in the dead coefficient workspace");
    CopyRotationBuffer(dup, src, size);
    CopyRotationBuffer(dup[size], src, size);
    Mul(products, src, src, size);
    WholeReduceSum(norms, products, N, N, 1, 1, N / 8);

    for (int32_t delta = 1; delta <= rows; ++delta) {
        Mul(products, src, dup[delta * N], size);
        WholeReduceSum(dots[(delta - 1) * N], products, N, N, 1, 1, N / 8);
        Mul(products, dup[delta * N], dup[delta * N], size);
        WholeReduceSum(partners[(delta - 1) * N], products, N, N, 1, 1, N / 8);
    }

    Maxs(norms, norms, kMinGramDiagonal, N);
    Maxs(partners, partners, kMinGramDiagonal, count);
    Mul(bounds, norms, partners, uint64_t(N), rows, {1, 1, 1, N / 8, 0, N / 8});
    Abs(dots, dots, count);
    Sqrt(bounds, bounds, count);
    Muls(bounds, bounds, tol, count);
    Adds(bounds, bounds, 1e-30f, count);
    Sub(dots, dots, bounds, count);
    WholeReduceMax(maxima, dots, N, rows, 1, 1, N / 8, ReduceOrder::ORDER_ONLY_VALUE);
    WholeReduceMax(products, maxima, rows, 1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
    return products;
}

// Compact rows are [row, matrix, column]. The rotating panels are
// [side, pair, lane, column]. Every sweep returns to round-zero row order.
template <int N, bool Pack>
__aicore__ inline void SquareRows(LocalTensor<float> packed, LocalTensor<float> b, LocalTensor<float> q,
                                  int count, int width, int rowSize, bool computeQ)
{
    if (Pack && count < width) Duplicate(packed, 0.0f, N * rowSize * width);
    for (int i = 0; i < N; ++i) {
        const auto pivot = SmallCyclicPivotPairForRound(N, 0, i % (N / 2));
        const int ring = i < N / 2 ? pivot.row0 : pivot.row1;
        // N/2 is the inverse of two modulo N-1. QR row pairs now
        // follow successive anti-diagonals instead of advancing by two.
        const int row = ring == N - 1 ? ring : ring * (N / 2) % (N - 1);
        auto tile = packed[i * width * rowSize];
        auto br = b[row * count * N], qr = q[row * count * N];
        uint8_t step = rowSize / 8;
        if (Pack) {
            int parityRow = row / 2 + (row % 2) * (N / 2);
            Copy(tile, b[parityRow * count * rowSize], uint64_t(rowSize), count, {1, 1, step, step});
        } else {
            Copy(br, tile, uint64_t(N), count, {1, 1, N / 8, step});
            if (computeQ) Copy(qr, tile[N], uint64_t(N), count, {1, 1, N / 8, step});
        }
    }
}

template <int32_t N>
__aicore__ inline void SmallRotation::SolveSquare(int32_t count, int32_t maxSweeps, float tol, bool computeQ,
                                                  int32_t* sweeps, int32_t* remaining)
{
    static_assert(N == 16 || N == 24 || N == 32, "unsupported square panel");
    constexpr int32_t pairs = N / 2;
    constexpr int32_t capacity = SmallResidentTailWidth(N);
    // A two-matrix 24x24 panel has 24 pivots, enough for nine complete
    // BlockReduceSum repeats. It need not pay for a padded width of four.
    const int32_t width = N != 24 || count == 1 ? count : (count + 1) / 2 * 2;
    const int32_t rows = pairs * width;
    const int32_t pitch = rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 64 ? 64 : 128;
    const int32_t lanes = pitch < 64 ? pitch : 64;
    const int32_t repeats = pitch / lanes;
    const int rowSize = computeQ ? 2 * N : N;
    const int panel = rows * rowSize;
    const uint8_t step = rowSize / 8;
    const uint8_t stride = lanes / 8;
    const UnaryRepeatParams unary{1, 1, stride, stride};
    const BinaryRepeatParams binary{1, 1, 1, stride, stride, stride};
    bool done[capacity]{}, hitZero[capacity]{};
    int32_t rowSweeps[capacity]{};
    if (narrowDiagnostics_)
        for (int32_t k = 0; k < count; ++k)
            narrowStages_[k] = 0;

    // Release the angle workspace to scalar QR offset generation.
    VectorToScalar();
    auto scratch = N == 32 ? order32QPanelB_ : sortScratch_;
    // For order 16 trans_ aliases the input Q. Use the inactive Sort32
    // workspace after the 4096-float product and sparse dot buffer instead.
    static_assert(N != 16 || SmallSort32ScratchStartFloats(16) + 4096 + 64 +
        2 * capacity * N * N <= SmallResidentDirectScaleStartFloats(16));
    auto work = N == 16 ? sortScratch_[4096] : trans_;
    SquareQr<N>(work, g_, scratch, params_, activeMask_, count, computeQ, g_, residentQ_, s2v_);
    // The norm map consumes both contiguous fields in one Gather. For N=32
    // these offsets reuse the dead Gram A/B maps (2 * 128 uint32_t).
    auto map = ResidentNormMap();
    if (width > 1) {
        for (int32_t i = 0; i < 2 * pitch; ++i) {
            const int32_t index = i < pitch ? i : i - pitch;
            const int32_t output = i < pitch ? index : rows + index;
            map.SetValue(i, index < rows ? SmallResidentNormRingSourceIndex(pairs, width, pitch, output) *
                                               sizeof(float)
                                         : 0);
        }
        if constexpr (N == 24) {
            for (int32_t chunk = 0; chunk < 3; ++chunk)
                for (int32_t r = 0; r < rows; ++r)
                    nextTransposeIdx_.SetValue(chunk * rows + r, (3 * r + chunk) * sizeof(float));
        }
        S2V(); // Scalar-built offsets are now visible to Gather on this AIV.
    }

    // A 64-float skew separates the large panels in UB. Only the first
    // 64 floats of tmp_ are borrowed, leaving tmp2_ available for the norm map.
    auto alternate = work[64];
    SquareRows<N, true>(g_, work, residentQ_, count, width, rowSize, computeQ);
    Duplicate(params_, 0.0f, 3 * pitch);
    Duplicate(params_[13 * pitch], 1.0f, pitch);
    auto c = params_[2 * pitch], sums = params_[14 * pitch];
    bool inScratch = false;
    int32_t active = count, nextWidth = width;
    int denseSweeps = 0;
    for (int32_t sweep = 0; sweep < maxSweeps; ++sweep) {
        const bool checkStall = denseSweeps++ >= 10;
        // Padded rows start at zero and remain zero. Only completed real
        // matrices need masking when the next sweep still has work.
        if (active < count) {
            for (int32_t i = 0; i < pitch; ++i) {
                const int32_t lane = i % width;
                broadcast_.SetValue(i, lane < count && !done[lane] ? 1.0f : 0.0f);
            }
            S2V(); // Publish the per-sweep participation mask to Vector.
            CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ, lanes, repeats, unary);
        }
        Duplicate(sums, 0.0f, pitch);
        if (checkStall) Duplicate(broadcast_, 0.0f, pitch);

        for (int32_t round = 0; round < N - 1; ++round) {
            auto src = inScratch ? alternate : g_, dst = inScratch ? g_ : alternate;
            for (int j = round == 0 || width == 1 ? 0 : 2; j < 3; ++j) {
                auto left = src[j == 1 ? panel : 0], right = src[j == 0 ? 0 : panel];
                if (computeQ)
                    Mul(scratch, left, right, uint64_t(N), rows, {1, 1, 1, N / 8, step, step});
                else
                    Mul(scratch, left, right, rows * N);
                auto field = params_[j * pitch], chunks = params_[3 * pitch];
                if (N == 16 || width == 1) {
                    WholeReduceSum(field, scratch, N, rows, 1, 1, N / 8);
                } else if constexpr (N == 32) {
                    ReduceResidentOrder32Panel(field, scratch, chunks, (rows + 31) / 32 * 32);
                } else {
                    BlockReduceSum(scratch[3072], scratch, rows * 3 / 8, 64, 1, 1, 8);
                    Gather(chunks, scratch[3072], nextTransposeIdx_, 0, 3 * rows);
                    Add(field, chunks, chunks[rows], rows);
                    Add(field, field, chunks[2 * rows], rows);
                }
            }
            if (active < count)
                Select(c, participantMask_, c, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, lanes, repeats,
                       binary);

            SquareAngles(params_, activeMask_, signMask_, pitch, lanes, repeats, tol);
            if (checkStall)
                AccumulateStallFlags(params_, broadcast_, activeMask_, lanes, repeats, pitch, tol);

            auto tangent = params_[10 * pitch];
            if (width > 1 && round < N - 2) {
                // Jacobi diagonal update for u'=cs*u-sn*v, v'=sn*u+cs*v.
                // Clamp cancellation noise and refresh from B every sweep.
                auto shift = params_[3 * pitch];
                Mul(shift, tangent, c, lanes, repeats, binary);
                Sub(tmp2_, params_, shift, lanes, repeats, binary);
                Add(tmp2_[pitch], params_[pitch], shift, lanes, repeats, binary);
                Maxs(tmp2_, tmp2_, 0.0f, 2 * pitch);
                Gather(params_, tmp2_, map, 0, 2 * pitch);
            }

            Muls(tangent, params_[12 * pitch], -1.0f, lanes, repeats, unary);
            Brcb(scratch[32], tangent, static_cast<uint8_t>(3 * pitch / 8), {1, 8});
            auto cs = scratch[pitch * 8 + 32], sn = scratch[pitch * 16 + 32];
            RotateCompact<N>(src, dst, cs, sn, scratch[32], width, rowSize);
            inScratch = !inScratch;
        }

        VectorToScalar(); // Read all activity counts after the last vector rotation.
        active = 0;
        int total = 0;
        for (int32_t k = 0; k < count; ++k) {
            if (done[k]) continue;
            int32_t rotations = 0, hard = 0;
            for (int32_t p = 0; p < pairs; ++p) {
                rotations += static_cast<int32_t>(sums.GetValue(p * width + k));
                if (checkStall) hard += static_cast<int32_t>(broadcast_.GetValue(p * width + k));
            }
            if (checkStall && hard == 0) rotations = 0;
            rowSweeps[k] = sweep + 1;
            if (N == 24 && width == 1 && rotations > 0 && rotations <= N && rowSweeps[k] < maxSweeps) {
                auto check = inScratch ? alternate : g_;
                if (computeQ) {
                    Copy((inScratch ? g_ : alternate), check, uint64_t(N), N, {1, 1, N / 8, N / 4});
                    check = (inScratch ? g_ : alternate);
                }
                auto excess = SingleMaxExcess<N>(check, scratch, tol);
                VectorToScalar(); // The maximum certifies a complete idle sweep.
                if (excess.GetValue(0) <= 0.0f) {
                    rotations = 0;
                    ++rowSweeps[k];
                }
            }
            total += rotations;
            sweeps[k] = rowSweeps[k];
            remaining[k] = rotations;
            done[k] = rotations == 0 || rowSweeps[k] >= maxSweeps;
            if (!done[k]) ++active;
        }
        // The rotation count only selects an implementation. A pass must
        // test every row pair before it may certify convergence.
        constexpr int sparseBudget = 4;
        // At order 16 a full vector sweep costs less than scanning a
        // wide panel and serializing its remaining rotations on Scalar.
        const bool sparsePanel = (N != 16 || width <= 8) && (N != 24 || width >= 2);
        if (sparsePanel && active > 0 && total <= width * 72 &&
            maxSweeps - sweep > sparseBudget) {
            int num =
                FinishSparse<N>(inScratch ? alternate : g_, inScratch ? g_ : alternate, scratch, tol, width,
                                rowSize, v2s_, s2v_, sparseBudget, nextTransposeIdx_, done, count);
            if (num > 0) {
                for (int k = 0; k < count; ++k)
                    if (!done[k]) {
                        sweeps[k] += num;
                        remaining[k] = 0;
                    }
                break;
            }
            sweep -= num;
            for (int k = 0; k < count; ++k)
                if (!done[k]) {
                    rowSweeps[k] -= num;
                    sweeps[k] = rowSweeps[k];
                }
        }
        if (active == 0) break;
        nextWidth = NextNarrowWidth(width, active);
        if (nextWidth < width) break;
    }

    if (!inScratch) {
        CopyRotationBuffer(alternate, g_, panel);
        CopyRotationBuffer(alternate[panel], g_[panel], panel);
    }
    SquareRows<N, false>(alternate, g_, residentQ_, count, width, rowSize, computeQ);
    if (nextWidth < width)
        SolveResidentNarrow<N>(count, nextWidth, N, done, rowSweeps, sweeps, hitZero, remaining, 0, maxSweeps,
                               tol, computeQ);
}

} // namespace batched_gesvdj
