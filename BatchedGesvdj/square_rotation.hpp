#pragma once

#include "small_rotation.hpp"

namespace batched_gesvdj {

// B is normalized by max(abs(A)) before the first rotation. Its squared
// Frobenius norm is bounded by N*N up to roundoff. Scaling delta and c by
// 2^40 keeps their squared sum below 2^103 and the square of every active
// |c| > 1e-30 above 2^-120. This avoids the max/min ratio division in hypot.
// The activity test uses the original, unscaled dot product and tolerance.
__aicore__ inline void SquareAngles(LocalTensor<float> params, LocalTensor<uint8_t> activeMask,
    LocalTensor<uint8_t> signMask, int32_t pitch, int32_t lanes, int32_t repeats, float tol)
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

    Mul(thr, a, b, mask, repeats, bin);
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
template<int32_t N>
__aicore__ inline void RotateCompact(LocalTensor<float> src, LocalTensor<float> dst,
    LocalTensor<float> cs, LocalTensor<float> sn, LocalTensor<float> negSn, int32_t width)
{
    const BinaryRepeatParams rep{1, 1, 0, N / 8, N / 8, 1};
    const int32_t rows = N / 2 * width;
    const int32_t last = rows - width;
    auto v = src[rows * N], outV = dst[rows * N];

    Mul(dst[last * N], v[last * N], cs[last * 8], uint64_t(N), width, rep);
    Mul(outV[width * N], v, cs, uint64_t(N), last, rep);
    MulAddDst(dst[last * N], src[last * N], sn[last * 8], uint64_t(N), width, rep);
    MulAddDst(outV[width * N], src, sn, uint64_t(N), last, rep);

    Mul(dst, src, cs, uint64_t(N), width, rep);
    Mul(outV, src[width * N], cs[width * 8], uint64_t(N), width, rep);
    Mul(dst[width * N], src[2 * width * N], cs[2 * width * 8], uint64_t(N), last - width, rep);
    MulAddDst(dst, v, negSn, uint64_t(N), width, rep);
    MulAddDst(outV, v[width * N], negSn[width * 8], uint64_t(N), width, rep);
    MulAddDst(dst[width * N], v[2 * width * N], negSn[2 * width * 8], uint64_t(N), last - width, rep);
}

// A whole idle sweep leaves both panels unchanged. Check all cyclic
// distances in the current B order with the same FP32 dot products.
template<int32_t N>
__aicore__ inline LocalTensor<float> SingleMaxExcess(LocalTensor<float> src,
    LocalTensor<float> scratch, float tol)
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

    Mul(bounds, norms, partners, uint64_t(N), rows, {1,1,1,N / 8,0,N / 8});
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
template<int32_t N, bool Pack>
__aicore__ inline void SquareRows(LocalTensor<float> dst, LocalTensor<float> src,
    int32_t count, int32_t width)
{
    constexpr int32_t pairs = N / 2;
    if (Pack && count < width) Duplicate(dst, 0.0f, N * N * width);
    for (int32_t pair = 0; pair < pairs; ++pair) {
        const auto rows = SmallCyclicPivotPairForRound(N, 0, pair);
        for (int32_t side = 0; side < 2; ++side) {
            const int32_t compact = (side ? rows.row1 : rows.row0) * count * N;
            const int32_t panel = (pair + side * pairs) * width * N;
            Copy(dst[Pack ? panel : compact], src[Pack ? compact : panel],
                uint64_t(N), static_cast<uint8_t>(count), {1, 1, N / 8, N / 8});
        }
    }
}

template<int32_t N>
__aicore__ inline void SmallRotation::SolveSquare(int32_t count, int32_t maxSweeps,
    float tol, bool computeQ, int32_t* sweeps, int32_t* remaining)
{
    static_assert(N == 24 || N == 32, "unsupported square panel");
    constexpr int32_t pairs = N / 2;
    // A two-matrix 24x24 panel has 24 pivots, enough for nine complete
    // BlockReduceSum repeats. It need not pay for a padded width of four.
    const int32_t width = count == 2 ? 2 : SmallResidentPaddedWidth(N, count, 1);
    const int32_t rows = pairs * width;
    const int32_t pitch = rows <= 16 ? 16 : rows <= 32 ? 32 : rows <= 64 ? 64 : 128;
    const int32_t lanes = pitch < 64 ? pitch : 64;
    const int32_t repeats = pitch / lanes;
    const int32_t panel = rows * N;
    const uint8_t stride = lanes / 8;
    const UnaryRepeatParams unary{1, 1, stride, stride};
    const BinaryRepeatParams binary{1, 1, 1, stride, stride, stride};
    bool done[8]{}, hitZero[8]{};
    int32_t rowSweeps[8]{};
    if (narrowDiagnostics_)
        for (int32_t k = 0; k < count; ++k) narrowStages_[k] = 0;

    // The norm map consumes both contiguous fields in one Gather. For N=32
    // these offsets reuse the dead Gram A/B maps (2 * 128 uint32_t).
    auto map = ResidentNormMap();
    if (width > 1) {
        for (int32_t i = 0; i < 2 * pitch; ++i) {
            const int32_t index = i < pitch ? i : i - pitch;
            const int32_t output = i < pitch ? index : rows + index;
            map.SetValue(i, index < rows ?
                SmallResidentNormRingSourceIndex(pairs, width, pitch, output) * sizeof(float) : 0);
        }
        if constexpr (N == 24) {
            for (int32_t chunk = 0; chunk < 3; ++chunk)
                for (int32_t r = 0; r < rows; ++r)
                    nextTransposeIdx_.SetValue(chunk * rows + r, (3 * r + chunk) * sizeof(float));
        }
        S2V();  // Scalar-built offsets are now visible to Gather on this AIV.
    }

    auto qScratch = N == 32 ? order32QPanelB_ : sortScratch_;
    SquareRows<N, true>(trans_, g_, count, width);
    if (computeQ) SquareRows<N, true>(qScratch, residentQ_, count, width);
    Duplicate(params_, 0.0f, 3 * pitch);
    Duplicate(params_[13 * pitch], 1.0f, pitch);
    auto c = params_[2 * pitch], sums = params_[14 * pitch];
    bool inScratch = true;
    int32_t active = count, nextWidth = width;
    for (int32_t sweep = 0; sweep < maxSweeps; ++sweep) {
        const bool checkStall = sweep >= 10;
        // Padded rows start at zero and remain zero. Only completed real
        // matrices need masking when the next sweep still has work.
        if (active < count) {
            for (int32_t i = 0; i < pitch; ++i) {
                const int32_t lane = i % width;
                broadcast_.SetValue(i, lane < count && !done[lane] ? 1.0f : 0.0f);
            }
            S2V();  // Publish the per-sweep participation mask to Vector.
            CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ, lanes, repeats, unary);
        }
        Duplicate(sums, 0.0f, pitch);
        if (checkStall) Duplicate(broadcast_, 0.0f, pitch);

        for (int32_t round = 0; round < N - 1; ++round) {
            auto src = inScratch ? trans_ : g_, dst = inScratch ? g_ : trans_;
            auto qs = inScratch ? qScratch : residentQ_, qd = inScratch ? residentQ_ : qScratch;
            if (width == 1) {
                Mul(rNext_, src, src, 2 * panel);
                Mul(rNext_[2 * panel], src, src[panel], panel);
                if constexpr (N == 32) {
                    WholeReduceSum(params_, rNext_, N, 3 * pairs, 1, 1, N / 8);
                } else {
                    for (int32_t j = 0; j < 3; ++j)
                        WholeReduceSum(params_[j * pitch], rNext_[j * panel], N, pairs, 1, 1, N / 8);
                }
            } else {
                // Recompute the two squared norms on the first round only.
                // Intervening rounds need just the cross term.
                for (int32_t j = round == 0 ? 0 : 2; j < 3; ++j) {
                    Mul(rNext_, src[j == 1 ? panel : 0], src[j == 0 ? 0 : panel], panel);
                    auto dstField = params_[j * pitch], chunks = params_[3 * pitch];
                    if constexpr (N == 32) {
                        ReduceResidentOrder32Panel(dstField, rNext_, chunks, rows);
                    } else {
                        BlockReduceSum(r_, rNext_, rows * 3 / 8, 64, 1, 1, 8);
                        Gather(chunks, r_, nextTransposeIdx_, 0, 3 * rows);
                        Add(dstField, chunks, chunks[rows], rows);
                        Add(dstField, dstField, chunks[2 * rows], rows);
                    }
                }
                if (active < count)
                    Select(c, participantMask_, c, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                        lanes, repeats, binary);
            }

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

            if (N == 32 || width <= 2) {
                // t is dead. Broadcast [-sn, cs, sn] together into rNext_.
                Muls(tangent, params_[12 * pitch], -1.0f, lanes, repeats, unary);
                Brcb(rNext_, tangent, static_cast<uint8_t>(3 * pitch / 8), {1, 8});
                auto cs = rNext_[pitch * 8], sn = rNext_[pitch * 16];
                RotateCompact<N>(src, dst, cs, sn, rNext_, width);
                if (computeQ) RotateCompact<N>(qs, qd, cs, sn, rNext_, width);
            } else {
                // Full-width repeats win on 24-column panels of width 4/8.
                // The two expanded planes use at most 2 * 128 * 24 floats.
                auto sn = cos_[pitch * N];
                for (int32_t col = 0; col < N; col += 8)
                    Brcb(cos_[col], params_[11 * pitch], static_cast<uint8_t>(pitch / 4), {N / 8, N});
                if (computeQ)
                    RotateResidentRingShiftPanelsInterleaved(src, src[panel], dst, dst[panel],
                        qs, qs[panel], qd, qd[panel], cos_, sn, pairs, width * N);
                else
                    RotateResidentRingShiftPanel(src, src[panel], dst, dst[panel],
                        cos_, sn, pairs, width * N);
            }
            inScratch = !inScratch;
        }

        VectorToScalar();  // Read all activity counts after the last vector rotation.
        active = 0;
        for (int32_t k = 0; k < count; ++k) {
            if (done[k]) continue;
            int32_t rotations = 0, hard = 0;
            for (int32_t p = 0; p < pairs; ++p) {
                rotations += static_cast<int32_t>(sums.GetValue(p * width + k));
                if (checkStall) hard += static_cast<int32_t>(broadcast_.GetValue(p * width + k));
            }
            if (checkStall && hard == 0) rotations = 0;
            rowSweeps[k] = sweep + 1;
            if (width == 1 && rotations > 0 && rotations <= N && rowSweeps[k] < maxSweeps) {
                auto excess = SingleMaxExcess<N>(inScratch ? trans_ : g_, rNext_, tol);
                VectorToScalar();  // The maximum certifies a complete idle sweep.
                if (excess.GetValue(0) <= 0.0f) {
                    rotations = 0;
                    ++rowSweeps[k];
                }
            }
            sweeps[k] = rowSweeps[k];
            remaining[k] = rotations;
            done[k] = rotations == 0 || rowSweeps[k] >= maxSweeps;
            if (!done[k]) ++active;
        }
        if (active == 0) break;
        nextWidth = NextNarrowWidth(width, active);
        if (nextWidth < width) break;
    }

    auto src = inScratch ? trans_ : g_, dst = inScratch ? g_ : trans_;
    SquareRows<N, false>(dst, src, count, width);
    if (!inScratch) CopyRotationBuffer(g_, dst, N * N * count);
    if (computeQ) {
        auto qs = inScratch ? qScratch : residentQ_, qd = inScratch ? residentQ_ : qScratch;
        SquareRows<N, false>(qd, qs, count, width);
        if (!inScratch) CopyRotationBuffer(residentQ_, qd, N * N * count);
    }
    if (nextWidth < width)
        SolveResidentNarrow<N>(count, nextWidth, N, done, rowSweeps, sweeps,
            hitZero, remaining, 0, maxSweeps, tol, computeQ);
}

}  // namespace batched_gesvdj
