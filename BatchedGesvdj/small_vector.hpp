#pragma once

#include "kernel_operator.h"
#include "small_rotation.hpp"
#include "small_common.hpp"

namespace batched_gesvdj {
using namespace AscendC;

class SmallVector {
public:
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR input, GM_ADDR sigma, GM_ADDR vt,
        GM_ADDR status, GM_ADDR bout, GM_ADDR qout, GM_ADDR profile,
        int32_t rows, int32_t cols, int32_t batch, int32_t d, bool computeQ,
        bool rowPermutation, int32_t order32TailPolicy = 0, int32_t order24ReduceMode = 0)
    {
        rows_ = rows;
        cols_ = cols;
        batch_ = batch;
        d_ = d;
        colsPad_ = SmallPaddedCols(cols_);
        computeQ_ = computeQ;
        rowPermutation_ = rowPermutation;
        order32TailPolicy_ = order32TailPolicy & 3;
        order8Policy_ = (order32TailPolicy >> 18) & 7;
        sweepDiagnostics_ = (order32TailPolicy & 16) != 0;
        batchInitialize_ = (order32TailPolicy & (16 << 11)) != 0;
        profile_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(profile));
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        sigma_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
        // The direct A^T solve may need only the row transform, or
        // the transform and normalized rows.
        emitRows_ = vt != nullptr;
        emitRotated_ = bout != nullptr;
        valuesOnly_ = !emitRows_ && !emitRotated_ && !computeQ;
        if (emitRows_) vt_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vt));
        if (emitRotated_) bout_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bout));
        status_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(status));
        if (computeQ_) {
            qout_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qout));
        }
        rotation_.Init(pipe, d_, colsPad_, order32TailPolicy, order24ReduceMode);
        m2v_ = pipe->FetchEventID(HardEvent::MTE2_V);
        v2s_ = pipe->FetchEventID(HardEvent::V_S);
        s2v_ = pipe->FetchEventID(HardEvent::S_V);
        s2m3_ = pipe->FetchEventID(HardEvent::S_MTE3);
        v2m3_ = pipe->FetchEventID(HardEvent::V_MTE3);
        m3v_ = pipe->FetchEventID(HardEvent::MTE3_V);
        m3s_ = pipe->FetchEventID(HardEvent::MTE3_S);
        m3m2_ = pipe->FetchEventID(HardEvent::MTE3_MTE2);
        outputCtrl_ = rotation_.Params()[2000];
    }

    __aicore__ inline void DrainWrites() { M3S(); }

    template<int32_t SquareOrder = 0>
    __aicore__ inline void RunResidentDirect(int32_t maxSweeps, float tol, bool fixed, int32_t rowReorderSweep)
    {
        const int32_t worker = GetBlockIdx();
        const int32_t width = SmallResidentTailWidth(d_, colsPad_, order8Policy_);
        const int32_t first = SmallDirectResidentWorkerFirst(worker);
        int32_t completedMatrices = 0;
        int32_t completedSweepTotal = 0;
        int32_t completedSweeps = 0;
        int32_t maxRemainingRotations = 0;
        bool allConverged = true;
        uint64_t preparationCycles = 0;
        uint64_t residentCycles = 0;
        uint64_t finalizationCycles = 0;
        int32_t ids[kMaxSmallUbBatchWidth]{};
        int32_t firstSweep[kMaxSmallUbBatchWidth]{};
        int32_t sweeps[kMaxSmallUbBatchWidth]{};
        int32_t converged[kMaxSmallUbBatchWidth]{};
        int32_t remaining[kMaxSmallUbBatchWidth]{};

        for (int32_t base = first; base < batch_;) {
            int32_t count = 0;
            for (int32_t lane = 0; lane < width; ++lane) {
                const int32_t matrix = SmallDirectResidentMatrix(base, lane, batch_);
                if (matrix >= 0) ids[count++] = matrix;
            }
            // Compare only a two-matrix tail with two consecutive Single
            // solves; leave every preceding full panel identical.
            if (d_ == 32 && order32TailPolicy_ == 2 && count == 2) count = 1;
            base += 40 * count;
            if (count == 0) continue;

            uint64_t started = static_cast<uint64_t>(GetSystemCycle());
            InitializeMatrixGroup(ids, count);
            preparationCycles += static_cast<uint64_t>(GetSystemCycle()) - started;
            if (rowReorderSweep == 0) {
                started = static_cast<uint64_t>(GetSystemCycle());
                if constexpr (SquareOrder != 0) {
                    rotation_.SolveSquare<SquareOrder>(count, maxSweeps, tol,
                        computeQ_, sweeps, remaining);
                } else if (rows_ == 1 && !fixed) {
                    // No pair exists. The original row and optional 1x1
                    // identity can go straight to the norm and output step.
                    for (int32_t k = 0; k < count; ++k) sweeps[k] = remaining[k] = 0;
                } else {
                    rotation_.SolveResidentTail(computeQ_, colsPad_,
                        firstSweep, count, 0, maxSweeps, fixed, tol, sweeps, converged,
                        remaining);
                }
                residentCycles += static_cast<uint64_t>(GetSystemCycle()) - started;
                started = static_cast<uint64_t>(GetSystemCycle());
                FinalizeResidentTail(ids, count);
                finalizationCycles += static_cast<uint64_t>(GetSystemCycle()) - started;
                if (sweepDiagnostics_) {
                    for (int32_t k = 0; k < count; ++k) {
                        M3S();
                        auto diagnostic = outputCtrl_.ReinterpretCast<int32_t>();
                        diagnostic.SetValue(0, sweeps[k]);
                        diagnostic.SetValue(1, rows_ == 1 && !fixed ? 0 : rotation_.NarrowStage(k));
                        S2M3();
                        DataCopy(status_[(40 + ids[k]) * 8], outputCtrl_, 8);
                    }
                    M3S();
                }
                for (int32_t k = 0; k < count; ++k) {
                    ++completedMatrices;
                    completedSweepTotal += sweeps[k];
                    completedSweeps = completedSweeps > sweeps[k]
                        ? completedSweeps : sweeps[k];
                    allConverged = allConverged && remaining[k] == 0;
                    maxRemainingRotations = maxRemainingRotations > remaining[k]
                        ? maxRemainingRotations : remaining[k];
                }
            } else {
                RunResidentChunkSweeps(ids, count, maxSweeps, tol, fixed,
                    rowReorderSweep, completedMatrices,
                    completedSweepTotal, completedSweeps, allConverged,
                    maxRemainingRotations, residentCycles,
                    finalizationCycles);
            }
        }

        M3S();
        auto result = outputCtrl_.ReinterpretCast<int32_t>();
        result.SetValue(0, 0);
        result.SetValue(1, 0);
        result.SetValue(2, 0);
        result.SetValue(3, 0);
        S2M3();
        result.SetValue(0, completedSweeps);
        result.SetValue(1, allConverged ? 1 : 0);
        result.SetValue(2, completedMatrices);
        result.SetValue(3, kSmallWorkerDone);
        result.SetValue(4, maxRemainingRotations);
        result.SetValue(5, completedSweepTotal);
        result.SetValue(6, 0);
        result.SetValue(7, 0);
        SetFlag<HardEvent::S_MTE3>(s2m3_);
        WaitFlag<HardEvent::S_MTE3>(s2m3_);
        DataCopy(status_[worker * 8], outputCtrl_, 8);
        SetFlag<HardEvent::MTE3_S>(m3s_);
        WaitFlag<HardEvent::MTE3_S>(m3s_);
        const uint64_t profileCounters[7] = {0, 0, 0, residentCycles, 0,
            preparationCycles, finalizationCycles};
        PublishProfile(SmallAivProfileLine(worker), profileCounters);
    }

    __aicore__ inline void RunResidentChunkSweeps(const int32_t* matrixIds,
        int32_t count, int32_t maxSweeps, float tol, bool fixed,
        int32_t rowReorderSweep, int32_t& completedMatrices,
        int32_t& completedSweepTotal, int32_t& completedSweeps, bool& allConverged,
        int32_t& maxRemainingRotations, uint64_t& residentCycles,
        uint64_t& finalizationCycles)
    {
        int32_t firstSweep[kMaxSmallUbBatchWidth]{};
        int32_t finalSweeps[kMaxSmallUbBatchWidth]{};
        int32_t finalRemaining[kMaxSmallUbBatchWidth]{};
        int32_t stepSweeps[kMaxSmallUbBatchWidth]{};
        int32_t stepConverged[kMaxSmallUbBatchWidth]{};
        int32_t stepRemaining[kMaxSmallUbBatchWidth]{};
        for (int32_t k = 0; k < count; ++k) finalRemaining[k] = -1;

        const int32_t reorderTarget = rowReorderSweep < maxSweeps
            ? rowReorderSweep : maxSweeps;
        uint64_t started = static_cast<uint64_t>(GetSystemCycle());
        rotation_.SolveResidentTail(computeQ_, colsPad_,
            firstSweep, count, 0, reorderTarget, fixed, tol, stepSweeps,
            stepConverged, stepRemaining);
        for (int32_t k = 0; k < count; ++k) {
            finalSweeps[k] = stepSweeps[k];
            finalRemaining[k] = stepRemaining[k];
            if (reorderTarget >= maxSweeps || (!fixed && stepRemaining[k] == 0))
                firstSweep[k] = maxSweeps;
            else
                firstSweep[k] = stepSweeps[k];
        }
        if (rowReorderSweep <= maxSweeps)
            rotation_.SortResidentRows(count, colsPad_, computeQ_);
        residentCycles += static_cast<uint64_t>(GetSystemCycle()) - started;

        bool anyActive = false;
        for (int32_t k = 0; k < count; ++k)
            anyActive = anyActive || firstSweep[k] < maxSweeps;
        if (anyActive) {
            started = static_cast<uint64_t>(GetSystemCycle());
            rotation_.SolveResidentTail(computeQ_, colsPad_,
                firstSweep, count, 0, maxSweeps, fixed, tol, stepSweeps,
                stepConverged, stepRemaining);
            residentCycles += static_cast<uint64_t>(GetSystemCycle()) - started;
            for (int32_t k = 0; k < count; ++k) {
                if (firstSweep[k] >= maxSweeps) continue;
                finalSweeps[k] = stepSweeps[k];
                finalRemaining[k] = stepRemaining[k];
            }
        }

        const uint64_t finishStart = static_cast<uint64_t>(GetSystemCycle());
        FinalizeResidentTail(matrixIds, count);
        finalizationCycles += static_cast<uint64_t>(GetSystemCycle()) - finishStart;
        for (int32_t k = 0; k < count; ++k) {
            ++completedMatrices;
            completedSweepTotal += finalSweeps[k];
            completedSweeps = completedSweeps > finalSweeps[k]
                ? completedSweeps : finalSweeps[k];
            allConverged = allConverged && finalRemaining[k] == 0;
            maxRemainingRotations = maxRemainingRotations > finalRemaining[k]
                ? maxRemainingRotations : finalRemaining[k];
        }
    }

private:
    __aicore__ inline void InitializeMatrixGroup(const int32_t* matrixIds,
        int32_t tailCount)
    {
        if (tailCount <= 0) return;
        auto matrixPanel = rotation_.G();
        auto sortedPanel = rotation_.InitializeSortedB();
        auto tmp = rotation_.Tmp();
        auto scalePanel = rotation_.Params();
        // Tmp2 begins only 512 floats after tmp. A 24x24 or 32x32
        // reduction must not overwrite its own unread input rows.
        // Scales occupy [0,256) at most and batchMax starts at 512.
        auto rowMax = scalePanel[256];
        auto workspace = rotation_.SortScratch();
        const auto layout = SmallSort32Workspace(tailCount);
        auto sortKeys = workspace[layout.keyOffsetFloats];
        auto inputIndices = workspace[layout.inputIndexOffsetFloats]
            .ReinterpretCast<uint32_t>();
        auto sorted = workspace[layout.sortedOffsetFloats];
        auto sortedValues = workspace[layout.valueOffsetFloats];
        auto sortedIndices = workspace[layout.sortedIndexOffsetFloats]
            .ReinterpretCast<uint32_t>();
        const int32_t matrixElems = d_ * colsPad_;
        const auto copyLayout = SmallInitializeRowCopyLayout(rows_, cols_, colsPad_);

        // Batch load: all destinations are disjoint. One V->MTE2 orders
        // zero fill and previous vector reads; one MTE2->V orders all loads.
        // Reductions write one aligned 32-value record per matrix into dead
        // angle fields, beyond scalePanel. V->S publishes every record.
        auto batchMax = rotation_.Params()[512];
        if (batchInitialize_) {
            S2V();
            Duplicate(matrixPanel, 0.0f, tailCount * matrixElems);
            M3M2();
            rotation_.V2M2();
            for (int32_t k = 0; k < tailCount; ++k) {
                DataCopyPad(matrixPanel[k * matrixElems],
                    input_[static_cast<int64_t>(matrixIds[k]) * rows_ * cols_],
                    DataCopyExtParams{copyLayout.blockCount, copyLayout.blockBytes,
                        copyLayout.sourceStrideBlocks, copyLayout.destinationStrideBlocks, 0},
                    DataCopyPadExtParams<float>{true, 0, copyLayout.rightPadding, 0});
            }
            M2V();
            for (int32_t k = 0; k < tailCount; ++k) {
                Abs(sortedPanel[k * matrixElems], matrixPanel[k * matrixElems], matrixElems);
                WholeReduceMax(batchMax[k * 32], sortedPanel[k * matrixElems],
                    colsPad_, rows_, 1, 1, colsPad_ / 8, ReduceOrder::ORDER_ONLY_VALUE);
            }
            V2S();
        }
        // Keep one normalized matrix tile per Sort32 repeat in G_.
        for (int32_t k = 0; k < tailCount; ++k) {
            const int32_t m = matrixIds[k];
            auto matrixUb = matrixPanel[k * matrixElems];
            auto scaleMax = batchInitialize_ ? batchMax[k * 32] : rowMax;
            if (!batchInitialize_) {
            S2V();
            Duplicate(matrixUb, 0.0f, matrixElems);
            M3M2();
            rotation_.V2M2();
            DataCopyPad(matrixUb,
                input_[static_cast<int64_t>(m) * rows_ * cols_],
                DataCopyExtParams{copyLayout.blockCount, copyLayout.blockBytes,
                    copyLayout.sourceStrideBlocks, copyLayout.destinationStrideBlocks, 0},
                DataCopyPadExtParams<float>{true, 0, copyLayout.rightPadding, 0});
            M2V();

            Abs(tmp, matrixUb, matrixElems);
            WholeReduceMax(rowMax, tmp, colsPad_, rows_, 1, 1, colsPad_ / 8,
                ReduceOrder::ORDER_ONLY_VALUE);
            V2S();
            }
            float scale = 0.0f;
            for (int32_t i = 0; i < rows_; ++i) {
                const float value = scaleMax.GetValue(i);
                if (value > scale) scale = value;
            }
            if (scale == 0.0f) scale = 1.0f;

            const float pre = scale < 1e-20f ? 18446744073709551616.0f :
                (scale > 1e20f ? 5.421010862427522e-20f : 1.0f);
            const float inverse = 1.0f / (scale * pre);
            if (pre != 1.0f) Muls(matrixUb, matrixUb, pre, matrixElems);
            Muls(matrixUb, matrixUb, inverse, matrixElems);

            if (rowPermutation_) {
                // A single global scale preserves all relative row norms.
                Mul(tmp, matrixUb, matrixUb, matrixElems);
                WholeReduceSum(rowMax, tmp, colsPad_, rows_, 1, 1, colsPad_ / 8);
                V2S();
                for (int32_t i = 0; i < kSmallSort32Width; ++i) {
                    const int32_t slotClass = SmallRowSortSlotClass(i, rows_, d_);
                    const float key = slotClass == 0 ? rowMax.GetValue(i) :
                        slotClass == 1 ? kSmallRowSortPaddingKey : kSmallSort32FillKey;
                    sortKeys.SetValue(k * kSmallSort32Width + i, key);
                    inputIndices.SetValue(k * kSmallSort32Width + i,
                        static_cast<uint32_t>(i));
                }
            }
            scalePanel[k * 8].SetValue(0, scale);
        }

        if (rowPermutation_) {
            // Sort32 consumes one contiguous 32-key/index record per matrix
            // and emits 32 interleaved key/index pairs; Extract restores both.
            S2V();
            for (int32_t start = 0; start < tailCount; start += 16) {
                const int32_t count = tailCount - start < 16 ? tailCount - start : 16;
                Sort32<float>(sorted[start * 64], sortKeys[start * 32],
                    inputIndices[start * 32], count);
                PipeBarrier<PIPE_V>();
                Extract<float>(sortedValues[start * 32], sortedIndices[start * 32],
                    sorted[start * 64], count);
                PipeBarrier<PIPE_V>();
            }
        }

        V2S();
        // Both dimensions are multiples of eight. The unsorted panel is a
        // disjoint contiguous copy of at most 8192 floats (128 repeats).
        if (!rowPermutation_) {
            CopyRotationBuffer(sortedPanel, matrixPanel, tailCount * matrixElems);
        } else for (int32_t k = 0; k < tailCount; ++k) {
            auto srcMatrix = matrixPanel[k * matrixElems];
            auto dstMatrix = sortedPanel[k * matrixElems];
            for (int32_t row = 0; row < d_; ++row) {
                const uint32_t srcRow = sortedIndices.GetValue(k * kSmallSort32Width + row);
                Copy(dstMatrix[row * colsPad_], srcMatrix[srcRow * colsPad_],
                    static_cast<uint64_t>(colsPad_), 1,
                    {1, 1, static_cast<uint8_t>(colsPad_ / 8),
                        static_cast<uint8_t>(colsPad_ / 8)});
            }
        }

        auto directScales = rotation_.ResidentScales();
        auto directQ = rotation_.ResidentQ();
        for (int32_t k = 0; k < tailCount; ++k)
            directScales.SetValue(k, scalePanel[k * 8].GetValue(0));
        // Interleave [matrix,row,col] -> [row,matrix,col] with one
        // strided Vector instruction per matrix. The repeat strides
        // are in 32-byte blocks. Read all of sortedPanel before its
        // storage may be reused by the identity in directQ.
        const uint8_t srcStep = colsPad_ / 8;
        const uint8_t dstStep = tailCount * srcStep;
        for (int32_t k = 0; k < tailCount; ++k) {
            Copy(matrixPanel[k * colsPad_], sortedPanel[k * matrixElems],
                static_cast<uint64_t>(colsPad_), d_, {1, 1, dstStep, srcStep});
        }
        if (computeQ_) {
            Duplicate(directQ, 0.0f, d_ * d_ * tailCount);
            V2S();  // Finish the vector clear before scalar identity writes.
            for (int32_t row = 0; row < d_; ++row) {
                for (int32_t k = 0; k < tailCount; ++k) {
                    const uint32_t sourceRow = rowPermutation_
                        ? sortedIndices.GetValue(k * kSmallSort32Width + row)
                        : static_cast<uint32_t>(row);
                    directQ[(row * tailCount + k) * d_ + sourceRow]
                        .SetValue(0, 1.0f);
                }
            }
            S2V();  // Publish the permuted diagonal before packing Q.
        }
    }

    // A conditional result may still execute a speculative scalar divide.
    // Select BOTH operands first so exact zero rows execute 0 / 1.
    // Positive norms come from FP32 square roots, hence the reciprocal
    // stays finite even for the smallest positive squared norm.
    __aicore__ inline float RightRowScale(float norm)
    {
        const float numerator = norm > 0.0f ? 1.0f : 0.0f;
        const float denominator = norm > 0.0f ? norm : 1.0f;
        return numerator / denominator;
    }

    __aicore__ inline void FinalizeResidentTail(const int32_t* matrixIds,
        int32_t tailCount)
    {
        if (tailCount <= 0) return;
        auto matrixRows = rotation_.G();
        auto qRows = rotation_.ResidentQ();
        auto residentScaleValues = rotation_.ResidentScales();
        auto scalar = rotation_.Params();
        LocalTensor<float> bOutUb, vtOutUb;
        rotation_.FinalizeResidentWorksets(bOutUb, vtOutUb);

        const int32_t totalRows = rows_ * tailCount;
        const int32_t totalPad = ((totalRows + 7) / 8) * 8;
        auto normBuf = scalar;
        auto bScaleBuf = scalar[256];
        auto vtScaleBuf = scalar[512];
        auto sigmaBuf = scalar[768];

        Mul(bOutUb, matrixRows, matrixRows, totalRows * colsPad_);
        for (int32_t rowStart = 0; rowStart < totalRows; rowStart += 128) {
            const int32_t cnt = (totalRows - rowStart) < 128
                ? (totalRows - rowStart) : 128;
            WholeReduceSum(normBuf[rowStart], bOutUb[rowStart * colsPad_],
                colsPad_, cnt, 1, 1, colsPad_ / 8);
        }
        Maxs(normBuf, normBuf, 0.0f, totalRows);
        Sqrt(normBuf, normBuf, totalRows);

        rotation_.V2S();
        if (!emitRows_) {
            // Norms are interleaved by row and lane. Repack the same
            // scaled values as the full path, without forming B or Vt.
            for (int32_t k = 0; k < tailCount; ++k) {
                const float scale = residentScaleValues.GetValue(k);
                for (int32_t i = 0; i < rows_; ++i)
                    sigmaBuf.SetValue(k * 32 + i, normBuf.GetValue(i * tailCount + k) * scale);
            }
            if (computeQ_) V2M3();
            S2M3();
            const uint32_t bytes = rows_ * sizeof(float);
            const uint32_t gap = tailCount * (d_ / 8) - (bytes + 31) / 32;
            for (int32_t k = 0; k < tailCount; ++k) {
                const int64_t offset = static_cast<int64_t>(matrixIds[k]) * rows_;
                DataCopyPad(sigma_[offset], sigmaBuf[k * 32],
                    DataCopyExtParams{1, bytes, 0, 0, 0});
                if (computeQ_) {
                    DataCopyPad(qout_[offset * rows_], qRows[k * d_],
                        DataCopyExtParams{static_cast<uint16_t>(rows_), bytes, gap, 0, 0});
                }
            }
            M3V();
            DrainWrites();
            return;
        }
        for (int32_t k = 0; k < tailCount; ++k) {
            const float scale = residentScaleValues.GetValue(k);
            // Emit a direction for every positive computed norm. A rank
            // cutoff would drop nonzero Vt rows while still returning sigma.
            for (int32_t i = 0; i < rows_; ++i) {
                const int32_t r = i * tailCount + k;
                const float norm = normBuf[r].GetValue(0);
                sigmaBuf[k * 32 + i].SetValue(0, norm * scale);
                bScaleBuf[r].SetValue(0, scale);
                vtScaleBuf[r].SetValue(0, RightRowScale(norm));
            }
        }
        S2V();
        const uint8_t brcbRep = static_cast<uint8_t>(totalPad / 8);
        const BrcbRepeatParams columnRepeat{static_cast<uint16_t>(colsPad_ / 8),
            static_cast<uint16_t>(colsPad_)};
        if (emitRotated_) {
            for (int32_t colBlk = 0; colBlk < colsPad_; colBlk += 8)
                Brcb(vtOutUb[colBlk], bScaleBuf, brcbRep, columnRepeat);
            Mul(bOutUb, matrixRows, vtOutUb, totalRows * colsPad_);
        }
        for (int32_t colBlk = 0; colBlk < colsPad_; colBlk += 8) {
            Brcb(vtOutUb[colBlk], vtScaleBuf, brcbRep, columnRepeat);
        }
        Mul(vtOutUb, matrixRows, vtOutUb, totalRows * colsPad_);

        V2M3();
        S2M3();
        const uint16_t rowBlockCount = static_cast<uint16_t>(rows_);
        const uint32_t rowBytes = static_cast<uint32_t>(cols_ * sizeof(float));
        const uint32_t rowUbBlocks = (rowBytes + 31) / 32;
        const uint32_t rowSrcStride = static_cast<uint32_t>(tailCount * (colsPad_ / 8) - rowUbBlocks);
        const uint32_t sigmaBytes = static_cast<uint32_t>(rows_ * sizeof(float));
        const uint32_t qBytes = static_cast<uint32_t>(rows_ * sizeof(float));
        const uint32_t qUbBlocks = (qBytes + 31) / 32;
        const uint32_t qSrcStride = static_cast<uint32_t>(tailCount * (d_ / 8) - qUbBlocks);

        for (int32_t k = 0; k < tailCount; ++k) {
            const int64_t m = matrixIds[k];
            if (emitRotated_)
                DataCopyPad(bout_[m * rows_ * cols_], bOutUb[k * colsPad_],
                    DataCopyExtParams{rowBlockCount, rowBytes, rowSrcStride, 0, 0});
            DataCopyPad(vt_[m * rows_ * cols_], vtOutUb[k * colsPad_],
                DataCopyExtParams{rowBlockCount, rowBytes, rowSrcStride, 0, 0});
            DataCopyPad(sigma_[m * rows_], sigmaBuf[k * 32],
                DataCopyExtParams{1, sigmaBytes, 0, 0, 0});
            if (computeQ_) {
                DataCopyPad(qout_[m * rows_ * rows_], qRows[k * d_],
                    DataCopyExtParams{rowBlockCount, qBytes, qSrcStride, 0, 0});
            }
        }
        M3V();
        DrainWrites();
    }

    __aicore__ inline void M2V() { SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_); }
    __aicore__ inline void V2S() { SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_); }
    __aicore__ inline void S2V() { SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_); }
    __aicore__ inline void S2M3() { SetFlag<HardEvent::S_MTE3>(s2m3_); WaitFlag<HardEvent::S_MTE3>(s2m3_); }
    __aicore__ inline void V2M3() { SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_); }
    __aicore__ inline void M3V() { SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_); }
    __aicore__ inline void M3S() { SetFlag<HardEvent::MTE3_S>(m3s_); WaitFlag<HardEvent::MTE3_S>(m3s_); }
    __aicore__ inline void M3M2() { SetFlag<HardEvent::MTE3_MTE2>(m3m2_); WaitFlag<HardEvent::MTE3_MTE2>(m3m2_); }

    __aicore__ inline void PublishProfile(int32_t profileLine,
        const uint64_t* counters)
    {
        auto address = profile_[static_cast<int64_t>(profileLine) * 8];
        for (int32_t word = 0; word < 7; ++word)
            address.SetValue(word, static_cast<int64_t>(counters[word]));
        address.SetValue(7, 0);
        DataSyncBarrier<MemDsbT::DDR>();
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(address);
        DataSyncBarrier<MemDsbT::DDR>();
    }

    GlobalTensor<int64_t> profile_;
    SmallRotation rotation_;
    GlobalTensor<float> input_, sigma_, vt_, qout_;
    GlobalTensor<float> bout_;
    GlobalTensor<float> status_;
    LocalTensor<float> outputCtrl_;
    int32_t rows_, cols_, batch_, d_, colsPad_, maxBatch_ = 0;
    int32_t order32TailPolicy_ = 0, order8Policy_ = 0;
    bool sweepDiagnostics_ = false;
    bool batchInitialize_ = false;
    int32_t m2v_, v2s_, s2v_, s2m3_, v2m3_, m3v_, m3s_, m3m2_;
    bool computeQ_, rowPermutation_, valuesOnly_, emitRows_, emitRotated_;
};

}  // namespace batched_gesvdj
