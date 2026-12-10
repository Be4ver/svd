#pragma once

#include "kernel_operator.h"
#include "rotation_angles.hpp"
#include "rotation_copy.hpp"
#include "rotation_prepare.hpp"
#include "small_path_contract.hpp"
#include "order32_transpose.hpp"

namespace batched_gesvdj {
using namespace AscendC;
constexpr int32_t kResidentNormRefreshPeriod = 31;

// AIV solver for order-8/16/24/32 small matrices. The first four worksets are
// matrix-major G, R, transpose scratch and R ping-pong. During UB tail the
// order-specific worksets are reused for B, Q, and coefficient panels.
class SmallRotation {
public:
    __aicore__ inline void Init(TPipe* pipe, int32_t d, int32_t colsPad,
        int32_t order32TailPolicy = 0, int32_t order24ReduceMode = 0)
    {
        d_ = d;
        colsPad_ = colsPad;
        order32TailPolicy_ = order32TailPolicy & 3;
        order8Policy_ = (order32TailPolicy >> 18) & 7;
        narrowPolicy_ = (order32TailPolicy >> 2) & 3;
        deRijkSweeps_ = (order32TailPolicy >> 5) & 7;
        microPolicy_ = (order32TailPolicy >> 11) & 127;
        earlyThreshold_ = (order32TailPolicy >> 8) & 7;
        narrowDiagnostics_ = (order32TailPolicy & 16) != 0;
        order24ReduceMode_ = order24ReduceMode;
        capacity_ = SmallUbBatchWidth(d);
        pairs_ = d / 2;
        matrixFloats_ = d * d;
        const int32_t worksetColumns = d_ == 24 ? 32 : d_;
        worksetFloats_ = capacity_ * d_ * worksetColumns;
        pivotStride_ = ((pairs_ + 7) / 8) * 8;
        angleStride_ = capacity_ * pivotStride_;
        residentCapacity_ = SmallResidentTailWidth(d_, colsPad_, order8Policy_);
        residentBSize_ = d_ * residentCapacity_ * 32;
        static_assert(SmallResidentOrder8LayoutFitsUb(), "Order8 UB overlaps");
        pipe->InitBuffer(buf_, 184 * 1024);
        auto memory = buf_.Get<float>();
        auto indices = memory.ReinterpretCast<uint32_t>();
        memory_ = memory;
        g_ = memory;
        if (d_ == 24) {
            const int32_t residentQFloats = d_ * d_ * residentCapacity_;
            residentQ_ = memory[SmallResidentOrder24RequiredFloats() - residentQFloats];
        } else if (d_ == 8) {
            residentQ_ = memory[4096];
        } else {
            residentQ_ = g_[residentBSize_];
        }
        r_ = memory[worksetFloats_];
        trans_ = memory[2 * worksetFloats_];
        rNext_ = memory[3 * worksetFloats_];
        const int32_t worksetEnd = 4 * worksetFloats_;
        tmp_ = memory[worksetEnd];
        tmp2_ = memory[worksetEnd + 512];
        // The 32x32 path keeps both full-K coefficient planes in rNext_. The
        // gather index builder reuses that workset, so coefficients are
        // rebroadcast before each rotation after a gather.
        if (d_ == 32) {
            cos_ = rNext_[SmallGramCoefficientPlaneRange(32, 0).begin];
            sin_ = rNext_[SmallGramCoefficientPlaneRange(32, 1).begin];
            order32QPanelB_ = memory[SmallResidentOrder32QPanelBufferStartFloats()];
        } else if (d_ == 24) {
            cos_ = rNext_;
            sin_ = rNext_[SmallResidentPanelFloats(24, 8, 32)];
        } else {
            cos_ = memory[worksetEnd + 1024];
            sin_ = memory[worksetEnd + 3072];
        }
        broadcast_ = d_ == 32
            ? memory[SmallResidentOrder32BroadcastStartFloats()]
            : memory[worksetEnd + 5120];
        const int32_t angleStart = worksetEnd + 5632;
        params_ = memory[d_ == 32
            ? SmallResidentOrder32ParamsStartFloats() : angleStart];
        const int32_t maskFloats = 3 * capacity_ * 64 / sizeof(float);
        auto angleBytes = params_[16 * angleStride_].ReinterpretCast<uint8_t>();
        activeMask_ = angleBytes;
        signMask_ = angleBytes[capacity_ * 64];
        participantMask_ = angleBytes[2 * capacity_ * 64];
        const int32_t mapStart = angleStart + 16 * angleStride_ + maskFloats;
        transposeIdx_ = indices[mapStart];
        nextTransposeIdx_ = indices[mapStart + 1024];
        nextRowIdx_ = indices[mapStart + 2048];
        aIdx_ = indices[mapStart + 3072];
        bIdx_ = indices[mapStart + 3088];
        cIdx_ = indices[mapStart + 3104];
        identityMask_ = memory[mapStart + 3120].ReinterpretCast<uint8_t>();
        sortScratch_ = memory[mapStart + 3152];
        if (d_ == 32) {
            const int32_t panelMapStart = SmallResidentOrder32LiveEndFloats();
            aIdx_ = indices[panelMapStart];
            bIdx_ = indices[panelMapStart + 128];
            cIdx_ = indices[panelMapStart + 256];
            identityMask_ = memory[panelMapStart + 384].ReinterpretCast<uint8_t>();
            sortScratch_ = memory[SmallSort32ScratchStartFloats(32)];
        }

        static_assert(4 * 8 * 32 * 32 + 5632 + 16 * 8 * 16 +
            (3 * 8 * 64) / sizeof(float) + 3376 <= 184 * 1024 / sizeof(float),
            "small Jacobi UB worksets and maps exceed the 184 KiB budget");
        static_assert(SmallGramCoefficientPlaneRange(32, 0).begin == 0 &&
            SmallGramCoefficientPlaneRange(32, 0).end == 4096 &&
            SmallGramCoefficientPlaneRange(32, 1).begin == 4096 &&
            SmallGramCoefficientPlaneRange(32, 1).end == 8192 &&
            SmallGramCoefficientPlaneRange(32, 0).end <=
                SmallGramCoefficientPlaneRange(32, 1).begin &&
            SmallGramCoefficientPlaneRange(32, 1).end <= 8 * 32 * 32,
            "order-32 coefficient planes must fit within the rNext workset");
        static_assert(SmallGramRotateScratchRange(32).begin == 0 &&
            SmallGramRotateScratchRange(32).end == 512 &&
            SmallGramRotateScratchRange(32).end <= 8 * 64,
            "order-32 rotate scratch must fit within tmp_");
        static_assert(SmallSort32UbRequiredFloats(8, 16) <= 184 * 1024 / sizeof(float) &&
            SmallSort32UbRequiredFloats(16, 16) <= 184 * 1024 / sizeof(float) &&
            SmallResidentOrder24RequiredFloats() <= 184 * 1024 / sizeof(float) &&
            SmallResidentOrder32LiveEndFloats() <= 184 * 1024 / sizeof(float) &&
            SmallResidentOrder16NormCacheStartFloats() +
                SmallResidentOrder16NormCacheFloats() <=
                SmallResidentOrder16BroadcastStartFloats() &&
            SmallSort32UbRequiredFloats(32, 8) <= 184 * 1024 / sizeof(float),
            "Sort32 row-preprocessing workspace exceeds the 184 KiB UB allocation");
        static_assert(SmallGramCoefficientPlaneRange(32, 0).begin % 8 == 0 &&
            SmallGramCoefficientPlaneRange(32, 0).end % 8 == 0 &&
            SmallGramCoefficientPlaneRange(32, 1).begin % 8 == 0 &&
            SmallGramCoefficientPlaneRange(32, 1).end % 8 == 0 &&
            SmallGramRotateScratchRange(32).begin % 8 == 0 &&
            SmallGramRotateScratchRange(32).end % 8 == 0 &&
            SmallGramRotateChunkCount(32) == 8 &&
            SmallGramRotateChunkElements(32, 0) % 8 == 0 &&
            SmallGramRotateChunkElements(32, 7) % 8 == 0 &&
            (4 * 8 * 32 * 32) % 8 == 0,
            "order-32 coefficient and scratch ranges must be vector aligned");
        prepared_ = false;
        gramMapsValid_ = false;
        m2v_ = pipe->FetchEventID(HardEvent::MTE2_V);
        v2m2_ = pipe->FetchEventID(HardEvent::V_MTE2);
        v2s_ = pipe->FetchEventID(HardEvent::V_S);
        s2v_ = pipe->FetchEventID(HardEvent::S_V);
        v2m3_ = pipe->FetchEventID(HardEvent::V_MTE3);
        m3v_ = pipe->FetchEventID(HardEvent::MTE3_V);
        m2s_ = pipe->FetchEventID(HardEvent::MTE2_S);
        m3m2_ = pipe->FetchEventID(HardEvent::MTE3_MTE2);
        m3s_ = pipe->FetchEventID(HardEvent::MTE3_S);
    }

    __aicore__ inline void LoadGramBatch(GlobalTensor<float> gram,
        const int32_t* slots, int32_t count)
    {
        if (!prepared_ && d_ != 24) Prepare();
        M3M2();
        SetFlag<HardEvent::V_MTE2>(v2m2_);
        WaitFlag<HardEvent::V_MTE2>(v2m2_);
        for (int32_t i = 0; i < count; ++i)
            DataCopy(g_[i * matrixFloats_],
                gram[static_cast<int64_t>(slots[i]) * matrixFloats_], matrixFloats_);
        SetFlag<HardEvent::MTE2_V>(m2v_);
        WaitFlag<HardEvent::MTE2_V>(m2v_);
    }

    // Solves one complete cyclic Gram sweep for up to the resident width.
    // activeCounts[i] is the number of distinct pivot directions active at
    // least once in that sweep, not merely an any-active bit.
    __aicore__ inline void RunQueueGramBatch(GlobalTensor<float> rotations,
        const int32_t* slots, int32_t count, int32_t sweeps, float tol,
        int32_t* activeCounts)
    {
        if (d_ == 32) {
            RunQueueGramOrder32(rotations, slots, count, sweeps, tol, activeCounts);
            return;
        }
        const int32_t repeat = count;
        const int32_t matrixSize = matrixFloats_;
        if (!prepared_) Prepare();
        for (int32_t i = 0; i < repeat; ++i) {
            Duplicate(r_[i * matrixSize], 1.0f, matrixSize);
            Select(r_[i * matrixSize], identityMask_, r_[i * matrixSize], 0.0f,
                SELMODE::VSEL_TENSOR_SCALAR_MODE, matrixSize);
        }
        Duplicate(params_[14 * angleStride_], 0.0f, pivotStride_, repeat, 1,
            pivotStride_ / 8);
        for (int32_t sweep = 0; sweep < sweeps; ++sweep) {
          for (int32_t round = 0; round < d_ - 1; ++round) {
            BatchAngles(tol, repeat);
            if (repeat == 1) {
                BroadcastRows(cos_, params_[11 * angleStride_], pairs_, d_);
                BroadcastRows(sin_, params_[12 * angleStride_], pairs_, d_);
                RotateRowsBatchSingle(trans_, g_);
                Gather(g_, trans_, transposeIdx_, 0, matrixSize);
                RotateRowsBatchSingle(trans_, g_);
                Gather(g_, trans_, nextTransposeIdx_, 0, matrixSize);
                if (d_ == 32) {
                    RotateRowsBatchSingle(trans_, r_);
                    Gather(r_, trans_, nextRowIdx_, 0, matrixSize);
                } else {
                    RotateRowsBatchSingle(rNext_, r_);
                    Gather(r_, rNext_, nextRowIdx_, 0, matrixSize);
                }
            } else {
                const int32_t groupWidth = SmallGramRotateRepeatGroupWidth(d_);
                const int32_t groups = SmallGramRepeatGroupCount(repeat, d_);
                // Coefficients stay live for all three updates in this round.
                // Order 32 uses per-matrix gathers below because its expanded
                // coefficient planes occupy the usual gather-index workset.
                for (int32_t group = 0; group < groups; ++group) {
                    const int32_t matrix = group * groupWidth;
                    const int32_t groupSize = SmallGramRepeatGroupSize(repeat, group, d_);
                    BroadcastRotationGroup(matrix, groupSize);
                }
                for (int32_t group = 0; group < groups; ++group) {
                    const int32_t matrix = group * groupWidth;
                    const int32_t groupSize = SmallGramRepeatGroupSize(repeat, group, d_);
                    const int32_t matrixOffset = matrix * matrixSize;
                    RotateRowsBatch(trans_[matrixOffset], g_[matrixOffset],
                        cos_, sin_, groupSize);
                }
                GatherGramBatch(g_, trans_, transposeIdx_, repeat, matrixSize);
                for (int32_t group = 0; group < groups; ++group) {
                    const int32_t matrix = group * groupWidth;
                    const int32_t groupSize = SmallGramRepeatGroupSize(repeat, group, d_);
                    const int32_t matrixOffset = matrix * matrixSize;
                    RotateRowsBatch(trans_[matrixOffset], g_[matrixOffset],
                        cos_, sin_, groupSize);
                }
                GatherGramBatch(g_, trans_, nextTransposeIdx_, repeat, matrixSize);
                for (int32_t group = 0; group < groups; ++group) {
                    const int32_t matrix = group * matrixSize;
                    const int32_t groupSize = SmallGramRepeatGroupSize(repeat,
                        group, d_);
                    RotateRowsBatch(trans_[matrix], r_[matrix], cos_, sin_, groupSize);
                }
                GatherGramBatch(r_, trans_, nextRowIdx_, repeat, matrixSize);
            }
          }
        }

        WholeReduceSum(params_[32], params_[14 * angleStride_], pivotStride_, repeat, 1, 1,
            pivotStride_ / 8);
        VectorToScalar();
        for (int32_t i = 0; i < repeat; ++i)
            activeCounts[i] = static_cast<int32_t>(params_[32].GetValue(i) + 0.5f);
        SetFlag<HardEvent::S_V>(s2v_);
        WaitFlag<HardEvent::S_V>(s2v_);

        // Unit-length Newton correction, independently for each Gram.
        for (int32_t i = 0; i < repeat; ++i) {
            Mul(trans_[i * matrixSize], r_[i * matrixSize], r_[i * matrixSize], matrixSize);
            WholeReduceSum(params_[i * d_], trans_[i * matrixSize], d_, d_, 1, 1, d_ / 8);
            Muls(params_[i * d_], params_[i * d_], -0.5f, d_);
            Adds(params_[i * d_], params_[i * d_], 1.5f, d_);
            BroadcastRows(g_[i * matrixSize], params_[i * d_], d_, d_);
            Mul(r_[i * matrixSize], r_[i * matrixSize], g_[i * matrixSize], matrixSize);
        }
        SetFlag<HardEvent::V_MTE3>(v2m3_);
        WaitFlag<HardEvent::V_MTE3>(v2m3_);
        for (int32_t i = 0; i < repeat; ++i)
            DataCopy(rotations[static_cast<int64_t>(slots[i]) * matrixSize],
                r_[i * matrixSize], matrixSize);
        SetFlag<HardEvent::MTE3_V>(m3v_);
        WaitFlag<HardEvent::MTE3_V>(m3v_);
    }

    // Direct one-sided Jacobi tail. Matrix rows are packed into cyclic
    // disjoint pivot panels so all pairs and resident matrices share vector
    // reductions, angle math, Brcb broadcasts, and full-panel Givens updates.
    __aicore__ inline void SolveResidentTail(GlobalTensor<float> matrix,
        GlobalTensor<float> q, bool computeQ, int32_t colsPad,
        const int32_t* matrixIds, const int32_t* firstSweep, int32_t count,
        int32_t minSweeps, int32_t maxSweeps, bool fixed, float tol, int32_t* completed,
        int32_t* converged, int32_t* remainingRotations, bool residentInput = false)
    {
        if (!prepared_) Prepare();
        if (narrowDiagnostics_) for (int32_t lane = 0; lane < count; ++lane) narrowStages_[lane] = 0;
        const int32_t tailCount = count < residentCapacity_ ? count : residentCapacity_;
        const int32_t kPad = SmallResidentPaddedWidth(d_, tailCount, order32TailPolicy_, order8Policy_);
        bool done[kMaxSmallUbBatchWidth]{};
        bool hitZero[kMaxSmallUbBatchWidth]{};
        int32_t rowSweeps[kMaxSmallUbBatchWidth]{};
        for (int32_t k = 0; k < tailCount; ++k) {
            rowSweeps[k] = firstSweep[k];
            completed[k] = firstSweep[k];
            converged[k] = 0;
            remainingRotations[k] = -1;
            if (maxSweeps - firstSweep[k] <= 0) done[k] = true;
        }

        if (!residentInput) {
            M3M2();
            SetFlag<HardEvent::V_MTE2>(v2m2_);
            WaitFlag<HardEvent::V_MTE2>(v2m2_);
            if (d_ == 32) {
                // Load each matrix contiguously. The two staging worksets are
                // dead until the solver packs B/Q into cyclic panels below.
                for (int32_t k = 0; k < tailCount; ++k) {
                    DataCopy(trans_[k * d_ * colsPad],
                        matrix[static_cast<int64_t>(matrixIds[k]) * d_ * colsPad],
                        d_ * colsPad);
                    if (computeQ)
                        DataCopy(rNext_[k * d_ * d_],
                            q[static_cast<int64_t>(matrixIds[k]) * d_ * d_], d_ * d_);
                }
            } else for (int32_t row = 0; row < d_; ++row) {
                for (int32_t k = 0; k < tailCount; ++k) {
                    const int64_t src = static_cast<int64_t>(matrixIds[k]) * d_ * colsPad +
                        static_cast<int64_t>(row) * colsPad;
                    DataCopy(g_[(row * tailCount + k) * colsPad], matrix[src], colsPad);
                    if (computeQ) {
                        const int64_t qsrc = static_cast<int64_t>(matrixIds[k]) * d_ * d_ +
                            static_cast<int64_t>(row) * d_;
                        DataCopy(residentQ_[(row * tailCount + k) * d_], q[qsrc], d_);
                    }
                }
            }
            SetFlag<HardEvent::MTE2_V>(m2v_);
            WaitFlag<HardEvent::MTE2_V>(m2v_);
            if (d_ == 32) {
                for (int32_t row = 0; row < d_; ++row) {
                    Copy(g_[row * tailCount * colsPad], trans_[row * colsPad],
                        static_cast<uint64_t>(colsPad), static_cast<uint8_t>(tailCount),
                        {1, 1, static_cast<uint8_t>(colsPad / 8),
                            static_cast<uint8_t>(d_ * colsPad / 8)});
                    if (computeQ)
                        Copy(residentQ_[row * tailCount * d_], rNext_[row * d_],
                            uint64_t(32), static_cast<uint8_t>(tailCount), {1, 1, 4, 128});
                }
            }
        }

        if (d_ == 32) {
            SolveResidentTailOrder32(tailCount, kPad, colsPad, done, rowSweeps,
                completed, hitZero, remainingRotations, minSweeps, maxSweeps,
                fixed, tol, computeQ);
        } else if (d_ == 24) {
            SolveResidentTailOrder24(tailCount, kPad, colsPad, done, rowSweeps,
                completed, hitZero, remainingRotations, minSweeps, maxSweeps,
                fixed, tol, computeQ);
        } else if (d_ == 16) {
            SolveResidentTailOrder16(tailCount, kPad, colsPad, done, rowSweeps,
                completed, hitZero, remainingRotations, minSweeps, maxSweeps,
                fixed, tol, computeQ);
        } else {
            SolveResidentTailOrder8(tailCount, kPad, colsPad, done, rowSweeps,
                completed, hitZero, remainingRotations, minSweeps, maxSweeps,
                fixed, tol, computeQ);
        }

        for (int32_t k = 0; k < tailCount; ++k)
            converged[k] = hitZero[k];
    }

    __aicore__ inline int32_t NarrowStage(int32_t lane) { return narrowStages_[lane]; }
    __aicore__ inline LocalTensor<float> G() { return g_; }
    __aicore__ inline LocalTensor<float> ResidentQ() { return residentQ_; }
    __aicore__ inline void SortResidentRows(int32_t tailCount, int32_t colsPad,
        bool computeQ)
    {
        if ((d_ != 24 && d_ != 32) || tailCount < 1 || tailCount > 8) return;
        const int32_t rowCount = tailCount * d_;
        const int32_t bElements = rowCount * colsPad;
        const int32_t qElements = rowCount * d_;
        auto products = rNext_;
        auto norm2 = params_;
        Mul(products, g_, g_, bElements);
        for (int32_t rowStart = 0; rowStart < rowCount; rowStart += 128) {
            const int32_t count = rowCount - rowStart < 128
                ? rowCount - rowStart : 128;
            WholeReduceSum(norm2[rowStart], products[rowStart * colsPad],
                colsPad, count, 1, 1, colsPad / 8);
        }
        VectorToScalar();

        const SmallSort32WorkspaceLayout layout = SmallSort32Workspace(tailCount);
        auto sortKeys = sortScratch_[layout.keyOffsetFloats];
        auto inputIndices = sortScratch_[layout.inputIndexOffsetFloats]
            .ReinterpretCast<uint32_t>();
        auto sorted = sortScratch_[layout.sortedOffsetFloats];
        auto sortedValues = sortScratch_[layout.valueOffsetFloats];
        auto sortedIndices = sortScratch_[layout.sortedIndexOffsetFloats]
            .ReinterpretCast<uint32_t>();
        for (int32_t matrix = 0; matrix < tailCount; ++matrix) {
            for (int32_t row = 0; row < kSmallSort32Width; ++row) {
                const int32_t slotClass = SmallRowSortSlotClass(row, d_, d_);
                const float key = slotClass == 0
                    ? norm2.GetValue(row * tailCount + matrix)
                    : slotClass == 1 ? kSmallRowSortPaddingKey : kSmallSort32FillKey;
                sortKeys.SetValue(matrix * kSmallSort32Width + row, key);
                inputIndices.SetValue(matrix * kSmallSort32Width + row,
                    static_cast<uint32_t>(row));
            }
        }
        S2V();
        Sort32<float>(sorted, sortKeys, inputIndices, tailCount);
        PipeBarrier<PIPE_V>();
        Extract<float>(sortedValues, sortedIndices, sorted, tailCount);
        PipeBarrier<PIPE_V>();

        const uint16_t bRepeatBlocks = static_cast<uint16_t>(colsPad / 8);
        for (int32_t row = 0; row < d_; ++row) {
            for (int32_t matrix = 0; matrix < tailCount; ++matrix) {
                const uint32_t sourceRow = sortedIndices.GetValue(
                    matrix * kSmallSort32Width + row);
                const int32_t output = (row * tailCount + matrix) * colsPad;
                const int32_t source = (sourceRow * tailCount + matrix) * colsPad;
                Copy(trans_[output], g_[source], static_cast<uint64_t>(colsPad), 1,
                    {1, 1, bRepeatBlocks, bRepeatBlocks});
            }
        }
        PipeBarrier<PIPE_V>();
        CopyRotationBuffer(g_, trans_, bElements);

        if (computeQ) {
            LocalTensor<float> qSorted = d_ == 32
                ? order32QPanelB_ : sortScratch_[layout.totalFloats];
            const uint16_t qRepeatBlocks = static_cast<uint16_t>(d_ / 8);
            for (int32_t row = 0; row < d_; ++row) {
                for (int32_t matrix = 0; matrix < tailCount; ++matrix) {
                    const uint32_t sourceRow = sortedIndices.GetValue(
                        matrix * kSmallSort32Width + row);
                    const int32_t output = (row * tailCount + matrix) * d_;
                    const int32_t source = (sourceRow * tailCount + matrix) * d_;
                    Copy(qSorted[output], residentQ_[source],
                        static_cast<uint64_t>(d_), 1,
                        {1, 1, qRepeatBlocks, qRepeatBlocks});
                }
            }
            PipeBarrier<PIPE_V>();
            CopyRotationBuffer(residentQ_, qSorted, qElements);
        }
    }
    __aicore__ inline LocalTensor<float> InitializeSortedB()
    { return d_ == 24 ? trans_ : residentQ_; }
    __aicore__ inline void FinalizeResidentWorksets(LocalTensor<float>& bOut,
        LocalTensor<float>& vtOut)
    {
        if (d_ == 32) {
            bOut = trans_;
            vtOut = rNext_;
        } else if (d_ == 24) {
            bOut = sortScratch_;
            vtOut = trans_;
        } else if (d_ == 16) {
            bOut = memory_[28208];
            vtOut = memory_[36400];
        } else {
            bOut = memory_[22832];
            vtOut = memory_[26928];
        }
    }
    __aicore__ inline LocalTensor<float> R() { return r_; }
    __aicore__ inline LocalTensor<float> Trans() { return trans_; }
    __aicore__ inline LocalTensor<float> Params() { return params_; }
    __aicore__ inline LocalTensor<float> Tmp() { return tmp_; }
    __aicore__ inline LocalTensor<float> Tmp2() { return tmp2_; }
    __aicore__ inline LocalTensor<float> ResidentScales()
    { return memory_[SmallResidentDirectScaleStartFloats(d_)]; }
    __aicore__ inline LocalTensor<float> SortScratch() { return sortScratch_; }
    __aicore__ inline void M2V() { SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_); }
    __aicore__ inline void V2M2() { SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_); }
    __aicore__ inline void V2M3() { SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_); }
    __aicore__ inline void M3V() { SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_); }
    __aicore__ inline void M2S() { SetFlag<HardEvent::MTE2_S>(m2s_); WaitFlag<HardEvent::MTE2_S>(m2s_); }
    __aicore__ inline void V2S() { VectorToScalar(); }
    __aicore__ inline void S2V() { SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_); }
    __aicore__ inline void M3M2() { SetFlag<HardEvent::MTE3_MTE2>(m3m2_); WaitFlag<HardEvent::MTE3_MTE2>(m3m2_); }
    __aicore__ inline void DrainMTE3() { SetFlag<HardEvent::MTE3_S>(m3s_); WaitFlag<HardEvent::MTE3_S>(m3s_); }
    __aicore__ inline void SkipPrepareForResident() { prepared_ = true; }

private:
    __aicore__ inline void BroadcastGramOrder32(LocalTensor<float> cosine,
        LocalTensor<float> sine)
    {
        for (int32_t col = 0; col < 32; col += 8) {
            Brcb(cosine[col], params_[11 * 128], 16, {4, 32});
            Brcb(sine[col], params_[12 * 128], 16, {4, 32});
        }
    }

    // All rotations operate on full [U,V] panels. The two G transposes retain
    // both sides of J G J^T, including any FP32 asymmetry in the Cube result.
    // Q-B is dead during Gram, so it holds the two coefficient planes here.
    __aicore__ inline void RunQueueGramOrder32(GlobalTensor<float> rotations,
        const int32_t* slots, int32_t count, int32_t sweeps, float tol,
        int32_t* activeCounts)
    {
        if (!prepared_ || !gramMapsValid_) Prepare();
        if (count < 8) Duplicate(trans_, 0.0f, 8192);
        for (int32_t row = 0; row < 32; ++row)
            Copy(trans_[row * 256], g_[row * 32], uint64_t(32),
                static_cast<uint8_t>(count), {1, 1, 4, 128});
        Duplicate(r_, 0.0f, 8192);
        VectorToScalar();
        for (int32_t row = 0; row < 32; ++row)
            for (int32_t lane = 0; lane < 8; ++lane)
                r_.SetValue((row * 8 + lane) * 32 + row, 1.0f);
        S2V();
        Duplicate(params_[14 * 128], 0.0f, 128);
        Duplicate(params_[13 * 128], 1.0f, 128);
        auto cosine = order32QPanelB_;
        auto sine = order32QPanelB_[4096];
        auto currentR = r_;
        auto nextR = rNext_;
        for (int32_t sweep = 0; sweep < sweeps; ++sweep) {
            for (int32_t round = 0; round < 31; ++round) {
                Gather(params_, trans_, aIdx_, 0, 128);
                Gather(params_[128], trans_, bIdx_, 0, 128);
                Gather(params_[256], trans_, cIdx_, 0, 128);
                RotationThresholdRepeated(params_, activeMask_, 64, 2, 128, tol, false);
                RotationCoefficientsRepeated(params_, activeMask_, signMask_, 64, 2, 128);
                BroadcastGramOrder32(cosine, sine);
                RotateResidentRingShiftPanel(trans_, trans_[4096], g_, g_[4096],
                    cosine, sine, 16, 256);
                TransposeOrder32Panels(trans_, g_);
                // The fused row permutation helper negates the sine plane.
                Muls(sine, sine, -1.0f, 4096);
                RotateResidentRingShiftPanel(trans_, trans_[4096], g_, g_[4096],
                    cosine, sine, 16, 256);
                TransposeOrder32Panels(trans_, g_);
                Muls(sine, sine, -1.0f, 4096);
                RotateResidentRingShiftPanel(currentR, currentR[4096], nextR,
                    nextR[4096], cosine, sine, 16, 256);
                auto swap = currentR; currentR = nextR; nextR = swap;
            }
        }
        VectorToScalar();
        for (int32_t lane = 0; lane < count; ++lane) {
            int32_t active = 0;
            for (int32_t pair = 0; pair < 16; ++pair)
                active += static_cast<int32_t>(params_[14 * 128 + pair * 8 + lane].GetValue(0) + 0.5f);
            activeCounts[lane] = active;
        }
        S2V();
        // Batched row-norm Newton correction; retain the original polynomial.
        Mul(g_, currentR, currentR, 8192);
        ReduceResidentOrder32Panel(params_, g_, params_[3 * 128]);
        ReduceResidentOrder32Panel(params_[128], g_[4096], params_[3 * 128]);
        Muls(params_, params_, -0.5f, 256);
        Adds(params_, params_, 1.5f, 256);
        for (int32_t col = 0; col < 32; col += 8)
            Brcb(order32QPanelB_[col], params_, 32, {4, 32});
        Mul(currentR, currentR, order32QPanelB_, 8192);
        for (int32_t row = 0; row < 32; ++row)
            Copy(trans_[row * 32], currentR[row * 256], uint64_t(32),
                static_cast<uint8_t>(count), {1, 1, 128, 4});
        V2M3();
        for (int32_t lane = 0; lane < count; ++lane)
            DataCopy(rotations[static_cast<int64_t>(slots[lane]) * 1024],
                trans_[lane * 1024], 1024);
        M3V();
    }

    __aicore__ inline void CopyResidentRowBlockWidth(LocalTensor<float> dst,
        LocalTensor<float> src, int32_t tailCount, int32_t rowWidth)
    {
        if (rowWidth == 32) {
            if ((tailCount & 1) == 0) {
                Copy(dst, src, uint64_t(64), static_cast<uint8_t>(tailCount / 2),
                    {1, 1, 8, 8});
            } else {
                Copy(dst, src, uint64_t(32), static_cast<uint8_t>(tailCount),
                    {1, 1, 4, 4});
            }
        } else if (rowWidth == 16) {
            if ((tailCount & 3) == 0) {
                Copy(dst, src, uint64_t(64), static_cast<uint8_t>(tailCount / 4),
                    {1, 1, 8, 8});
            } else if ((tailCount & 1) == 0) {
                Copy(dst, src, uint64_t(32), static_cast<uint8_t>(tailCount / 2),
                    {1, 1, 4, 4});
            } else {
                Copy(dst, src, uint64_t(16), static_cast<uint8_t>(tailCount),
                    {1, 1, 2, 2});
            }
        } else if (rowWidth == 24) {
            Copy(dst, src, uint64_t(24), static_cast<uint8_t>(tailCount),
                {1, 1, 3, 3});
        } else {
            if (tailCount <= 8) {
                Copy(dst, src, static_cast<uint64_t>(tailCount * 8), 1, {1, 1, 8, 8});
            } else if (tailCount == 16) {
                Copy(dst, src, uint64_t(64), 2, {1, 1, 8, 8});
            } else {
                Copy(dst, src, uint64_t(64), 1, {1, 1, 8, 8});
                Copy(dst[64], src[64], static_cast<uint64_t>((tailCount - 8) * 8), 1,
                    {1, 1, 8, 8});
            }
        }
    }

    // Apply the rotation and cyclic panel permutation in the destination
    // addresses. Each output interval is contiguous, so no post-rotation
    // full-panel CyclicRingShift copy is required.
    __aicore__ inline void RotateResidentRingShiftPanel(
        LocalTensor<float> srcU, LocalTensor<float> srcV,
        LocalTensor<float> dstU, LocalTensor<float> dstV,
        LocalTensor<float> cosine, LocalTensor<float> sine,
        int32_t pairCount, int32_t pairFloats)
    {
        const int32_t vRunFloats = (pairCount - 1) * pairFloats;
        Mul(dstV[pairFloats], srcV, cosine, vRunFloats);
        MulAddDst(dstV[pairFloats], srcU, sine, vRunFloats);
        const int32_t lastPairOffset = (pairCount - 1) * pairFloats;
        Mul(dstU[lastPairOffset], srcV[lastPairOffset], cosine[lastPairOffset], pairFloats);
        MulAddDst(dstU[lastPairOffset], srcU[lastPairOffset],
            sine[lastPairOffset], pairFloats);

        const int32_t uRunFloats = (pairCount - 2) * pairFloats;
        Muls(sine, sine, -1.0f, pairCount * pairFloats);
        Mul(dstU[pairFloats], srcU[2 * pairFloats], cosine[2 * pairFloats], uRunFloats);
        MulAddDst(dstU[pairFloats], srcV[2 * pairFloats],
            sine[2 * pairFloats], uRunFloats);
        Mul(dstU, srcU, cosine, pairFloats);
        MulAddDst(dstU, srcV, sine, pairFloats);
        Mul(dstV, srcU[pairFloats], cosine[pairFloats], pairFloats);
        MulAddDst(dstV, srcV[pairFloats], sine[pairFloats], pairFloats);
    }

    // Square B/Q panels share their coefficient layout. Interleave matching
    // vector operations so independent panel work can overlap in the AIV pipe.
    __aicore__ inline void RotateResidentRingShiftPanelsInterleaved(
        LocalTensor<float> srcU, LocalTensor<float> srcV,
        LocalTensor<float> dstU, LocalTensor<float> dstV,
        LocalTensor<float> qSrcU, LocalTensor<float> qSrcV,
        LocalTensor<float> qDstU, LocalTensor<float> qDstV,
        LocalTensor<float> cosine, LocalTensor<float> sine,
        int32_t pairCount, int32_t pairFloats)
    {
        const int32_t vRunFloats = (pairCount - 1) * pairFloats;
        Mul(dstV[pairFloats], srcV, cosine, vRunFloats);
        Mul(qDstV[pairFloats], qSrcV, cosine, vRunFloats);
        MulAddDst(dstV[pairFloats], srcU, sine, vRunFloats);
        MulAddDst(qDstV[pairFloats], qSrcU, sine, vRunFloats);
        const int32_t lastPairOffset = (pairCount - 1) * pairFloats;
        Mul(dstU[lastPairOffset], srcV[lastPairOffset],
            cosine[lastPairOffset], pairFloats);
        Mul(qDstU[lastPairOffset], qSrcV[lastPairOffset],
            cosine[lastPairOffset], pairFloats);
        MulAddDst(dstU[lastPairOffset], srcU[lastPairOffset],
            sine[lastPairOffset], pairFloats);
        MulAddDst(qDstU[lastPairOffset], qSrcU[lastPairOffset],
            sine[lastPairOffset], pairFloats);

        const int32_t uRunFloats = (pairCount - 2) * pairFloats;
        Muls(sine, sine, -1.0f, pairCount * pairFloats);
        Mul(dstU[pairFloats], srcU[2 * pairFloats],
            cosine[2 * pairFloats], uRunFloats);
        Mul(qDstU[pairFloats], qSrcU[2 * pairFloats],
            cosine[2 * pairFloats], uRunFloats);
        MulAddDst(dstU[pairFloats], srcV[2 * pairFloats],
            sine[2 * pairFloats], uRunFloats);
        MulAddDst(qDstU[pairFloats], qSrcV[2 * pairFloats],
            sine[2 * pairFloats], uRunFloats);
        Mul(dstU, srcU, cosine, pairFloats);
        Mul(qDstU, qSrcU, cosine, pairFloats);
        MulAddDst(dstU, srcV, sine, pairFloats);
        MulAddDst(qDstU, qSrcV, sine, pairFloats);
        Mul(dstV, srcU[pairFloats], cosine[pairFloats], pairFloats);
        Mul(qDstV, qSrcU[pairFloats], cosine[pairFloats], pairFloats);
        MulAddDst(dstV, srcV[pairFloats], sine[pairFloats], pairFloats);
        MulAddDst(qDstV, qSrcV[pairFloats], sine[pairFloats], pairFloats);
    }

    // The order-32 square panel is a flattened 128x32 array. Reduce each
    // full 64-float vector into eight 8-float chunk sums, then combine the
    // four chunks for each row with two pair-reduction passes. The caller
    // supplies angle fields 3..8 as scratch; they are overwritten by angle
    // setup only after all three input fields are ready.
    __aicore__ inline void ReduceResidentOrder32Panel(LocalTensor<float> dst,
        LocalTensor<float> src, LocalTensor<float> scratch512, int32_t rows = 128)
    {
        auto stage1 = scratch512;
        auto stage2 = scratch512[4 * rows];
        // These reduction APIs take (repeat, mask), unlike elementwise APIs.
        // Every stage retains a full 64-element mask; only repeat counts shrink.
        BlockReduceSum(stage1, src, rows / 2, 64, 1, 1, 8);
        PairReduceSum(stage2, stage1, rows / 16, 64, 1, 1, 8);
        PairReduceSum(dst, stage2, rows / 32, 64, 1, 1, 8);
    }

    __aicore__ inline LocalTensor<uint32_t> ResidentNormMap()
    {
        // Queue Gram maps are dead during a Resident solve. Order32's maps
        // are kept beyond the Q ping-pong range; other orders use transposeIdx_.
        return d_ == 32 ? aIdx_ : transposeIdx_;
    }

    __aicore__ inline void PrepareResidentNormMap(int32_t pairs, int32_t kPad,
        int32_t valuesPerField)
    {
        if (kPad >= 8) return;
        if (d_ == 32) gramMapsValid_ = false;
        auto map = ResidentNormMap();
        const int32_t panelValues = pairs * kPad;
        for (int32_t i = 0; i < valuesPerField; ++i) {
            map.SetValue(i, i < panelValues ? static_cast<uint32_t>(
                SmallResidentNormRingSourceIndex(pairs, kPad, valuesPerField, i) * sizeof(float)) : 0);
            map.SetValue(valuesPerField + i, i < panelValues ? static_cast<uint32_t>(
                SmallResidentNormRingSourceIndex(pairs, kPad, valuesPerField,
                    panelValues + i) * sizeof(float)) : 0);
        }
        SetFlag<HardEvent::S_V>(s2v_);
        WaitFlag<HardEvent::S_V>(s2v_);
    }

    // Maintain squared norms without an S/V scalar handoff. Refresh a/b on
    // the selected round; all other rounds update them from the orthogonal
    // rotation, then apply the same cyclic row permutation as the B panel.
    __aicore__ inline void UpdateResidentNormCache(LocalTensor<float> params,
        LocalTensor<float> normU, LocalTensor<float> normV,
        LocalTensor<float> nextU, LocalTensor<float> nextV,
        int32_t valuesPerField, int32_t angleLanes, int32_t angleRepeat,
        int32_t pairCount, int32_t kPad)
    {
        const uint64_t mask = angleLanes;
        const uint8_t repeatStride = static_cast<uint8_t>(angleLanes / 8);
        const BinaryRepeatParams binary{1, 1, 1,
            repeatStride, repeatStride, repeatStride};
        const UnaryRepeatParams unary{1, 1, repeatStride, repeatStride};
        auto a = params;
        auto b = params[valuesPerField];
        auto cross = params[2 * valuesPerField];
        auto cs = params[11 * valuesPerField];
        auto sn = params[12 * valuesPerField];
        auto cs2 = params[3 * valuesPerField];
        auto sn2 = params[4 * valuesPerField];
        auto csSn2 = params[5 * valuesPerField];
        auto crossTerm = params[6 * valuesPerField];

        Mul(cs2, cs, cs, mask, angleRepeat, binary);
        Mul(sn2, sn, sn, mask, angleRepeat, binary);
        Mul(csSn2, cs, sn, mask, angleRepeat, binary);
        Muls(csSn2, csSn2, 2.0f, mask, angleRepeat, unary);
        Mul(crossTerm, csSn2, cross, mask, angleRepeat, binary);

        Mul(nextU, a, cs2, mask, angleRepeat, binary);
        MulAddDst(nextU, b, sn2, mask, angleRepeat, binary);
        Sub(nextU, nextU, crossTerm, mask, angleRepeat, binary);
        Maxs(nextU, nextU, 0.0f, mask, angleRepeat, unary);
        Mul(nextV, a, sn2, mask, angleRepeat, binary);
        MulAddDst(nextV, b, cs2, mask, angleRepeat, binary);
        Add(nextV, nextV, crossTerm, mask, angleRepeat, binary);
        Maxs(nextV, nextV, 0.0f, mask, angleRepeat, unary);

        if (kPad < 8) {
            const int32_t panelValues = pairCount * kPad;
            auto map = ResidentNormMap();
            Gather(normU, nextU, map, 0, panelValues);
            Gather(normV, nextU, map[valuesPerField], 0, panelValues);
            return;
        }
        const uint64_t laneMask = static_cast<uint64_t>(kPad);
        const uint8_t laneBlocks = static_cast<uint8_t>(kPad / 8);
        const CopyRepeatParams laneRepeat{1, 1, laneBlocks, laneBlocks};
        Copy(normU, nextU, laneMask, 1, laneRepeat);
        Copy(normU[kPad], nextU[2 * kPad], laneMask,
            static_cast<uint8_t>(pairCount - 2), laneRepeat);
        Copy(normU[(pairCount - 1) * kPad], nextV[(pairCount - 1) * kPad],
            laneMask, 1, laneRepeat);
        Copy(normV, nextU[kPad], laneMask, 1, laneRepeat);
        Copy(normV[kPad], nextV, laneMask,
            static_cast<uint8_t>(pairCount - 1), laneRepeat);
    }

    __aicore__ inline void AccumulateStallFlags(LocalTensor<float> params,
        LocalTensor<float> stallAccum, LocalTensor<uint8_t> activeMask,
        int32_t angleLanes, int32_t angleRepeat, int32_t valuesPerField, float tol)
    {
        const uint64_t mask = angleLanes;
        const uint8_t rep = static_cast<uint8_t>(angleLanes / 8);
        const BinaryRepeatParams binary{1, 1, 1, rep, rep, rep};
        const UnaryRepeatParams unary{1, 1, rep, rep};
        constexpr float kNoiseFloorTol = 4.7683716e-7f;
        constexpr float kNoiseFloorAngle = 9.5367432e-7f;
        const float noiseTol = tol > kNoiseFloorTol ? tol : kNoiseFloorTol;
        auto a = params;
        auto b = params[valuesPerField];
        auto ac = params[5 * valuesPerField];
        auto u = params[7 * valuesPerField];
        auto v = params[8 * valuesPerField];
        auto t = params[10 * valuesPerField];
        auto one = params[13 * valuesPerField];
        Mul(u, a, b, mask, angleRepeat, binary);
        Abs(u, u, mask, angleRepeat, unary);
        Sqrt(u, u, mask, angleRepeat, unary);
        Muls(u, u, noiseTol, mask, angleRepeat, unary);
        Adds(u, u, 1e-30f, mask, angleRepeat, unary);
        Compare(activeMask, ac, u, CMPMODE::GT, mask, angleRepeat, binary);
        Select(v, activeMask, one, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
            mask, angleRepeat, binary);
        Add(stallAccum, stallAccum, v, mask, angleRepeat, binary);
        Abs(u, t, mask, angleRepeat, unary);
        CompareScalar(activeMask, u, kNoiseFloorAngle, CMPMODE::GT,
            mask, angleRepeat, unary);
        Select(v, activeMask, one, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
            mask, angleRepeat, binary);
        Add(stallAccum, stallAccum, v, mask, angleRepeat, binary);
    }

    __aicore__ inline void SolveResidentTailOrder32Single(int32_t colsPad, bool* done,
        int32_t* rowSweeps, int32_t* completed, bool* hitZero,
        int32_t* remainingRotations, int32_t minSweeps, int32_t maxSweeps,
        bool fixed, float tol, bool computeQ)
    {
        if (done[0]) return;
        constexpr int32_t pairCount = 16;
        const int32_t panelFloats = pairCount * colsPad;
        const int32_t qPanelFloats = pairCount * d_;
        constexpr int32_t valuesPerField = 16;
        const int32_t pairFloats = colsPad;
        const int32_t qPairFloats = d_;
        const int32_t qRowFloats = d_;
        LocalTensor<float> qPanelA = residentQ_;
        LocalTensor<float> qPanelB = order32QPanelB_;
        const BrcbRepeatParams bRepeat{static_cast<uint16_t>(colsPad / 8),
            static_cast<uint16_t>(colsPad)};
        const BrcbRepeatParams qRepeat{static_cast<uint16_t>(d_ / 8),
            static_cast<uint16_t>(d_)};

        if (computeQ) {
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                CopyResidentRowBlockWidth(trans_[pair * qPairFloats],
                    residentQ_[rows.row0 * qRowFloats], 1, d_);
                CopyResidentRowBlockWidth(trans_[qPanelFloats + pair * qPairFloats],
                    residentQ_[rows.row1 * qRowFloats], 1, d_);
            }
            CopyRotationBuffer(residentQ_, trans_, 2 * qPanelFloats);
        }
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(trans_[pair * pairFloats],
                g_[rows.row0 * colsPad], 1, colsPad);
            CopyResidentRowBlockWidth(trans_[panelFloats + pair * pairFloats],
                g_[rows.row1 * colsPad], 1, colsPad);
        }
        auto singleNextU = tmp2_, singleNextV = tmp2_[valuesPerField];
        if (microPolicy_ & 8) PrepareResidentNormMap(pairCount, 1, valuesPerField);
        const int32_t stallThreshold = minSweeps + 10;
        bool bInTrans = true;
        bool qInA = true;

        while (!done[0]) {
            const bool stallCheck = !fixed && rowSweeps[0] >= stallThreshold;
            Duplicate(params_[14 * valuesPerField], 0.0f, valuesPerField);
            Duplicate(params_[13 * valuesPerField], 1.0f, valuesPerField);
            if (stallCheck) Duplicate(broadcast_, 0.0f, valuesPerField);
                const int32_t currentSweep = rowSweeps[0];
            for (int32_t round = 0; round < d_ - 1; ++round) {
                LocalTensor<float> srcB = bInTrans ? trans_ : g_;
                LocalTensor<float> dstB = bInTrans ? g_ : trans_;
                auto srcU = srcB;
                auto srcV = srcB[panelFloats];
                auto dstU = dstB;
                auto dstV = dstB[panelFloats];

                if (!(microPolicy_ & 8) || round == 0) {
                Mul(rNext_, srcU, srcU, panelFloats);
                WholeReduceSum(params_, rNext_, colsPad, valuesPerField,
                    1, 1, colsPad / 8);
                Mul(rNext_, srcV, srcV, panelFloats);
                WholeReduceSum(params_[valuesPerField], rNext_, colsPad,
                    valuesPerField, 1, 1, colsPad / 8);
                }
                Mul(rNext_, srcU, srcV, panelFloats);
                WholeReduceSum(params_[2 * valuesPerField], rNext_, colsPad, valuesPerField,
                    1, 1, colsPad / 8);

                RotationThresholdRepeated(params_, activeMask_, valuesPerField, 1,
                    valuesPerField, EarlyTolerance(tol, currentSweep, fixed, maxSweeps), false);
                RotationCoefficientsRepeated(params_, activeMask_, signMask_,
                    valuesPerField, 1, valuesPerField, !fixed && currentSweep < deRijkSweeps_, microPolicy_);
                if (stallCheck) {
                    AccumulateStallFlags(params_, broadcast_, activeMask_,
                        valuesPerField, 1, valuesPerField, tol);
                }

                if ((microPolicy_ & 8) && (!(microPolicy_ & 2) || round < d_ - 2))
                    UpdateResidentNormCache(params_, params_, params_[valuesPerField],
                        singleNextU, singleNextV, valuesPerField, valuesPerField, 1, pairCount, 1);
                auto csSrc = params_[11 * valuesPerField];
                auto snSrc = params_[12 * valuesPerField];
                for (int32_t colBlk = 0; colBlk < colsPad; colBlk += 8) {
                    Brcb(cos_[colBlk], csSrc, 2, bRepeat);
                    Brcb(sin_[colBlk], snSrc, 2, bRepeat);
                }

                if (computeQ && colsPad == d_) {
                    auto qSrc = qInA ? qPanelA : qPanelB;
                    auto qDst = qInA ? qPanelB : qPanelA;
                    RotateResidentRingShiftPanelsInterleaved(srcU, srcV,
                        dstU, dstV, qSrc, qSrc[qPanelFloats], qDst,
                        qDst[qPanelFloats], cos_, sin_, pairCount, pairFloats);
                } else {
                    RotateResidentRingShiftPanel(srcU, srcV, dstU, dstV,
                        cos_, sin_, pairCount, pairFloats);

                    if (computeQ) {
                        for (int32_t colBlk = 0; colBlk < d_; colBlk += 8) {
                            Brcb(cos_[colBlk], csSrc, 2, qRepeat);
                            Brcb(sin_[colBlk], snSrc, 2, qRepeat);
                        }
                        auto qSrc = qInA ? qPanelA : qPanelB;
                        auto qDst = qInA ? qPanelB : qPanelA;
                        RotateResidentRingShiftPanel(qSrc, qSrc[qPanelFloats],
                            qDst, qDst[qPanelFloats], cos_, sin_, pairCount,
                            qPairFloats);
                    }
                }
                bInTrans = !bInTrans;
                if (computeQ) qInA = !qInA;
            }

            VectorToScalar();
            const bool checkStall = stallCheck && rowSweeps[0] >= stallThreshold;
            ++rowSweeps[0];
            completed[0] = rowSweeps[0];
            int32_t active = 0;
            for (int32_t pair = 0; pair < pairCount; ++pair)
                active += static_cast<int32_t>(
                    params_[14 * valuesPerField + pair].GetValue(0) + 0.5f);
            if (active > 0 && checkStall) {
                int32_t hardActive = 0;
                for (int32_t pair = 0; pair < pairCount; ++pair)
                    hardActive += static_cast<int32_t>(
                        broadcast_[pair].GetValue(0) + 0.5f);
                if (hardActive == 0) active = 0;
            }
            remainingRotations[0] = active;
            if (active == 0) hitZero[0] = true;
            if (!fixed && active == 0 && (rowSweeps[0] >= minSweeps && (maxSweeps <= EarlyThresholdSweepCount() || rowSweeps[0] > EarlyThresholdSweepCount()))) done[0] = true;
            if (rowSweeps[0] >= maxSweeps) done[0] = true;
        }

        LocalTensor<float> curB = bInTrans ? trans_ : g_;
        LocalTensor<float> scratchB = bInTrans ? g_ : trans_;
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(scratchB[rows.row0 * colsPad],
                curB[pair * pairFloats], 1, colsPad);
            CopyResidentRowBlockWidth(scratchB[rows.row1 * colsPad],
                curB[panelFloats + pair * pairFloats], 1, colsPad);
        }
        if (!bInTrans)
            CopyRotationBuffer(g_, scratchB, d_ * colsPad);
        if (computeQ) {
            auto finalQ = qInA ? qPanelA : qPanelB;
            auto compactQ = qInA ? qPanelB : qPanelA;
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                CopyResidentRowBlockWidth(compactQ[rows.row0 * qRowFloats],
                    finalQ[pair * qPairFloats], 1, d_);
                CopyResidentRowBlockWidth(compactQ[rows.row1 * qRowFloats],
                    finalQ[qPanelFloats + pair * qPairFloats], 1, d_);
            }
            if (qInA)
                CopyRotationBuffer(residentQ_, compactQ, d_ * qRowFloats);
        }
    }

    template<int32_t Order>
    __aicore__ inline void SolveResidentTailCompactSingle(int32_t colsPad, bool* done,
        int32_t* rowSweeps, int32_t* completed, bool* hitZero,
        int32_t* remainingRotations, int32_t minSweeps, int32_t maxSweeps,
        bool fixed, float tol, bool computeQ)
    {
        static_assert(Order == 8 || Order == 16 || Order == 24, "compact Single supports orders8/16/24");
        if (done[0]) return;
        constexpr int32_t pairCount = Order / 2;
        const int32_t panelFloats = pairCount * colsPad;
        const int32_t qPanelFloats = pairCount * d_;
        constexpr int32_t valuesPerField = Order <= 16 ? 8 : 16;
        const int32_t pairFloats = colsPad;
        const int32_t qPairFloats = d_;
        const int32_t qRowFloats = d_;
        LocalTensor<float> bPanelA = Order == 8 ? memory_[22832] : Order == 16 ? memory_[28208] : trans_;
        LocalTensor<float> bPanelB = g_;
        LocalTensor<float> qPanelA = Order <= 16 ? residentQ_ : sortScratch_;
        LocalTensor<float> qPanelB = Order == 8 ? memory_[31024] : Order == 16 ? memory_[36400] : residentQ_;
        LocalTensor<float> cosine = Order == 16
            ? memory_[SmallResidentOrder16CoefficientPanelStartFloats()] : cos_;
        LocalTensor<float> sine = Order == 16 ? memory_[16384] : sin_;
        bool qInA = Order == 24;
        constexpr int32_t brcbRepeat = (pairCount + 7) / 8;
        Duplicate(params_, 0.0f, 3 * valuesPerField);
        const BrcbRepeatParams bRepeat{static_cast<uint16_t>(colsPad / 8),
            static_cast<uint16_t>(colsPad)};
        const BrcbRepeatParams qRepeat{static_cast<uint16_t>(d_ / 8),
            static_cast<uint16_t>(d_)};

        if (computeQ) {
            auto packedQ = qInA ? qPanelA : qPanelB;
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                CopyResidentRowBlockWidth(packedQ[pair * qPairFloats],
                    residentQ_[rows.row0 * qRowFloats], 1, d_);
                CopyResidentRowBlockWidth(packedQ[qPanelFloats + pair * qPairFloats],
                    residentQ_[rows.row1 * qRowFloats], 1, d_);
            }
        }
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(bPanelA[pair * pairFloats],
                g_[rows.row0 * colsPad], 1, colsPad);
            CopyResidentRowBlockWidth(bPanelA[panelFloats + pair * pairFloats],
                g_[rows.row1 * colsPad], 1, colsPad);
        }
        auto singleNextU = tmp2_, singleNextV = tmp2_[valuesPerField];
        if (microPolicy_ & 8) PrepareResidentNormMap(pairCount, 1, valuesPerField);
        const int32_t stallThreshold = minSweeps + 10;
        bool bInTrans = true;

        while (!done[0]) {
            const bool stallCheck = !fixed && rowSweeps[0] >= stallThreshold;
            Duplicate(params_[14 * valuesPerField], 0.0f, valuesPerField);
            Duplicate(params_[13 * valuesPerField], 1.0f, valuesPerField);
            if (stallCheck) Duplicate(broadcast_, 0.0f, valuesPerField);
                const int32_t currentSweep = rowSweeps[0];
            for (int32_t round = 0; round < d_ - 1; ++round) {
                LocalTensor<float> srcB = bInTrans ? bPanelA : bPanelB;
                LocalTensor<float> dstB = bInTrans ? bPanelB : bPanelA;
                auto srcU = srcB;
                auto srcV = srcB[panelFloats];
                auto dstU = dstB;
                auto dstV = dstB[panelFloats];

                if (!(microPolicy_ & 8) || round == 0) {
                Mul(rNext_, srcU, srcU, panelFloats);
                WholeReduceSum(params_, rNext_, colsPad, pairCount,
                    1, 1, colsPad / 8);
                Mul(rNext_, srcV, srcV, panelFloats);
                WholeReduceSum(params_[valuesPerField], rNext_, colsPad,
                    pairCount, 1, 1, colsPad / 8);
                }
                Mul(rNext_, srcU, srcV, panelFloats);
                WholeReduceSum(params_[2 * valuesPerField], rNext_, colsPad, pairCount,
                    1, 1, colsPad / 8);

                RotationThresholdRepeated(params_, activeMask_, valuesPerField, 1,
                    valuesPerField, EarlyTolerance(tol, currentSweep, fixed, maxSweeps), false);
                RotationCoefficientsRepeated(params_, activeMask_, signMask_,
                    valuesPerField, 1, valuesPerField, !fixed && currentSweep < deRijkSweeps_, microPolicy_);
                if (stallCheck) {
                    AccumulateStallFlags(params_, broadcast_, activeMask_,
                        valuesPerField, 1, valuesPerField, tol);
                }

                if ((microPolicy_ & 8) && (!(microPolicy_ & 2) || round < d_ - 2))
                    UpdateResidentNormCache(params_, params_, params_[valuesPerField],
                        singleNextU, singleNextV, valuesPerField, valuesPerField, 1, pairCount, 1);
                auto csSrc = params_[11 * valuesPerField];
                auto snSrc = params_[12 * valuesPerField];
                for (int32_t colBlk = 0; colBlk < colsPad; colBlk += 8) {
                    Brcb(cosine[colBlk], csSrc, brcbRepeat, bRepeat);
                    Brcb(sine[colBlk], snSrc, brcbRepeat, bRepeat);
                }

                if (computeQ && colsPad == d_) {
                    auto qSrc = qInA ? qPanelA : qPanelB;
                    auto qDst = qInA ? qPanelB : qPanelA;
                    RotateResidentRingShiftPanelsInterleaved(srcU, srcV,
                        dstU, dstV, qSrc, qSrc[qPanelFloats], qDst,
                        qDst[qPanelFloats], cosine, sine, pairCount, pairFloats);
                } else {
                    RotateResidentRingShiftPanel(srcU, srcV, dstU, dstV,
                        cosine, sine, pairCount, pairFloats);

                    if (computeQ) {
                        for (int32_t colBlk = 0; colBlk < d_; colBlk += 8) {
                            Brcb(cosine[colBlk], csSrc, brcbRepeat, qRepeat);
                            Brcb(sine[colBlk], snSrc, brcbRepeat, qRepeat);
                        }
                        auto qSrc = qInA ? qPanelA : qPanelB;
                        auto qDst = qInA ? qPanelB : qPanelA;
                        RotateResidentRingShiftPanel(qSrc, qSrc[qPanelFloats],
                            qDst, qDst[qPanelFloats], cosine, sine, pairCount,
                            qPairFloats);
                    }
                }
                bInTrans = !bInTrans;
                if (computeQ) qInA = !qInA;
            }

            VectorToScalar();
            const bool checkStall = stallCheck && rowSweeps[0] >= stallThreshold;
            ++rowSweeps[0];
            completed[0] = rowSweeps[0];
            int32_t active = 0;
            for (int32_t pair = 0; pair < pairCount; ++pair)
                active += static_cast<int32_t>(
                    params_[14 * valuesPerField + pair].GetValue(0) + 0.5f);
            if (active > 0 && checkStall) {
                int32_t hardActive = 0;
                for (int32_t pair = 0; pair < pairCount; ++pair)
                    hardActive += static_cast<int32_t>(
                        broadcast_[pair].GetValue(0) + 0.5f);
                if (hardActive == 0) active = 0;
            }
            remainingRotations[0] = active;
            if (active == 0) hitZero[0] = true;
            if (!fixed && active == 0 && (rowSweeps[0] >= minSweeps && (maxSweeps <= EarlyThresholdSweepCount() || rowSweeps[0] > EarlyThresholdSweepCount()))) done[0] = true;
            if (rowSweeps[0] >= maxSweeps) done[0] = true;
        }

        LocalTensor<float> curB = bInTrans ? bPanelA : bPanelB;
        LocalTensor<float> scratchB = bInTrans ? bPanelB : bPanelA;
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(scratchB[rows.row0 * colsPad],
                curB[pair * pairFloats], 1, colsPad);
            CopyResidentRowBlockWidth(scratchB[rows.row1 * colsPad],
                curB[panelFloats + pair * pairFloats], 1, colsPad);
        }
        if (!bInTrans)
            CopyRotationBuffer(g_, scratchB, d_ * colsPad);
        if (computeQ) {
            auto finalQ = qInA ? qPanelA : qPanelB;
            auto compactQ = qInA ? qPanelB : qPanelA;
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                CopyResidentRowBlockWidth(compactQ[rows.row0 * qRowFloats],
                    finalQ[pair * qPairFloats], 1, d_);
                CopyResidentRowBlockWidth(compactQ[rows.row1 * qRowFloats],
                    finalQ[qPanelFloats + pair * qPairFloats], 1, d_);
            }
            if ((Order <= 16 && qInA) || (Order == 24 && !qInA))
                CopyRotationBuffer(residentQ_, compactQ, d_ * qRowFloats);
        }
    }

    __aicore__ inline void SolveResidentTailOrder16Single(int32_t colsPad, bool* done,
        int32_t* rowSweeps, int32_t* completed, bool* hitZero,
        int32_t* remainingRotations, int32_t minSweeps, int32_t maxSweeps,
        bool fixed, float tol, bool computeQ)
    {
        SolveResidentTailCompactSingle<16>(colsPad, done, rowSweeps, completed,
            hitZero, remainingRotations, minSweeps, maxSweeps, fixed, tol, computeQ);
    }

    __aicore__ inline void SolveResidentTailOrder24Single(int32_t colsPad, bool* done,
        int32_t* rowSweeps, int32_t* completed, bool* hitZero,
        int32_t* remainingRotations, int32_t minSweeps, int32_t maxSweeps,
        bool fixed, float tol, bool computeQ)
    {
        SolveResidentTailCompactSingle<24>(colsPad, done, rowSweeps, completed,
            hitZero, remainingRotations, minSweeps, maxSweeps, fixed, tol, computeQ);
    }

    __aicore__ inline int32_t NextNarrowWidth(int32_t current, int32_t active)
    {
        if (active < 1 || narrowPolicy_ == 0) return current;
        if (current > 1 && active == 1 && narrowPolicy_ >= 3) return 1;
        if (current > 2 && active <= 2 && narrowPolicy_ >= 2) return 2;
        if (current > 4 && active <= 4) return 4;
        return current;
    }

    // Narrow worksets never alias final row-major B/Q. Every transition first
    // unpacks the current phase; only unfinished original slots are repacked.
    // All operations stay on the owning AIV. V->S orders state inspection;
    // S->V orders lane maps/masks. No AIC or cross-core handoff is added.
    template<int32_t Order>
    __aicore__ inline void SolveResidentNarrow(int32_t originalCount,
        int32_t initialWidth, int32_t colsPad, bool* originalDone,
        int32_t* originalSweeps, int32_t* originalCompleted, bool* originalHitZero,
        int32_t* originalRemaining, int32_t minSweeps, int32_t maxSweeps,
        float tol, bool computeQ)
    {
        constexpr int32_t pairs = Order / 2;
        // Maximum narrow width is four. Ranges include both U and V panels.
        constexpr int32_t bA = Order == 32 ? 16384 : Order == 24 ? 12288 : 28208;
        constexpr int32_t bB = Order == 32 ? 20480 : Order == 24 ? 15360 : 30256;
        constexpr int32_t qA = Order == 32 ? 24576 : Order == 24 ? 18432 : 36400;
        constexpr int32_t qB = Order == 32 ? 28672 : Order == 24 ? 20736 : 37424;
        constexpr int32_t csOffset = Order == 32 ? 33792 : Order == 24 ? 6144 : 16384;
        constexpr int32_t snOffset = Order == 32 ? 35840 : Order == 24 ? 7680 : 17408;
        constexpr int32_t dotOffset = Order == 32 ? 37888 : Order == 24 ? 9216 : 12288;
        constexpr int32_t nextOffset = Order == 32 ? 33280 : Order == 24 ? 25088 : 20480;
        constexpr int32_t maxB = Order * 4 * 32, maxQ = Order * Order * 4;
        static_assert(bA + maxB <= bB && qA + maxQ <= qB,
            "narrow B and Q ping-pong buffers must be disjoint");
        static_assert(Order == 16 ? bB + maxB <= qA : bB + maxB <= qA,
            "B and Q narrow panels must not overlap");
        static_assert(csOffset + pairs * 4 * 32 <= snOffset &&
            (Order == 16 || snOffset + pairs * 4 * 32 <= dotOffset),
            "coefficient planes must be disjoint");
        static_assert(Order != 32 ||
            dotOffset + pairs * 4 * 32 <= SmallResidentOrder32ParamsStartFloats(),
            "Order32 narrow scratch must precede angle fields");
        static_assert(Order != 24 || dotOffset + pairs * 4 * 32 <= 10752,
            "Order24 products must precede reduction scratch");
        static_assert(Order != 16 || qB + maxQ <= SmallResidentOrder16CoefficientPanelStartFloats(),
            "Order16 Q buffers must precede direct scales");

        const int32_t originalRowFloats = originalCount * colsPad;
        const int32_t originalQRowFloats = originalCount * Order;
        int32_t kPad = initialWidth;
        while (true) {
            int32_t laneMap[4], rowSweeps[4], completed[4], remaining[4];
            bool done[4], hitZero[4];
            int32_t count = 0;
            for (int32_t lane = 0; lane < originalCount; ++lane) {
                if (originalDone[lane]) continue;
                const int32_t k = count++;
                laneMap[k] = lane; done[k] = false;
                rowSweeps[k] = originalSweeps[lane]; completed[k] = originalCompleted[lane];
                hitZero[k] = originalHitZero[lane]; remaining[k] = originalRemaining[lane];
                if (narrowDiagnostics_) narrowStages_[lane] |= kPad == 4 ? 1 : kPad == 2 ? 2 : 4;
            }
            if (count == 0) return;
            const int32_t panelValues = pairs * kPad;
            const int32_t pitch = ((panelValues + 7) / 8) * 8;
            const int32_t angleLanes = pitch < 64 ? pitch : 64;
            const int32_t angleRepeat = (pitch + 63) / 64;
            const int32_t brcbRepeat = (panelValues + 7) / 8;
            const int32_t pairFloats = kPad * colsPad, panelFloats = pairs * pairFloats;
            const int32_t qPairFloats = kPad * Order, qPanelFloats = pairs * qPairFloats;
            auto bPanelA = memory_[bA], bPanelB = memory_[bB];
            auto qPanelA = memory_[qA], qPanelB = memory_[qB];
            auto cosine = memory_[csOffset], sine = memory_[snOffset];
            auto products = memory_[dotOffset];
            auto normU = params_, normV = params_[pitch];
            auto nextU = memory_[nextOffset], nextV = memory_[nextOffset + pitch];
            const BrcbRepeatParams bRepeat{static_cast<uint16_t>(colsPad / 8),
                static_cast<uint16_t>(colsPad)};
            const BrcbRepeatParams qRepeat{static_cast<uint16_t>(Order / 8),
                static_cast<uint16_t>(Order)};
            const uint8_t stride = angleLanes / 8;
            const UnaryRepeatParams unary{1, 1, stride, stride};
            const BinaryRepeatParams binary{1, 1, 1, stride, stride, stride};
            PrepareResidentNormMap(pairs, kPad, pitch);
            if (Order == 24 && order24ReduceMode_ == 1 && colsPad == 24 && kPad > 1) {
                for (int32_t row = 0; row < panelValues; ++row)
                    for (int32_t chunk = 0; chunk < 3; ++chunk)
                        nextTransposeIdx_.SetValue(chunk * 128 + row,
                            static_cast<uint32_t>((3 * row + chunk) * sizeof(float)));
                S2V();
            }
            Duplicate(params_, 0.0f, 3 * pitch);
            Duplicate(bPanelA, 0.0f, 2 * panelFloats);
            if (computeQ) Duplicate(qPanelA, 0.0f, 2 * qPanelFloats);
            for (int32_t pair = 0; pair < pairs; ++pair) {
                const auto rows = SmallCyclicPivotPairForRound(Order, 0, pair);
                for (int32_t k = 0; k < count; ++k) {
                    const int32_t lane = laneMap[k];
                    CopyResidentRowBlockWidth(bPanelA[pair * pairFloats + k * colsPad],
                        g_[rows.row0 * originalRowFloats + lane * colsPad], 1, colsPad);
                    CopyResidentRowBlockWidth(bPanelA[panelFloats + pair * pairFloats + k * colsPad],
                        g_[rows.row1 * originalRowFloats + lane * colsPad], 1, colsPad);
                    if (computeQ) {
                        CopyResidentRowBlockWidth(qPanelA[pair * qPairFloats + k * Order],
                            residentQ_[rows.row0 * originalQRowFloats + lane * Order], 1, Order);
                        CopyResidentRowBlockWidth(qPanelA[qPanelFloats + pair * qPairFloats + k * Order],
                            residentQ_[rows.row1 * originalQRowFloats + lane * Order], 1, Order);
                    }
                }
            }
            bool bInA = true, qInA = true;
            int32_t nextWidth = kPad;
            while (true) {
                for (int32_t i = 0; i < pitch; ++i) {
                    const int32_t lane = i % kPad;
                    broadcast_[i].SetValue(0, i < panelValues && lane < count && !done[lane] ? 1.0f : 0.0f);
                }
                S2V();
                CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ,
                    angleLanes, angleRepeat, unary);
                const int32_t stallThreshold = minSweeps + 10;
                bool stallCheck = false;
                for (int32_t k = 0; k < count; ++k)
                    if (!done[k] && rowSweeps[k] >= stallThreshold) stallCheck = true;
                Duplicate(params_[14 * pitch], 0.0f, pitch);
                Duplicate(params_[13 * pitch], 1.0f, pitch);
                if (stallCheck) Duplicate(broadcast_, 0.0f, pitch);
                int32_t currentSweep = 0;
                for (int32_t lane = 0; lane < count; ++lane)
                    if (!done[lane] && rowSweeps[lane] > currentSweep) currentSweep = rowSweeps[lane];
                for (int32_t round = 0; round < Order - 1; ++round) {
                    auto src = bInA ? bPanelA : bPanelB;
                    auto dst = bInA ? bPanelB : bPanelA;
                    if (round % kResidentNormRefreshPeriod == 0) {
                        Mul(products, src, src, panelFloats);
                        ReduceNarrowPanel<Order>(params_, products, colsPad, panelValues, pitch, kPad);
                        Mul(products, src[panelFloats], src[panelFloats], panelFloats);
                        ReduceNarrowPanel<Order>(params_[pitch], products, colsPad, panelValues, pitch, kPad);
                    }
                    Mul(products, src, src[panelFloats], panelFloats);
                    ReduceNarrowPanel<Order>(params_[2 * pitch], products, colsPad, panelValues, pitch, kPad);
                    Select(params_[2 * pitch], participantMask_, params_[2 * pitch], 0.0f,
                        SELMODE::VSEL_TENSOR_SCALAR_MODE, angleLanes, angleRepeat, binary);
                    RotationThresholdRepeated(params_, activeMask_, angleLanes, angleRepeat, pitch, EarlyTolerance(tol, currentSweep, false, maxSweeps), false);
                    RotationCoefficientsRepeated(params_, activeMask_, signMask_, angleLanes, angleRepeat, pitch, currentSweep < deRijkSweeps_, microPolicy_);
                    if (stallCheck) AccumulateStallFlags(params_, broadcast_, activeMask_, angleLanes, angleRepeat, pitch, tol);
                    if (!(microPolicy_ & 2) || round < Order - 2)
                    UpdateResidentNormCache(params_, normU, normV, nextU, nextV,
                        pitch, angleLanes, angleRepeat, pairs, kPad);
                    for (int32_t col = 0; col < colsPad; col += 8) {
                        Brcb(cosine[col], params_[11 * pitch], brcbRepeat, bRepeat);
                        Brcb(sine[col], params_[12 * pitch], brcbRepeat, bRepeat);
                    }
                    if (computeQ && colsPad == Order) {
                        auto qs = qInA ? qPanelA : qPanelB, qd = qInA ? qPanelB : qPanelA;
                        RotateResidentRingShiftPanelsInterleaved(src, src[panelFloats], dst, dst[panelFloats],
                            qs, qs[qPanelFloats], qd, qd[qPanelFloats], cosine, sine, pairs, pairFloats);
                    } else {
                        RotateResidentRingShiftPanel(src, src[panelFloats], dst, dst[panelFloats], cosine, sine, pairs, pairFloats);
                        if (computeQ) {
                            for (int32_t col = 0; col < Order; col += 8) {
                                Brcb(cosine[col], params_[11 * pitch], brcbRepeat, qRepeat);
                                Brcb(sine[col], params_[12 * pitch], brcbRepeat, qRepeat);
                            }
                            auto qs = qInA ? qPanelA : qPanelB, qd = qInA ? qPanelB : qPanelA;
                            RotateResidentRingShiftPanel(qs, qs[qPanelFloats], qd, qd[qPanelFloats], cosine, sine, pairs, qPairFloats);
                        }
                    }
                    bInA = !bInA;
                    if (computeQ) qInA = !qInA;
                }
                VectorToScalar();
                int32_t activeCount = 0;
                for (int32_t lane = 0; lane < count; ++lane) {
                    if (done[lane]) continue;
                    const bool checkStall = stallCheck && rowSweeps[lane] >= stallThreshold;
                    completed[lane] = ++rowSweeps[lane];
                    int32_t active = 0, hardActive = 0;
                    for (int32_t pair = 0; pair < pairs; ++pair) {
                        active += static_cast<int32_t>(params_[14 * pitch + pair * kPad + lane].GetValue(0) + 0.5f);
                        if (checkStall) hardActive += static_cast<int32_t>(broadcast_[pair * kPad + lane].GetValue(0) + 0.5f);
                    }
                    if (active > 0 && checkStall && hardActive == 0) active = 0;
                    remaining[lane] = active;
                    if (active == 0) hitZero[lane] = true;
                    if ((active == 0 && (rowSweeps[lane] >= minSweeps && (maxSweeps <= EarlyThresholdSweepCount() || rowSweeps[lane] > EarlyThresholdSweepCount()))) || rowSweeps[lane] >= maxSweeps) done[lane] = true;
                    if (!done[lane]) ++activeCount;
                }
                if (activeCount == 0) { nextWidth = 0; break; }
                nextWidth = NextNarrowWidth(kPad, activeCount);
                if (nextWidth < kPad) break;
            }
            auto finalB = bInA ? bPanelA : bPanelB;
            auto finalQ = qInA ? qPanelA : qPanelB;
            for (int32_t pair = 0; pair < pairs; ++pair) {
                const auto rows = SmallCyclicPivotPairForRound(Order, 0, pair);
                for (int32_t k = 0; k < count; ++k) {
                    const int32_t lane = laneMap[k];
                    CopyResidentRowBlockWidth(g_[rows.row0 * originalRowFloats + lane * colsPad],
                        finalB[pair * pairFloats + k * colsPad], 1, colsPad);
                    CopyResidentRowBlockWidth(g_[rows.row1 * originalRowFloats + lane * colsPad],
                        finalB[panelFloats + pair * pairFloats + k * colsPad], 1, colsPad);
                    if (computeQ) {
                        CopyResidentRowBlockWidth(residentQ_[rows.row0 * originalQRowFloats + lane * Order],
                            finalQ[pair * qPairFloats + k * Order], 1, Order);
                        CopyResidentRowBlockWidth(residentQ_[rows.row1 * originalQRowFloats + lane * Order],
                            finalQ[qPanelFloats + pair * qPairFloats + k * Order], 1, Order);
                    }
                }
            }
            for (int32_t k = 0; k < count; ++k) {
                const int32_t lane = laneMap[k];
                originalDone[lane] = done[k]; originalSweeps[lane] = rowSweeps[k];
                originalCompleted[lane] = completed[k]; originalHitZero[lane] = hitZero[k];
                originalRemaining[lane] = remaining[k];
            }
            if (nextWidth == 0) return;
            kPad = nextWidth;
        }
    }

    template<int32_t Order>
    __aicore__ inline void ReduceNarrowPanel(LocalTensor<float> dst,
        LocalTensor<float> src, int32_t colsPad, int32_t rows, int32_t pitch, int32_t kPad)
    {
        if (Order == 32 && colsPad == 32 && kPad > 1) {
            ReduceResidentOrder32Panel(dst, src, params_[3 * pitch], rows);
        } else if (Order == 24 && colsPad == 24 && order24ReduceMode_ == 1 && kPad > 1) {
            auto reduction = memory_[10752];
            BlockReduceSum(reduction, src, rows * 3 / 8, 64, 1, 1, 8);
            Gather(dst, reduction, nextTransposeIdx_, 0, rows);
            Gather(params_[3 * pitch], reduction, nextTransposeIdx_[128], 0, rows);
            Add(dst, dst, params_[3 * pitch], rows);
            Gather(params_[4 * pitch], reduction, nextTransposeIdx_[256], 0, rows);
            Add(dst, dst, params_[4 * pitch], rows);
        } else {
            WholeReduceSum(dst, src, colsPad, rows, 1, 1, colsPad / 8);
        }
    }


    __aicore__ inline void SolveResidentTailOrder32(int32_t tailCount, int32_t kPad,
        int32_t colsPad, bool* done, int32_t* rowSweeps, int32_t* completed,
        bool* hitZero, int32_t* remainingRotations, int32_t minSweeps,
        int32_t maxSweeps, bool fixed, float tol, bool computeQ)
    {
        if (tailCount == 1) {
            SolveResidentTailOrder32Single(colsPad, done, rowSweeps, completed,
                hitZero, remainingRotations, minSweeps, maxSweeps, fixed, tol, computeQ);
            return;
        }
        constexpr int32_t pairCount = 16;
        const int32_t valuesPerField = pairCount * kPad;
        const int32_t angleRepeat = (valuesPerField + 63) / 64;
        const int32_t angleLanes = valuesPerField < 64 ? valuesPerField : 64;
        const int32_t brcbRepeat = valuesPerField / 8;
        const int32_t pairFloats = kPad * colsPad;
        const int32_t panelFloats = pairCount * pairFloats;
        const int32_t qPairFloats = kPad * d_;
        const int32_t qPanelFloats = pairCount * qPairFloats;
        const int32_t qRowFloats = tailCount * d_;
        LocalTensor<float> qPanelA = residentQ_;
        LocalTensor<float> qPanelB = order32QPanelB_;
        LocalTensor<float> normU = params_;
        LocalTensor<float> normV = params_[valuesPerField];
        LocalTensor<float> nextNormU = tmp2_;
        LocalTensor<float> nextNormV = tmp2_[valuesPerField];
        const BrcbRepeatParams bRepeat{static_cast<uint16_t>(colsPad / 8),
            static_cast<uint16_t>(colsPad)};
        const BrcbRepeatParams qRepeat{static_cast<uint16_t>(d_ / 8),
            static_cast<uint16_t>(d_)};
        PrepareResidentNormMap(pairCount, kPad, valuesPerField);

        bool anyInitial = false;
        for (int32_t k = 0; k < tailCount; ++k)
            anyInitial = anyInitial || !done[k];
        if (!anyInitial) return;
        bool bInTrans = true;
        bool qInA = true;

        const int32_t rowFloats = tailCount * colsPad;
        if (tailCount < kPad) {
            Duplicate(trans_, 0.0f, 2 * panelFloats);
        }
        if (computeQ) {
            if (tailCount < kPad && qPanelFloats > panelFloats)
                Duplicate(trans_, 0.0f, 2 * qPanelFloats);
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                CopyResidentRowBlockWidth(trans_[pair * qPairFloats],
                    residentQ_[rows.row0 * qRowFloats], tailCount, d_);
                CopyResidentRowBlockWidth(trans_[qPanelFloats + pair * qPairFloats],
                    residentQ_[rows.row1 * qRowFloats], tailCount, d_);
            }
            CopyRotationBuffer(residentQ_, trans_, 2 * qPanelFloats);
        }
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(trans_[pair * pairFloats],
                g_[rows.row0 * rowFloats], tailCount, colsPad);
            CopyResidentRowBlockWidth(trans_[panelFloats + pair * pairFloats],
                g_[rows.row1 * rowFloats], tailCount, colsPad);
        }
        if (tailCount < kPad) {
            Duplicate(g_, 0.0f, 2 * panelFloats);
        }
        int32_t narrowWidth = kPad;
        while (true) {
            bool anyParticipant = false;
            for (int32_t k = 0; k < tailCount; ++k)
                anyParticipant = anyParticipant || !done[k];
            if (!anyParticipant) break;

            for (int32_t pair = 0; pair < pairCount; ++pair) {
                for (int32_t lane = 0; lane < kPad; ++lane) {
                    const int32_t item = pair * kPad + lane;
                    const bool completedLane = lane >= tailCount || done[lane];
                    broadcast_[item].SetValue(0, SmallResidentLaneParticipates(
                        lane, tailCount, completedLane) ? 1.0f : 0.0f);
                }
            }
            SetFlag<HardEvent::S_V>(s2v_);
            WaitFlag<HardEvent::S_V>(s2v_);
            const uint8_t angleStride = static_cast<uint8_t>(angleLanes / 8);
            const UnaryRepeatParams participantRepeat{1, 1, angleStride, angleStride};
            const BinaryRepeatParams participantBinary{1, 1, 1, angleStride, angleStride, angleStride};
            CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ,
                angleLanes, angleRepeat, participantRepeat);

            const int32_t stallThreshold = minSweeps + 10;
            bool stallCheck = false;
            if (!fixed) {
                for (int32_t k = 0; k < tailCount; ++k) {
                    if (!done[k] && rowSweeps[k] >= stallThreshold) {
                        stallCheck = true;
                        break;
                    }
                }
            }
            Duplicate(params_[14 * valuesPerField], 0.0f, valuesPerField);
            Duplicate(params_[13 * valuesPerField], 1.0f, angleLanes,
                angleRepeat, 1, angleLanes / 8);
            if (stallCheck) Duplicate(broadcast_, 0.0f, valuesPerField);

                int32_t currentSweep = 0;
                for (int32_t lane = 0; lane < tailCount; ++lane)
                    if (!done[lane] && rowSweeps[lane] > currentSweep) currentSweep = rowSweeps[lane];
            for (int32_t round = 0; round < d_ - 1; ++round) {
                LocalTensor<float> srcB = bInTrans ? trans_ : g_;
                LocalTensor<float> dstB = bInTrans ? g_ : trans_;
                auto srcU = srcB;
                auto srcV = srcB[panelFloats];
                auto dstU = dstB;
                auto dstV = dstB[panelFloats];

                if ((round % kResidentNormRefreshPeriod) == 0) {
                    Mul(rNext_, srcU, srcU, panelFloats);
                    if (colsPad == 32) {
                        ReduceResidentOrder32Panel(params_, rNext_,
                            params_[3 * valuesPerField], valuesPerField);
                    } else {
                        WholeReduceSum(params_, rNext_, colsPad, valuesPerField,
                            1, 1, colsPad / 8);
                    }
                    Mul(rNext_, srcV, srcV, panelFloats);
                    if (colsPad == 32) {
                        ReduceResidentOrder32Panel(params_[valuesPerField], rNext_,
                            params_[3 * valuesPerField], valuesPerField);
                    } else {
                        WholeReduceSum(params_[valuesPerField], rNext_, colsPad,
                            valuesPerField, 1, 1, colsPad / 8);
                    }
                }
                Mul(rNext_, srcU, srcV, panelFloats);
                if (colsPad == 32) {
                    ReduceResidentOrder32Panel(params_[2 * valuesPerField], rNext_,
                        params_[3 * valuesPerField], valuesPerField);
                } else {
                    WholeReduceSum(params_[2 * valuesPerField], rNext_, colsPad,
                        valuesPerField, 1, 1, colsPad / 8);
                }

                // Mask only the cross term: when a lane is inactive, c=0
                // makes the threshold false regardless of its row norms.
                Select(params_[2 * valuesPerField], participantMask_,
                    params_[2 * valuesPerField], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    angleLanes, angleRepeat, participantBinary);
                RotationThresholdRepeated(params_, activeMask_, angleLanes,
                    angleRepeat, valuesPerField, EarlyTolerance(tol, currentSweep, fixed, maxSweeps), false);
                RotationCoefficientsRepeated(params_, activeMask_, signMask_,
                    angleLanes, angleRepeat, valuesPerField, !fixed && currentSweep < deRijkSweeps_, microPolicy_);
                if (stallCheck) {
                    AccumulateStallFlags(params_, broadcast_, activeMask_,
                        angleLanes, angleRepeat, valuesPerField, tol);
                }
                if (!(microPolicy_ & 2) || round < d_ - 2)
                UpdateResidentNormCache(params_, normU, normV, nextNormU,
                    nextNormV, valuesPerField, angleLanes, angleRepeat,
                    pairCount, kPad);

                auto csSrc = params_[11 * valuesPerField];
                auto snSrc = params_[12 * valuesPerField];
                for (int32_t colBlk = 0; colBlk < colsPad; colBlk += 8) {
                    Brcb(cos_[colBlk], csSrc, static_cast<uint8_t>(brcbRepeat), bRepeat);
                    Brcb(sin_[colBlk], snSrc, static_cast<uint8_t>(brcbRepeat), bRepeat);
                }

                if (computeQ && colsPad == d_) {
                    auto qSrc = qInA ? qPanelA : qPanelB;
                    auto qDst = qInA ? qPanelB : qPanelA;
                    RotateResidentRingShiftPanelsInterleaved(srcU, srcV,
                        dstU, dstV, qSrc, qSrc[qPanelFloats], qDst,
                        qDst[qPanelFloats], cos_, sin_, pairCount, pairFloats);
                } else {
                    RotateResidentRingShiftPanel(srcU, srcV, dstU, dstV,
                        cos_, sin_, pairCount, pairFloats);

                    if (computeQ) {
                        for (int32_t colBlk = 0; colBlk < d_; colBlk += 8) {
                            Brcb(cos_[colBlk], csSrc, static_cast<uint8_t>(brcbRepeat), qRepeat);
                            Brcb(sin_[colBlk], snSrc, static_cast<uint8_t>(brcbRepeat), qRepeat);
                        }
                        auto qSrc = qInA ? qPanelA : qPanelB;
                        auto qDst = qInA ? qPanelB : qPanelA;
                        RotateResidentRingShiftPanel(qSrc, qSrc[qPanelFloats],
                            qDst, qDst[qPanelFloats], cos_, sin_, pairCount,
                            qPairFloats);
                    }
                }
                bInTrans = !bInTrans;
                if (computeQ) qInA = !qInA;
            }

            VectorToScalar();
            bool allDone = true;
            for (int32_t lane = 0; lane < tailCount; ++lane) {
                if (done[lane]) continue;
                const bool checkStall = stallCheck && rowSweeps[lane] >= stallThreshold;
                ++rowSweeps[lane];
                completed[lane] = rowSweeps[lane];
                int32_t active = 0;
                for (int32_t pair = 0; pair < pairCount; ++pair)
                    active += static_cast<int32_t>(params_[14 * valuesPerField +
                        pair * kPad + lane].GetValue(0) + 0.5f);
                if (active > 0 && checkStall) {
                    int32_t hardActive = 0;
                    for (int32_t pair = 0; pair < pairCount; ++pair)
                        hardActive += static_cast<int32_t>(
                            broadcast_[pair * kPad + lane].GetValue(0) + 0.5f);
                    if (hardActive == 0) active = 0;
                }
                remainingRotations[lane] = active;
                if (active == 0) hitZero[lane] = true;
                if (!fixed && active == 0 && (rowSweeps[lane] >= minSweeps && (maxSweeps <= EarlyThresholdSweepCount() || rowSweeps[lane] > EarlyThresholdSweepCount()))) done[lane] = true;
                if (rowSweeps[lane] >= maxSweeps) done[lane] = true;
                allDone = allDone && done[lane];
            }
            if (allDone) break;
            if (!fixed && narrowPolicy_ > 0) {
                int32_t activeCount = 0;
                for (int32_t lane = 0; lane < tailCount; ++lane)
                    if (!done[lane]) ++activeCount;
                narrowWidth = NextNarrowWidth(kPad, activeCount);
                if (narrowWidth < kPad) break;
            }
        }

        LocalTensor<float> curB = bInTrans ? trans_ : g_;
        LocalTensor<float> scratchB = bInTrans ? g_ : trans_;
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(scratchB[rows.row0 * rowFloats],
                curB[pair * pairFloats], tailCount, colsPad);
            CopyResidentRowBlockWidth(scratchB[rows.row1 * rowFloats],
                curB[panelFloats + pair * pairFloats], tailCount, colsPad);
        }
        if (!bInTrans)
            CopyRotationBuffer(g_, scratchB, d_ * rowFloats);
        if (computeQ) {
            auto finalQ = qInA ? qPanelA : qPanelB;
            auto compactQ = qInA ? qPanelB : qPanelA;
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                CopyResidentRowBlockWidth(compactQ[rows.row0 * qRowFloats],
                    finalQ[pair * qPairFloats], tailCount, d_);
                CopyResidentRowBlockWidth(compactQ[rows.row1 * qRowFloats],
                    finalQ[qPanelFloats + pair * qPairFloats], tailCount, d_);
            }
            if (qInA)
                CopyRotationBuffer(residentQ_, compactQ, d_ * qRowFloats);
        }
        if (narrowWidth < kPad)
            SolveResidentNarrow<32>(tailCount, narrowWidth, colsPad, done,
                rowSweeps, completed, hitZero, remainingRotations,
                minSweeps, maxSweeps, tol, computeQ);
    }

    __aicore__ inline void ReduceResidentOrder24Panel(LocalTensor<float> dst,
        LocalTensor<float> src, int32_t colsPad, int32_t rows, int32_t fieldStride)
    {
        if (order24ReduceMode_ == 1 && colsPad == 24) {
            // r_ is dead throughout Resident B/Q ping-pong. Three contiguous
            // 8-float chunks per row are reduced with full vector masks.
            BlockReduceSum(r_, src, rows * 3 / 8, 64, 1, 1, 8);
            Gather(dst, r_, nextTransposeIdx_, 0, rows);
            Gather(params_[3 * fieldStride], r_, nextTransposeIdx_[128], 0, rows);
            Add(dst, dst, params_[3 * fieldStride], rows);
            Gather(params_[4 * fieldStride], r_, nextTransposeIdx_[256], 0, rows);
            Add(dst, dst, params_[4 * fieldStride], rows);
        } else {
            WholeReduceSum(dst, src, colsPad, rows, 1, 1, colsPad / 8);
        }
    }

    __aicore__ inline void SolveResidentTailOrder24(int32_t tailCount, int32_t kPad,
        int32_t colsPad, bool* done, int32_t* rowSweeps, int32_t* completed,
        bool* hitZero, int32_t* remainingRotations, int32_t minSweeps,
        int32_t maxSweeps, bool fixed, float tol, bool computeQ)
    {
        if (tailCount == 1) {
            SolveResidentTailOrder24Single(colsPad, done, rowSweeps, completed,
                hitZero, remainingRotations, minSweeps, maxSweeps, fixed, tol, computeQ);
            return;
        }
        constexpr int32_t pairCount = 12;
        const int32_t panelValuesPerField = pairCount * kPad;
        const int32_t valuesPerField = kPad <= 4 ? 64 : 128;
        const int32_t panelFloats = SmallResidentPanelFloats(24, kPad, colsPad);
        const int32_t pairFloats = kPad * colsPad;
        const int32_t qPairFloats = kPad * d_;
        const int32_t qPanelFloats = SmallResidentQPanelFloats(24, kPad);
        constexpr int32_t angleLanes = 64;
        const int32_t angleRepeat = valuesPerField / 64;
        const int32_t brcbRepeat = panelValuesPerField / 8;
        LocalTensor<float> normU = tmp_;
        LocalTensor<float> normV = tmp_[valuesPerField];
        LocalTensor<float> nextNormU = tmp2_;
        LocalTensor<float> nextNormV = tmp2_[valuesPerField];
        if (microPolicy_ & 4) { normU = params_; normV = params_[valuesPerField]; }
        const BrcbRepeatParams bRepeat{static_cast<uint16_t>(colsPad / 8),
            static_cast<uint16_t>(colsPad)};
        const BrcbRepeatParams qRepeat{static_cast<uint16_t>(d_ / 8),
            static_cast<uint16_t>(d_)};
        const int32_t repeatStride = angleLanes / 8;
        const UnaryRepeatParams participantRepeat{1, 1,
            static_cast<uint8_t>(repeatStride), static_cast<uint8_t>(repeatStride)};
        const BinaryRepeatParams participantBinary{1, 1, 1,
            static_cast<uint8_t>(repeatStride), static_cast<uint8_t>(repeatStride),
            static_cast<uint8_t>(repeatStride)};
        if (order24ReduceMode_ == 1 && colsPad == 24) {
            for (int32_t row = 0; row < panelValuesPerField; ++row)
                for (int32_t chunk = 0; chunk < 3; ++chunk)
                    nextTransposeIdx_.SetValue(chunk * 128 + row,
                        static_cast<uint32_t>((3 * row + chunk) * sizeof(float)));
            S2V();
        }

        PrepareResidentNormMap(pairCount, kPad, valuesPerField);

        bool anyInitial = false;
        for (int32_t k = 0; k < tailCount; ++k)
            anyInitial = anyInitial || !done[k];
        if (!anyInitial) return;

        const int32_t rowFloats = tailCount * colsPad;
        const int32_t qRowFloats = tailCount * d_;
        // The dot reductions produce 96 real pivots. Initialize the padded
        // tail of each angle field so the 64x2 vector repeats stay in-bounds.
        Duplicate(params_[panelValuesPerField], 0.0f,
            valuesPerField - panelValuesPerField);
        Duplicate(params_[valuesPerField + panelValuesPerField], 0.0f,
            valuesPerField - panelValuesPerField);
        Duplicate(params_[2 * valuesPerField + panelValuesPerField], 0.0f,
            valuesPerField - panelValuesPerField);
        Duplicate(broadcast_[panelValuesPerField], 0.0f,
            valuesPerField - panelValuesPerField);
        if (tailCount < kPad) Duplicate(trans_, 0.0f, 2 * panelFloats);
        if (computeQ) {
            // Pack the compact row-major Q into 24-column pair panels.
            Duplicate(sortScratch_, 0.0f, 2 * qPanelFloats);
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                Copy(sortScratch_[pair * qPairFloats],
                    residentQ_[rows.row0 * qRowFloats], static_cast<uint64_t>(d_),
                    static_cast<uint8_t>(tailCount), {1, 1, 3, 3});
                Copy(sortScratch_[qPanelFloats + pair * qPairFloats],
                    residentQ_[rows.row1 * qRowFloats], static_cast<uint64_t>(d_),
                    static_cast<uint8_t>(tailCount), {1, 1, 3, 3});
            }
            PipeBarrier<PIPE_V>();
        }
        LocalTensor<float> qPanelA = sortScratch_;
        LocalTensor<float> qPanelB = residentQ_;
        bool bInTrans = true;
        bool qInA = true;
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(trans_[pair * pairFloats],
                g_[rows.row0 * rowFloats], tailCount, colsPad);
            CopyResidentRowBlockWidth(trans_[panelFloats + pair * pairFloats],
                g_[rows.row1 * rowFloats], tailCount, colsPad);
        }
        if (tailCount < kPad) Duplicate(g_, 0.0f, 2 * panelFloats);
        int32_t narrowWidth = kPad;
        while (true) {
            bool anyParticipant = false;
            for (int32_t k = 0; k < tailCount; ++k)
                anyParticipant = anyParticipant || !done[k];
            if (!anyParticipant) break;

            for (int32_t pair = 0; pair < pairCount; ++pair) {
                for (int32_t lane = 0; lane < kPad; ++lane) {
                    const int32_t item = pair * kPad + lane;
                    const bool completedLane = lane >= tailCount || done[lane];
                    broadcast_[item].SetValue(0, SmallResidentLaneParticipates(
                        lane, tailCount, completedLane) ? 1.0f : 0.0f);
                }
            }
            SetFlag<HardEvent::S_V>(s2v_);
            WaitFlag<HardEvent::S_V>(s2v_);
            CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ,
                angleLanes, angleRepeat, participantRepeat);

            const int32_t stallThreshold = minSweeps + 10;
            bool stallCheck = false;
            if (!fixed) {
                for (int32_t k = 0; k < tailCount; ++k) {
                    if (!done[k] && rowSweeps[k] >= stallThreshold) {
                        stallCheck = true;
                        break;
                    }
                }
            }
            Duplicate(params_[14 * valuesPerField], 0.0f, valuesPerField);
            Duplicate(params_[13 * valuesPerField], 1.0f, angleLanes,
                angleRepeat, 1, angleLanes / 8);
            if (stallCheck) Duplicate(broadcast_, 0.0f, valuesPerField);

                int32_t currentSweep = 0;
                for (int32_t lane = 0; lane < tailCount; ++lane)
                    if (!done[lane] && rowSweeps[lane] > currentSweep) currentSweep = rowSweeps[lane];
            for (int32_t round = 0; round < d_ - 1; ++round) {
                LocalTensor<float> srcB = bInTrans ? trans_ : g_;
                LocalTensor<float> dstB = bInTrans ? g_ : trans_;
                auto srcU = srcB;
                auto srcV = srcB[panelFloats];
                auto dstU = dstB;
                auto dstV = dstB[panelFloats];

                if ((round % kResidentNormRefreshPeriod) == 0) {
                    Mul(rNext_, srcU, srcU, panelFloats);
                    ReduceResidentOrder24Panel(params_, rNext_, colsPad,
                        panelValuesPerField, valuesPerField);
                    Mul(rNext_, srcV, srcV, panelFloats);
                    ReduceResidentOrder24Panel(params_[valuesPerField], rNext_, colsPad,
                        panelValuesPerField, valuesPerField);
                    if (!(microPolicy_ & 4)) {
                        CopyRotationBuffer(normU, params_, valuesPerField);
                        CopyRotationBuffer(normV, params_[valuesPerField], valuesPerField);
                    }
                } else if (!(microPolicy_ & 4)) {
                    CopyRotationBuffer(params_, normU, valuesPerField);
                    CopyRotationBuffer(params_[valuesPerField], normV, valuesPerField);
                }
                Mul(rNext_, srcU, srcV, panelFloats);
                ReduceResidentOrder24Panel(params_[2 * valuesPerField], rNext_, colsPad,
                    panelValuesPerField, valuesPerField);

                // c=0 is sufficient to suppress rotation for inactive lanes.
                Select(params_[2 * valuesPerField], participantMask_,
                    params_[2 * valuesPerField], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    angleLanes, angleRepeat, participantBinary);
                RotationThresholdRepeated(params_, activeMask_, angleLanes,
                    angleRepeat, valuesPerField, EarlyTolerance(tol, currentSweep, fixed, maxSweeps), false);
                RotationCoefficientsRepeated(params_, activeMask_, signMask_,
                    angleLanes, angleRepeat, valuesPerField, !fixed && currentSweep < deRijkSweeps_, microPolicy_);
                if (stallCheck) {
                    AccumulateStallFlags(params_, broadcast_, activeMask_,
                        angleLanes, angleRepeat, valuesPerField, tol);
                }
                if (!(microPolicy_ & 2) || round < d_ - 2)
                UpdateResidentNormCache(params_, normU, normV, nextNormU,
                    nextNormV, valuesPerField, angleLanes, angleRepeat,
                    pairCount, kPad);

                auto csSrc = params_[11 * valuesPerField];
                auto snSrc = params_[12 * valuesPerField];
                for (int32_t colBlk = 0; colBlk < colsPad; colBlk += 8) {
                    Brcb(cos_[colBlk], csSrc, static_cast<uint8_t>(brcbRepeat), bRepeat);
                    Brcb(sin_[colBlk], snSrc, static_cast<uint8_t>(brcbRepeat), bRepeat);
                }
                if (computeQ && colsPad == d_) {
                    auto qSrc = qInA ? qPanelA : qPanelB;
                    auto qDst = qInA ? qPanelB : qPanelA;
                    RotateResidentRingShiftPanelsInterleaved(srcU, srcV,
                        dstU, dstV, qSrc, qSrc[qPanelFloats], qDst,
                        qDst[qPanelFloats], cos_, sin_, pairCount, pairFloats);
                } else {
                    RotateResidentRingShiftPanel(srcU, srcV, dstU, dstV,
                        cos_, sin_, pairCount, pairFloats);

                    if (computeQ) {
                        for (int32_t colBlk = 0; colBlk < d_; colBlk += 8) {
                            Brcb(cos_[colBlk], csSrc,
                                static_cast<uint8_t>(brcbRepeat), qRepeat);
                            Brcb(sin_[colBlk], snSrc,
                                static_cast<uint8_t>(brcbRepeat), qRepeat);
                        }
                        auto qSrc = qInA ? qPanelA : qPanelB;
                        auto qDst = qInA ? qPanelB : qPanelA;
                        RotateResidentRingShiftPanel(qSrc, qSrc[qPanelFloats],
                            qDst, qDst[qPanelFloats], cos_, sin_, pairCount,
                            qPairFloats);
                    }
                }
                bInTrans = !bInTrans;
                if (computeQ) qInA = !qInA;
            }

            VectorToScalar();
            bool allDone = true;
            for (int32_t lane = 0; lane < tailCount; ++lane) {
                if (done[lane]) continue;
                const bool checkStall = stallCheck && rowSweeps[lane] >= stallThreshold;
                ++rowSweeps[lane];
                completed[lane] = rowSweeps[lane];
                int32_t active = 0;
                for (int32_t pair = 0; pair < pairCount; ++pair)
                    active += static_cast<int32_t>(params_[14 * valuesPerField +
                        pair * kPad + lane].GetValue(0) + 0.5f);
                if (active > 0 && checkStall) {
                    int32_t hardActive = 0;
                    for (int32_t pair = 0; pair < pairCount; ++pair)
                        hardActive += static_cast<int32_t>(broadcast_[pair * kPad + lane]
                            .GetValue(0) + 0.5f);
                    if (hardActive == 0) active = 0;
                }
                remainingRotations[lane] = active;
                if (active == 0) hitZero[lane] = true;
                if (!fixed && active == 0 && (rowSweeps[lane] >= minSweeps && (maxSweeps <= EarlyThresholdSweepCount() || rowSweeps[lane] > EarlyThresholdSweepCount()))) done[lane] = true;
                if (rowSweeps[lane] >= maxSweeps) done[lane] = true;
                allDone = allDone && done[lane];
            }
            if (allDone) break;
            if (!fixed && narrowPolicy_ > 0) {
                int32_t activeCount = 0;
                for (int32_t lane = 0; lane < tailCount; ++lane)
                    if (!done[lane]) ++activeCount;
                narrowWidth = NextNarrowWidth(kPad, activeCount);
                if (narrowWidth < kPad) break;
            }
        }

        LocalTensor<float> curB = bInTrans ? trans_ : g_;
        LocalTensor<float> scratchB = bInTrans ? g_ : trans_;
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(scratchB[rows.row0 * rowFloats],
                curB[pair * pairFloats], tailCount, colsPad);
            CopyResidentRowBlockWidth(scratchB[rows.row1 * rowFloats],
                curB[panelFloats + pair * pairFloats], tailCount, colsPad);
        }
        if (!bInTrans)
            CopyRotationBuffer(g_, scratchB, d_ * rowFloats);
        if (computeQ) {
            // The rotated panel stays in sortScratch_; compact it only after
            // all rounds have completed so finalization can reuse that area.
            PipeBarrier<PIPE_V>();
            auto finalQ = qInA ? qPanelA : qPanelB;
            auto compactQ = qInA ? qPanelB : qPanelA;
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                Copy(compactQ[rows.row0 * qRowFloats],
                    finalQ[pair * qPairFloats], static_cast<uint64_t>(d_),
                    static_cast<uint8_t>(tailCount), {1, 1, 3, 3});
                Copy(compactQ[rows.row1 * qRowFloats],
                    finalQ[qPanelFloats + pair * qPairFloats],
                    static_cast<uint64_t>(d_), static_cast<uint8_t>(tailCount),
                    {1, 1, 3, 3});
            }
            if (!qInA)
                CopyRotationBuffer(residentQ_, compactQ, d_ * qRowFloats);
        }
        if (narrowWidth < kPad)
            SolveResidentNarrow<24>(tailCount, narrowWidth, colsPad, done,
                rowSweeps, completed, hitZero, remainingRotations,
                minSweeps, maxSweeps, tol, computeQ);
    }

    __aicore__ inline void SolveResidentTailOrder16(int32_t tailCount, int32_t kPad,
        int32_t colsPad, bool* done, int32_t* rowSweeps, int32_t* completed,
        bool* hitZero, int32_t* remainingRotations, int32_t minSweeps,
        int32_t maxSweeps, bool fixed, float tol, bool computeQ)
    {
        if (tailCount == 1) {
            SolveResidentTailOrder16Single(colsPad, done, rowSweeps, completed,
                hitZero, remainingRotations, minSweeps, maxSweeps, fixed, tol, computeQ);
            return;
        }
        constexpr int32_t pairCount = 8;
        const int32_t valuesPerField = pairCount * kPad;
        const int32_t pairFloats = kPad * colsPad;
        const int32_t panelFloats = valuesPerField * colsPad;
        const int32_t qPairFloats = kPad * 16;
        const int32_t qPanelFloats = valuesPerField * 16;
        const int32_t angleRepeat = (valuesPerField + 63) / 64;
        const int32_t angleLanes = valuesPerField < 64 ? valuesPerField : 64;
        const int32_t brcbRepeat = valuesPerField / 8;
        const BrcbRepeatParams bRepeat{static_cast<uint16_t>(colsPad / 8),
            static_cast<uint16_t>(colsPad)};
        const BrcbRepeatParams qRepeat{2, 16};

        PrepareResidentNormMap(pairCount, kPad, valuesPerField);

        bool anyInitial = false;
        for (int32_t k = 0; k < tailCount; ++k)
            anyInitial = anyInitial || !done[k];
        if (!anyInitial) return;

        LocalTensor<float> bPanelA = memory_[28208];
        LocalTensor<float> bPanelB = g_;
        LocalTensor<float> qPanelA = residentQ_;
        LocalTensor<float> qPanelB = memory_[36400];
        LocalTensor<float> dotScratch = rNext_;
        LocalTensor<float> sinB = memory_[16384];
        LocalTensor<float> cosB = memory_[SmallResidentOrder16CoefficientPanelStartFloats()];
        LocalTensor<float> normU = memory_[SmallResidentOrder16NormCacheStartFloats()];
        LocalTensor<float> normV = normU[valuesPerField];
        LocalTensor<float> nextNormU = memory_[SmallResidentOrder16NormCacheStartFloats() + 2 * valuesPerField];
        LocalTensor<float> nextNormV = nextNormU[valuesPerField];
        if (microPolicy_ & 4) { normU = params_; normV = params_[valuesPerField]; }
        bool bInA = true;
        bool qInA = false;

        const int32_t rowFloats = tailCount * colsPad;
        const int32_t qRowFloats = tailCount * 16;
        if (tailCount < kPad) {
            Duplicate(bPanelA, 0.0f, 2 * panelFloats);
            if (computeQ) Duplicate(qPanelB, 0.0f, 2 * qPanelFloats);
        }
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(bPanelA[pair * pairFloats],
                g_[rows.row0 * rowFloats], tailCount, colsPad);
            CopyResidentRowBlockWidth(bPanelA[panelFloats + pair * pairFloats],
                g_[rows.row1 * rowFloats], tailCount, colsPad);
            if (computeQ) {
                CopyResidentRowBlockWidth(qPanelB[pair * qPairFloats],
                    residentQ_[rows.row0 * qRowFloats], tailCount, 16);
                CopyResidentRowBlockWidth(qPanelB[qPanelFloats + pair * qPairFloats],
                    residentQ_[rows.row1 * qRowFloats], tailCount, 16);
            }
        }
        if (tailCount < kPad) {
            Duplicate(bPanelB, 0.0f, 2 * panelFloats);
            if (computeQ) Duplicate(qPanelA, 0.0f, 2 * qPanelFloats);
        }
        int32_t narrowWidth = kPad;
        while (true) {
            bool anyParticipant = false;
            for (int32_t k = 0; k < tailCount; ++k)
                anyParticipant = anyParticipant || !done[k];
            if (!anyParticipant) break;

            for (int32_t pair = 0; pair < pairCount; ++pair) {
                for (int32_t lane = 0; lane < kPad; ++lane) {
                    const int32_t item = pair * kPad + lane;
                    const bool completedLane = lane >= tailCount || done[lane];
                    broadcast_[item].SetValue(0, SmallResidentLaneParticipates(
                        lane, tailCount, completedLane) ? 1.0f : 0.0f);
                }
            }
            SetFlag<HardEvent::S_V>(s2v_);
            WaitFlag<HardEvent::S_V>(s2v_);
            const uint8_t angleStride = static_cast<uint8_t>(angleLanes / 8);
            const UnaryRepeatParams participantRepeat{1, 1, angleStride, angleStride};
            const BinaryRepeatParams participantBinary{1, 1, 1, angleStride, angleStride, angleStride};
            CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ,
                angleLanes, angleRepeat, participantRepeat);

            const int32_t stallThreshold = minSweeps + 10;
            bool stallCheck = false;
            if (!fixed) {
                for (int32_t k = 0; k < tailCount; ++k) {
                    if (!done[k] && rowSweeps[k] >= stallThreshold) {
                        stallCheck = true;
                        break;
                    }
                }
            }
            Duplicate(params_[14 * valuesPerField], 0.0f, valuesPerField);
            Duplicate(params_[13 * valuesPerField], 1.0f, angleLanes,
                angleRepeat, 1, angleLanes / 8);
            if (stallCheck) Duplicate(broadcast_, 0.0f, valuesPerField);

                int32_t currentSweep = 0;
                for (int32_t lane = 0; lane < tailCount; ++lane)
                    if (!done[lane] && rowSweeps[lane] > currentSweep) currentSweep = rowSweeps[lane];
            for (int32_t round = 0; round < d_ - 1; ++round) {
                LocalTensor<float> srcB = bInA ? bPanelA : bPanelB;
                LocalTensor<float> dstB = bInA ? bPanelB : bPanelA;
                auto srcU = srcB;
                auto srcV = srcB[panelFloats];
                auto dstU = dstB;
                auto dstV = dstB[panelFloats];

                if ((round % kResidentNormRefreshPeriod) == 0) {
                    Mul(dotScratch, srcU, srcU, panelFloats);
                    WholeReduceSum(params_, dotScratch, colsPad, valuesPerField,
                        1, 1, colsPad / 8);
                    Mul(dotScratch, srcV, srcV, panelFloats);
                    WholeReduceSum(params_[valuesPerField], dotScratch, colsPad,
                        valuesPerField, 1, 1, colsPad / 8);
                    if (!(microPolicy_ & 4)) {
                        CopyRotationBuffer(normU, params_, valuesPerField);
                        CopyRotationBuffer(normV, params_[valuesPerField], valuesPerField);
                    }
                } else if (!(microPolicy_ & 4)) {
                    CopyRotationBuffer(params_, normU, valuesPerField);
                    CopyRotationBuffer(params_[valuesPerField], normV, valuesPerField);
                }
                Mul(dotScratch, srcU, srcV, panelFloats);
                WholeReduceSum(params_[2 * valuesPerField], dotScratch, colsPad,
                    valuesPerField, 1, 1, colsPad / 8);

                // c=0 is sufficient to suppress rotation for inactive lanes.
                Select(params_[2 * valuesPerField], participantMask_,
                    params_[2 * valuesPerField], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    angleLanes, angleRepeat, participantBinary);
                RotationThresholdRepeated(params_, activeMask_, angleLanes,
                    angleRepeat, valuesPerField, EarlyTolerance(tol, currentSweep, fixed, maxSweeps), false);
                RotationCoefficientsRepeated(params_, activeMask_, signMask_,
                    angleLanes, angleRepeat, valuesPerField, !fixed && currentSweep < deRijkSweeps_, microPolicy_);
                if (stallCheck) {
                    AccumulateStallFlags(params_, broadcast_, activeMask_,
                        angleLanes, angleRepeat, valuesPerField, tol);
                }
                if (!(microPolicy_ & 2) || round < d_ - 2)
                UpdateResidentNormCache(params_, normU, normV, nextNormU,
                    nextNormV, valuesPerField, angleLanes, angleRepeat,
                    pairCount, kPad);

                auto csSrc = params_[11 * valuesPerField];
                auto snSrc = params_[12 * valuesPerField];
                for (int32_t colBlk = 0; colBlk < colsPad; colBlk += 8) {
                    Brcb(cosB[colBlk], csSrc, static_cast<uint8_t>(brcbRepeat), bRepeat);
                    Brcb(sinB[colBlk], snSrc, static_cast<uint8_t>(brcbRepeat), bRepeat);
                }

                if (computeQ && colsPad == d_) {
                    auto qSrc = qInA ? qPanelA : qPanelB;
                    auto qDst = qInA ? qPanelB : qPanelA;
                    RotateResidentRingShiftPanelsInterleaved(srcU, srcV,
                        dstU, dstV, qSrc, qSrc[qPanelFloats], qDst,
                        qDst[qPanelFloats], cosB, sinB, pairCount, pairFloats);
                } else {
                    RotateResidentRingShiftPanel(srcU, srcV, dstU, dstV,
                        cosB, sinB, pairCount, pairFloats);

                    if (computeQ) {
                        for (int32_t colBlk = 0; colBlk < 16; colBlk += 8) {
                            Brcb(cosB[colBlk], csSrc,
                                static_cast<uint8_t>(brcbRepeat), qRepeat);
                            Brcb(sinB[colBlk], snSrc,
                                static_cast<uint8_t>(brcbRepeat), qRepeat);
                        }
                        auto qSrc = qInA ? qPanelA : qPanelB;
                        auto qDst = qInA ? qPanelB : qPanelA;
                        RotateResidentRingShiftPanel(qSrc, qSrc[qPanelFloats],
                            qDst, qDst[qPanelFloats], cosB, sinB, pairCount,
                            qPairFloats);
                    }
                }
                bInA = !bInA;
                if (computeQ) qInA = !qInA;
            }

            VectorToScalar();
            bool allDone = true;
            for (int32_t lane = 0; lane < tailCount; ++lane) {
                if (done[lane]) continue;
                const bool checkStall = stallCheck && rowSweeps[lane] >= stallThreshold;
                ++rowSweeps[lane];
                completed[lane] = rowSweeps[lane];
                int32_t active = 0;
                for (int32_t pair = 0; pair < pairCount; ++pair)
                    active += static_cast<int32_t>(params_[14 * valuesPerField +
                        pair * kPad + lane].GetValue(0) + 0.5f);
                if (active > 0 && checkStall) {
                    int32_t hardActive = 0;
                    for (int32_t pair = 0; pair < pairCount; ++pair)
                        hardActive += static_cast<int32_t>(
                            broadcast_[pair * kPad + lane].GetValue(0) + 0.5f);
                    if (hardActive == 0) active = 0;
                }
                remainingRotations[lane] = active;
                if (active == 0) hitZero[lane] = true;
                if (!fixed && active == 0 && (rowSweeps[lane] >= minSweeps && (maxSweeps <= EarlyThresholdSweepCount() || rowSweeps[lane] > EarlyThresholdSweepCount()))) done[lane] = true;
                if (rowSweeps[lane] >= maxSweeps) done[lane] = true;
                allDone = allDone && done[lane];
            }
            if (allDone) break;
            if (!fixed && narrowPolicy_ > 0) {
                int32_t activeCount = 0;
                for (int32_t lane = 0; lane < tailCount; ++lane)
                    if (!done[lane]) ++activeCount;
                narrowWidth = NextNarrowWidth(kPad, activeCount);
                if (narrowWidth < kPad) break;
            }
        }

        LocalTensor<float> curB = bInA ? bPanelA : bPanelB;
        LocalTensor<float> scratchB = bInA ? bPanelB : bPanelA;
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(scratchB[rows.row0 * rowFloats],
                curB[pair * pairFloats], tailCount, colsPad);
            CopyResidentRowBlockWidth(scratchB[rows.row1 * rowFloats],
                curB[panelFloats + pair * pairFloats], tailCount, colsPad);
        }
        if (!bInA)
            CopyRotationBuffer(g_, scratchB, d_ * rowFloats);
        if (computeQ) {
            auto finalQ = qInA ? qPanelA : qPanelB;
            auto compactQ = qInA ? qPanelB : qPanelA;
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                CopyResidentRowBlockWidth(compactQ[rows.row0 * qRowFloats],
                    finalQ[pair * qPairFloats], tailCount, 16);
                CopyResidentRowBlockWidth(compactQ[rows.row1 * qRowFloats],
                    finalQ[qPanelFloats + pair * qPairFloats], tailCount, 16);
            }
            if (qInA)
                CopyRotationBuffer(residentQ_, compactQ, d_ * qRowFloats);
        }
        if (narrowWidth < kPad)
            SolveResidentNarrow<16>(tailCount, narrowWidth, colsPad, done,
                rowSweeps, completed, hitZero, remainingRotations,
                minSweeps, maxSweeps, tol, computeQ);
    }

    __aicore__ inline void SolveResidentTailOrder8(int32_t tailCount, int32_t kPad,
        int32_t colsPad, bool* done, int32_t* rowSweeps, int32_t* completed,
        bool* hitZero, int32_t* remainingRotations, int32_t minSweeps,
        int32_t maxSweeps, bool fixed, float tol, bool computeQ)
    {
        if (kPad == 1) {
            SolveResidentTailCompactSingle<8>(colsPad, done, rowSweeps, completed,
                hitZero, remainingRotations, minSweeps, maxSweeps, fixed, tol, computeQ);
            return;
        }
        constexpr int32_t pairCount = 4;
        const int32_t valuesPerField = pairCount * kPad;
        const int32_t pairFloats = kPad * colsPad;
        const int32_t panelFloats = valuesPerField * colsPad;
        const int32_t qPairFloats = kPad * 8;
        const int32_t qPanelFloats = valuesPerField * 8;
        const int32_t angleLanes = valuesPerField > 64 ? 64 : valuesPerField;
        const int32_t angleRepeat = (valuesPerField + 63) / 64;
        const int32_t brcbRepeat = valuesPerField / 8;
        const BrcbRepeatParams bRepeat{static_cast<uint16_t>(colsPad / 8),
            static_cast<uint16_t>(colsPad)};
        const BrcbRepeatParams qRepeat{1, 8};

        bool anyInitial = false;
        for (int32_t k = 0; k < tailCount; ++k)
            anyInitial = anyInitial || !done[k];
        if (!anyInitial) return;

        const auto layout = SmallResidentOrder8Layout();
        PrepareResidentNormMap(pairCount, kPad, valuesPerField);
        LocalTensor<float> bPanelA = memory_[layout.b0.begin];
        LocalTensor<float> bPanelB = memory_[layout.b1.begin];
        LocalTensor<float> qPanelA = memory_[layout.q0.begin];
        LocalTensor<float> qPanelB = memory_[layout.q1.begin];
        LocalTensor<float> dotScratch = memory_[layout.dot.begin];
        LocalTensor<float> cosQ = memory_[layout.cosQ.begin];
        LocalTensor<float> sinQ = memory_[layout.sinQ.begin];
        LocalTensor<float> normU = tmp_;
        LocalTensor<float> normV = tmp_[valuesPerField];
        LocalTensor<float> nextNormU = tmp2_;
        LocalTensor<float> nextNormV = tmp2_[valuesPerField];
        if (microPolicy_ & 4) { normU = params_; normV = params_[valuesPerField]; }
        bool bInA = true;
        bool qInA = true;

        const int32_t rowFloats = tailCount * colsPad;
        const int32_t qRowFloats = tailCount * 8;
        if (tailCount < kPad) {
            Duplicate(bPanelA, 0.0f, 2 * panelFloats);
            Duplicate(bPanelB, 0.0f, 2 * panelFloats);
            if (computeQ) {
                Duplicate(qPanelA, 0.0f, 2 * qPanelFloats);
                Duplicate(qPanelB, 0.0f, 2 * qPanelFloats);
            }
        }
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(bPanelA[pair * pairFloats],
                g_[rows.row0 * rowFloats], tailCount, colsPad);
            CopyResidentRowBlockWidth(bPanelA[panelFloats + pair * pairFloats],
                g_[rows.row1 * rowFloats], tailCount, colsPad);
            if (computeQ) {
                CopyResidentRowBlockWidth(qPanelA[pair * qPairFloats],
                    residentQ_[rows.row0 * qRowFloats], tailCount, 8);
                CopyResidentRowBlockWidth(qPanelA[qPanelFloats + pair * qPairFloats],
                    residentQ_[rows.row1 * qRowFloats], tailCount, 8);
            }
        }
        while (true) {
            bool anyParticipant = false;
            for (int32_t k = 0; k < tailCount; ++k)
                anyParticipant = anyParticipant || !done[k];
            if (!anyParticipant) break;

            for (int32_t pair = 0; pair < pairCount; ++pair) {
                for (int32_t lane = 0; lane < kPad; ++lane) {
                    const int32_t item = pair * kPad + lane;
                    const bool completedLane = lane >= tailCount || done[lane];
                    broadcast_[item].SetValue(0, SmallResidentLaneParticipates(
                        lane, tailCount, completedLane) ? 1.0f : 0.0f);
                }
            }
            SetFlag<HardEvent::S_V>(s2v_);
            WaitFlag<HardEvent::S_V>(s2v_);
            const uint8_t repStride = static_cast<uint8_t>(angleLanes / 8);
            const UnaryRepeatParams participantRepeat{1, 1, repStride, repStride};
            const BinaryRepeatParams participantBinary{1, 1, 1, repStride, repStride, repStride};
            CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ,
                angleLanes, angleRepeat, participantRepeat);

            const int32_t stallThreshold = minSweeps + 10;
            bool stallCheck = false;
            if (!fixed) {
                for (int32_t k = 0; k < tailCount; ++k) {
                    if (!done[k] && rowSweeps[k] >= stallThreshold) {
                        stallCheck = true;
                        break;
                    }
                }
            }
            Duplicate(params_[14 * valuesPerField], 0.0f, valuesPerField);
            Duplicate(params_[13 * valuesPerField], 1.0f, angleLanes,
                angleRepeat, 1, angleLanes / 8);
            if (stallCheck) Duplicate(broadcast_, 0.0f, valuesPerField);

                int32_t currentSweep = 0;
                for (int32_t lane = 0; lane < tailCount; ++lane)
                    if (!done[lane] && rowSweeps[lane] > currentSweep) currentSweep = rowSweeps[lane];
            for (int32_t round = 0; round < d_ - 1; ++round) {
                LocalTensor<float> srcB = bInA ? bPanelA : bPanelB;
                LocalTensor<float> dstB = bInA ? bPanelB : bPanelA;
                auto srcU = srcB;
                auto srcV = srcB[panelFloats];
                auto dstU = dstB;
                auto dstV = dstB[panelFloats];

                if ((round % kResidentNormRefreshPeriod) == 0) {
                    Mul(dotScratch, srcU, srcU, panelFloats);
                    WholeReduceSum(params_, dotScratch, colsPad, valuesPerField,
                        1, 1, colsPad / 8);
                    Mul(dotScratch, srcV, srcV, panelFloats);
                    WholeReduceSum(params_[valuesPerField], dotScratch, colsPad,
                        valuesPerField, 1, 1, colsPad / 8);
                    if (!(microPolicy_ & 4)) {
                        CopyRotationBuffer(normU, params_, valuesPerField);
                        CopyRotationBuffer(normV, params_[valuesPerField], valuesPerField);
                    }
                } else if (!(microPolicy_ & 4)) {
                    CopyRotationBuffer(params_, normU, valuesPerField);
                    CopyRotationBuffer(params_[valuesPerField], normV, valuesPerField);
                }
                Mul(dotScratch, srcU, srcV, panelFloats);
                WholeReduceSum(params_[2 * valuesPerField], dotScratch, colsPad,
                    valuesPerField, 1, 1, colsPad / 8);

                // c=0 is sufficient to suppress rotation for inactive lanes.
                Select(params_[2 * valuesPerField], participantMask_,
                    params_[2 * valuesPerField], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    angleLanes, angleRepeat, participantBinary);
                RotationThresholdRepeated(params_, activeMask_, angleLanes,
                    angleRepeat, valuesPerField, EarlyTolerance(tol, currentSweep, fixed, maxSweeps), false);
                RotationCoefficientsRepeated(params_, activeMask_, signMask_,
                    angleLanes, angleRepeat, valuesPerField, !fixed && currentSweep < deRijkSweeps_, microPolicy_);
                if (stallCheck) {
                    AccumulateStallFlags(params_, broadcast_, activeMask_,
                        angleLanes, angleRepeat, valuesPerField, tol);
                }
                if (!(microPolicy_ & 2) || round < d_ - 2)
                UpdateResidentNormCache(params_, normU, normV, nextNormU,
                    nextNormV, valuesPerField, angleLanes, angleRepeat,
                    pairCount, kPad);

                auto csSrc = params_[11 * valuesPerField];
                auto snSrc = params_[12 * valuesPerField];
                for (int32_t colBlk = 0; colBlk < colsPad; colBlk += 8) {
                    Brcb(cos_[colBlk], csSrc, static_cast<uint8_t>(brcbRepeat), bRepeat);
                    Brcb(sin_[colBlk], snSrc, static_cast<uint8_t>(brcbRepeat), bRepeat);
                }

                if (computeQ && colsPad == d_) {
                    auto qSrc = qInA ? qPanelA : qPanelB;
                    auto qDst = qInA ? qPanelB : qPanelA;
                    RotateResidentRingShiftPanelsInterleaved(srcU, srcV,
                        dstU, dstV, qSrc, qSrc[qPanelFloats], qDst,
                        qDst[qPanelFloats], cos_, sin_, pairCount, pairFloats);
                } else {
                    RotateResidentRingShiftPanel(srcU, srcV, dstU, dstV,
                        cos_, sin_, pairCount, pairFloats);

                    if (computeQ) {
                        Brcb(cosQ, csSrc, static_cast<uint8_t>(brcbRepeat), qRepeat);
                        Brcb(sinQ, snSrc, static_cast<uint8_t>(brcbRepeat), qRepeat);
                        auto qSrc = qInA ? qPanelA : qPanelB;
                        auto qDst = qInA ? qPanelB : qPanelA;
                        RotateResidentRingShiftPanel(qSrc, qSrc[qPanelFloats],
                            qDst, qDst[qPanelFloats], cosQ, sinQ, pairCount,
                            qPairFloats);
                    }
                }
                bInA = !bInA;
                if (computeQ) qInA = !qInA;
            }

            VectorToScalar();
            bool allDone = true;
            for (int32_t lane = 0; lane < tailCount; ++lane) {
                if (done[lane]) continue;
                const bool checkStall = stallCheck && rowSweeps[lane] >= stallThreshold;
                ++rowSweeps[lane];
                completed[lane] = rowSweeps[lane];
                int32_t active = 0;
                for (int32_t pair = 0; pair < pairCount; ++pair)
                    active += static_cast<int32_t>(params_[14 * valuesPerField +
                        pair * kPad + lane].GetValue(0) + 0.5f);
                if (active > 0 && checkStall) {
                    int32_t hardActive = 0;
                    for (int32_t pair = 0; pair < pairCount; ++pair)
                        hardActive += static_cast<int32_t>(
                            broadcast_[pair * kPad + lane].GetValue(0) + 0.5f);
                    if (hardActive == 0) active = 0;
                }
                remainingRotations[lane] = active;
                if (active == 0) hitZero[lane] = true;
                if (!fixed && active == 0 && (rowSweeps[lane] >= minSweeps && (maxSweeps <= EarlyThresholdSweepCount() || rowSweeps[lane] > EarlyThresholdSweepCount()))) done[lane] = true;
                if (rowSweeps[lane] >= maxSweeps) done[lane] = true;
                allDone = allDone && done[lane];
            }
            if (allDone) break;
        }

        LocalTensor<float> curB = bInA ? bPanelA : bPanelB;
        for (int32_t pair = 0; pair < pairCount; ++pair) {
            const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
            CopyResidentRowBlockWidth(g_[rows.row0 * rowFloats],
                curB[pair * pairFloats], tailCount, colsPad);
            CopyResidentRowBlockWidth(g_[rows.row1 * rowFloats],
                curB[panelFloats + pair * pairFloats], tailCount, colsPad);
        }
        if (computeQ) {
            auto finalQ = qInA ? qPanelA : qPanelB;
            auto compactQ = qInA ? qPanelB : qPanelA;
            for (int32_t pair = 0; pair < pairCount; ++pair) {
                const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(d_, 0, pair);
                CopyResidentRowBlockWidth(compactQ[rows.row0 * qRowFloats],
                    finalQ[pair * qPairFloats], tailCount, 8);
                CopyResidentRowBlockWidth(compactQ[rows.row1 * qRowFloats],
                    finalQ[qPanelFloats + pair * qPairFloats], tailCount, 8);
            }
            CopyRotationBuffer(residentQ_, compactQ, d_ * qRowFloats);
        }
    }

    __aicore__ inline void BroadcastRotationGroup(int32_t firstMatrix, int32_t count)
    {
        for (int32_t i = 0; i < count; ++i) {
            const int32_t matrix = firstMatrix + i;
            const int32_t coefficientOffset = i * (matrixFloats_ / 2);
            BroadcastRows(cos_[coefficientOffset],
                params_[11 * angleStride_ + matrix * pivotStride_], pairs_, d_);
            BroadcastRows(sin_[coefficientOffset],
                params_[12 * angleStride_ + matrix * pivotStride_], pairs_, d_);
        }
    }

    __aicore__ inline void BatchAngles(float tol, int32_t repeats)
    {
        Duplicate(params_, 0.0f, pivotStride_, repeats, 1, pivotStride_ / 8);
        Duplicate(params_[angleStride_], 0.0f, pivotStride_, repeats, 1,
            pivotStride_ / 8);
        Duplicate(params_[2 * angleStride_], 0.0f, pivotStride_, repeats, 1,
            pivotStride_ / 8);
        if (pairs_ == pivotStride_) {
            GatherGramBatch(params_, g_, aIdx_, repeats, pairs_);
            GatherGramBatch(params_[angleStride_], g_, bIdx_, repeats, pairs_);
            GatherGramBatch(params_[2 * angleStride_], g_, cIdx_, repeats, pairs_);
        } else {
            // Order 8 has four real pivots in an eight-lane parameter pitch.
            for (int32_t i = 0; i < repeats; ++i) {
                const int32_t offset = i * pivotStride_;
                Gather(params_[offset], g_[i * matrixFloats_], aIdx_, 0, pairs_);
                Gather(params_[angleStride_ + offset], g_[i * matrixFloats_],
                    bIdx_, 0, pairs_);
                Gather(params_[2 * angleStride_ + offset], g_[i * matrixFloats_],
                    cIdx_, 0, pairs_);
            }
        }
        RotationThresholdRepeated(params_, activeMask_, pivotStride_, repeats, angleStride_, tol);
        RotationCoefficientsRepeated(params_, activeMask_, signMask_, pivotStride_, repeats,
            angleStride_);
    }

    __aicore__ inline void GatherGramBatch(LocalTensor<float> dst,
        LocalTensor<float> src, LocalTensor<uint32_t> baseIndices,
        int32_t repeats, int32_t elements)
    {
        if (repeats == 1) {
            Gather(dst, src, baseIndices, 0, elements);
            return;
        }
        if (SmallGramGatherUsesPerMatrix(d_)) {
            // Keep rNext_ intact: order-32 uses it for expanded cos/sin planes.
            for (int32_t matrix = 0; matrix < repeats; ++matrix)
                Gather(dst[matrix * elements], src[matrix * matrixFloats_],
                    baseIndices, 0, elements);
            return;
        }
        auto indices = rNext_.ReinterpretCast<uint32_t>();
        BuildBatchedIndices(indices, baseIndices, repeats, elements);
        Gather(dst, src, indices, 0, repeats * elements);
    }

    __aicore__ inline void BuildBatchedIndices(LocalTensor<uint32_t> dst,
        LocalTensor<uint32_t> base, int32_t repeats, int32_t elements)
    {
        auto dstIndices = dst.ReinterpretCast<int32_t>();
        auto baseIndices = base.ReinterpretCast<int32_t>();
        for (int32_t matrix = 0; matrix < repeats; ++matrix) {
            const int32_t baseOffset = static_cast<int32_t>(
                SmallBatchedGatherSourceOffsetBytes(matrix, matrixFloats_));
            Adds(dstIndices[matrix * elements], baseIndices, baseOffset, elements);
        }
    }

    __aicore__ inline void Prepare()
    {
        if (d_ == 32) {
            // Persistent tables live outside resident Q and sort workspaces.
            for (int32_t pair = 0; pair < 16; ++pair) {
                for (int32_t lane = 0; lane < 8; ++lane) {
                    const int32_t item = pair * 8 + lane;
                    aIdx_.SetValue(item, ((pair * 8 + lane) * 32 + pair) * 4);
                    bIdx_.SetValue(item, (((pair + 16) * 8 + lane) * 32 + pair + 16) * 4);
                    cIdx_.SetValue(item, ((pair * 8 + lane) * 32 + pair + 16) * 4);
                }
            }
            S2V();
            prepared_ = true;
            gramMapsValid_ = true;
            return;
        }
        SetFlag<HardEvent::S_V>(s2v_);
        WaitFlag<HardEvent::S_V>(s2v_);
        auto sequence = tmp_;
        auto next = tmp_[128];
        rotation_prepare::Templates(sequence, next, tmp2_, activeMask_, d_, false);
        for (int32_t p = pairs_; p < pivotStride_; ++p) {
            aIdx_[p].SetValue(0, 0);
            bIdx_[p].SetValue(0, 0);
            cIdx_[p].SetValue(0, 0);
        }
        rotation_prepare::Pivots(aIdx_, bIdx_, cIdx_, sequence, tmp2_, d_);
        rotation_prepare::Grids(r_, g_, sequence, tmp2_, d_);
        Compare(identityMask_, g_, r_, CMPMODE::EQ, d_ * d_);
        Muls(g_, g_, static_cast<float>(d_ * 4), d_ * d_);
        Muls(r_, r_, 4.0f, d_ * d_);
        Add(trans_, g_, r_, d_ * d_);
        rotation_prepare::Indices(transposeIdx_, trans_, d_ * d_);
        rotation_prepare::Grids(r_, g_, next, tmp2_, d_);
        Muls(g_, g_, static_cast<float>(d_ * 4), d_ * d_);
        Muls(r_, r_, 4.0f, d_ * d_);
        Add(trans_, g_, r_, d_ * d_);
        rotation_prepare::Indices(nextTransposeIdx_, trans_, d_ * d_);
        Muls(r_, r_, static_cast<float>(d_), d_ * d_);
        rotation_prepare::Columns(g_, sequence, d_);
        Muls(g_, g_, 4.0f, d_ * d_);
        Add(trans_, r_, g_, d_ * d_);
        rotation_prepare::Indices(nextRowIdx_, trans_, d_ * d_);
        prepared_ = true;
    }

    __aicore__ inline void BroadcastRows(LocalTensor<float> dst, LocalTensor<float> src,
        int32_t rows, int32_t width)
    {
        Brcb(tmp_, src, rows < 8 ? 1 : rows / 8, {1, 8});
        Brcb(broadcast_, tmp_, rows, {1, 8});
        Copy(dst, broadcast_, static_cast<uint64_t>(width), rows,
            {1, 1, static_cast<uint8_t>(width / 8), 8});
    }

    __aicore__ inline void RotateRowsBatch(LocalTensor<float> dst,
        LocalTensor<float> src, LocalTensor<float> cos, LocalTensor<float> sin,
        int32_t repeats)
    {
        const int32_t half = matrixFloats_ / 2;
        if (repeats == 1) {
            Mul(tmp_, src, cos, half);
            Mul(tmp2_, src[half], sin, half);
            Sub(dst, tmp_, tmp2_, half);
            Mul(tmp2_, src, sin, half);
            Mul(dst[half], src[half], cos, half);
            Add(dst[half], dst[half], tmp2_, half);
            return;
        }
        const uint8_t matrixRepeatStride = static_cast<uint8_t>(
            SmallGramRepeatStrideBlocks(d_));
        const uint8_t coefficientRepeatStride = static_cast<uint8_t>(
            SmallGramCoefficientRepeatStrideBlocks(d_));
        const BinaryRepeatParams matrixRepeat{1, 1, 1, matrixRepeatStride,
            matrixRepeatStride, matrixRepeatStride};
        const BinaryRepeatParams coefficientRepeat{1, 1, 1, matrixRepeatStride,
            matrixRepeatStride, coefficientRepeatStride};
        const int32_t chunks = SmallGramRotateChunkCount(d_);
        if (d_ == 32) {
            for (int32_t chunk = 0; chunk < chunks; ++chunk) {
                const int32_t offset = chunk * kSmallVectorRepeatChunkElements;
                const int32_t width = SmallGramRotateChunkElements(d_, chunk);
                const uint8_t scratchRepeatStride = static_cast<uint8_t>(width / 8);
                const BinaryRepeatParams compactScratchRepeat{1, 1, 1,
                    scratchRepeatStride, matrixRepeatStride, coefficientRepeatStride};
                const BinaryRepeatParams compactScratchCombine{1, 1, 1,
                    matrixRepeatStride, matrixRepeatStride, scratchRepeatStride};
                Mul(dst[offset], src[offset], cos[offset], width, repeats,
                    coefficientRepeat);
                Mul(tmp_, src[half + offset], sin[offset], width, repeats,
                    compactScratchRepeat);
                Sub(dst[offset], dst[offset], tmp_, width, repeats,
                    compactScratchCombine);
                Mul(tmp_, src[offset], sin[offset], width, repeats,
                    compactScratchRepeat);
                Mul(dst[half + offset], src[half + offset], cos[offset], width,
                    repeats, coefficientRepeat);
                Add(dst[half + offset], dst[half + offset], tmp_, width,
                    repeats, compactScratchCombine);
            }
            return;
        }
        for (int32_t chunk = 0; chunk < chunks; ++chunk) {
            const int32_t offset = chunk * kSmallVectorRepeatChunkElements;
            const int32_t width = SmallGramRotateChunkElements(d_, chunk);
            Mul(dst[offset], src[offset], cos[offset], width, repeats, coefficientRepeat);
            Mul(rNext_[offset], src[half + offset], sin[offset], width, repeats,
                coefficientRepeat);
            Sub(dst[offset], dst[offset], rNext_[offset], width, repeats, matrixRepeat);
            Mul(rNext_[offset], src[offset], sin[offset], width, repeats,
                coefficientRepeat);
            Mul(dst[half + offset], src[half + offset], cos[offset], width,
                repeats, coefficientRepeat);
            Add(dst[half + offset], dst[half + offset], rNext_[offset], width,
                repeats, matrixRepeat);
        }
    }

    __aicore__ inline void RotateRowsBatchSingle(LocalTensor<float> dst,
        LocalTensor<float> src)
    {
        const int32_t half = matrixFloats_ / 2;
        Mul(tmp_, src, cos_, half);
        Mul(tmp2_, src[half], sin_, half);
        Sub(dst, tmp_, tmp2_, half);
        Mul(tmp2_, src, sin_, half);
        Mul(dst[half], src[half], cos_, half);
        Add(dst[half], dst[half], tmp2_, half);
    }

    __aicore__ inline void MakeResidentCoefficients(int32_t paddedCount)
    {
        for (int32_t group = 0; group < paddedCount; group += 8) {
            const int32_t offset = group * 8;
            Brcb(tmp2_[offset], broadcast_[group], 1, {1, 8});
            Brcb(cos_[offset], broadcast_[64 + group], 1, {1, 8});
            Brcb(sin_[offset], broadcast_[128 + group], 1, {1, 8});
        }
    }

    __aicore__ inline void RotateResidentRows(LocalTensor<float> u, LocalTensor<float> v,
        int32_t width, int32_t count)
    {
        const BinaryRepeatParams repeat{1, 1, 0,
            static_cast<uint8_t>(width / 8), static_cast<uint8_t>(width / 8), 1};
        const int32_t total = count * width;
        Mul(tmp_, u, cos_, width, count, repeat);
        Mul(u, u, tmp2_, width, count, repeat);
        MulAddDst(u, v, sin_, width, count, repeat);
        Mul(v, v, tmp2_, width, count, repeat);
        Add(v, v, tmp_, total);
    }

    __aicore__ inline void VectorToScalar()
    { SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_); }

    TBuf<TPosition::VECCALC> buf_;
    LocalTensor<float> g_, r_, trans_, rNext_, tmp_, tmp2_, cos_, sin_, broadcast_, params_;
    LocalTensor<float> memory_, residentQ_, order32QPanelB_, sortScratch_;
    LocalTensor<uint32_t> transposeIdx_, nextTransposeIdx_, nextRowIdx_, aIdx_, bIdx_, cIdx_;
    LocalTensor<uint8_t> identityMask_, activeMask_, signMask_, participantMask_;
    int32_t d_, colsPad_, capacity_, pairs_, matrixFloats_, worksetFloats_, pivotStride_, angleStride_;
    int32_t order32TailPolicy_ = 0, order24ReduceMode_ = 0, order8Policy_ = 0;
    int32_t narrowPolicy_ = 0;
    int32_t deRijkSweeps_ = 0, earlyThreshold_ = 0;
    int32_t microPolicy_ = 0;
    __aicore__ inline int32_t EarlyThresholdSweepCount()
    { return earlyThreshold_ >= 3 ? 2 : earlyThreshold_ > 0 ? 1 : 0; }
    __aicore__ inline float EarlyTolerance(float tol, int32_t sweep, bool fixed, int32_t maxSweeps)
    {
        const int32_t count = EarlyThresholdSweepCount();
        if (fixed || sweep >= count || maxSweeps <= count) return tol;
        const float early = (earlyThreshold_ == 2 || earlyThreshold_ == 4) ? 1e-2f : 1e-3f;
        return tol > early ? tol : early;
    }
    bool narrowDiagnostics_ = false;
    int32_t narrowStages_[kMaxSmallUbBatchWidth]{};
    int32_t residentCapacity_, residentBSize_;
    int32_t m2v_, v2m2_, v2s_, s2v_, v2m3_, m3v_, m2s_, m3m2_, m3s_;
    bool prepared_;
    bool gramMapsValid_ = false;
};

}  // namespace batched_gesvdj
