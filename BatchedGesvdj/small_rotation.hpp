#pragma once

#include "kernel_operator.h"
#include "rotation_angles.hpp"
#include "rotation_copy.hpp"
#include "rotation_prepare.hpp"
#include "small_path_contract.hpp"

namespace batched_gesvdj {
using namespace AscendC;

// AIV solver for the 8/16/32 Gram path. The first four worksets are
// matrix-major G, R, transpose scratch and R ping-pong. During UB tail,
// G becomes [row][K][padded_column] B and R becomes the optional Q layout.
class SmallRotation {
public:
    __aicore__ inline void Init(TPipe* pipe, int32_t d)
    {
        d_ = d;
        capacity_ = SmallUbBatchWidth(d);
        pairs_ = d / 2;
        matrixFloats_ = d * d;
        worksetFloats_ = capacity_ * matrixFloats_;
        pivotStride_ = ((pairs_ + 7) / 8) * 8;
        angleStride_ = capacity_ * pivotStride_;
        residentCapacity_ = capacity_ < 16 ? capacity_ : 16;
        residentBSize_ = d_ * residentCapacity_ * 32;
        pipe->InitBuffer(buf_, 184 * 1024);
        auto memory = buf_.Get<float>();
        auto indices = memory.ReinterpretCast<uint32_t>();
        g_ = memory;
        residentQ_ = g_[residentBSize_];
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
        } else {
            cos_ = memory[worksetEnd + 1024];
            sin_ = memory[worksetEnd + 3072];
        }
        broadcast_ = memory[worksetEnd + 5120];
        const int32_t angleStart = worksetEnd + 5632;
        params_ = memory[angleStart];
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
        if (!prepared_) Prepare();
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
                for (int32_t group = 0; group < groups; ++group) {
                    const int32_t matrix = group * groupWidth;
                    const int32_t groupSize = SmallGramRepeatGroupSize(repeat, group, d_);
                    const int32_t matrixOffset = matrix * matrixSize;
                    BroadcastRotationGroup(matrix, groupSize);
                    RotateRowsBatch(trans_[matrixOffset], g_[matrixOffset],
                        cos_, sin_, groupSize);
                }
                GatherGramBatch(g_, trans_, transposeIdx_, repeat, matrixSize);
                for (int32_t group = 0; group < groups; ++group) {
                    const int32_t matrix = group * groupWidth;
                    const int32_t groupSize = SmallGramRepeatGroupSize(repeat, group, d_);
                    const int32_t matrixOffset = matrix * matrixSize;
                    BroadcastRotationGroup(matrix, groupSize);
                    RotateRowsBatch(trans_[matrixOffset], g_[matrixOffset],
                        cos_, sin_, groupSize);
                }
                GatherGramBatch(g_, trans_, nextTransposeIdx_, repeat, matrixSize);
                for (int32_t group = 0; group < groups; ++group) {
                    const int32_t matrix = group * groupWidth;
                    const int32_t groupSize = SmallGramRepeatGroupSize(repeat, group, d_);
                    const int32_t matrixOffset = matrix * matrixSize;
                    BroadcastRotationGroup(matrix, groupSize);
                    RotateRowsBatch(trans_[matrixOffset], r_[matrixOffset],
                        cos_, sin_, groupSize);
                }
                GatherGramBatch(r_, trans_, nextRowIdx_, repeat, matrixSize);
            }
          }
        }

        WholeReduceSum(params_, params_[14 * angleStride_], pivotStride_, repeat, 1, 1,
            pivotStride_ / 8);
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

    // Direct one-sided Jacobi tail. Rows from K matrices share every
    // reduction/vector instruction; only each matrix's scalar coefficients
    // are broadcast into its row update. Q receives the exact same Givens.
    __aicore__ inline void SolveResidentTail(GlobalTensor<float> matrix,
        GlobalTensor<float> q, bool computeQ, int32_t colsPad,
        const int32_t* matrixIds, const int32_t* firstSweep, int32_t count,
        int32_t minSweeps, int32_t maxSweeps, bool fixed, float tol, int32_t* completed,
        int32_t* converged, int32_t* remainingRotations)
    {
        if (!prepared_) Prepare();
        const int32_t tailCount = count < residentCapacity_ ? count : residentCapacity_;
        const int32_t kPad = ((tailCount + 7) / 8) * 8;
        const int32_t r8 = kPad;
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
        M3M2();
        SetFlag<HardEvent::V_MTE2>(v2m2_);
        WaitFlag<HardEvent::V_MTE2>(v2m2_);
        for (int32_t row = 0; row < d_; ++row) {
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

        while (true) {
            bool anyParticipant = false;
            for (int32_t k = 0; k < tailCount; ++k)
                anyParticipant = anyParticipant || !done[k];
            if (!anyParticipant) break;

            if (d_ == 32) {
                SolveResidentTailOrder32(tailCount, kPad, colsPad, done, rowSweeps,
                    completed, hitZero, remainingRotations, minSweeps, maxSweeps,
                    fixed, tol, computeQ);
                break;
            }

            for (int32_t k = 0; k < tailCount; ++k) {
                broadcast_.SetValue(k, done[k] ? 0.0f : 1.0f);
                params_[13 * r8 + k].SetValue(0, done[k] ? 0.0f : 1.0f);
            }
            SetFlag<HardEvent::S_V>(s2v_);
            WaitFlag<HardEvent::S_V>(s2v_);
            const UnaryRepeatParams participantRepeat{1, 1,
                static_cast<uint8_t>(r8 / 8), static_cast<uint8_t>(r8 / 8)};
            CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ,
                uint64_t(64), 1, participantRepeat);
            const float tailTol = tol;
            Duplicate(params_[15 * r8], 0.0f, kPad);
            for (int32_t i = 0; i < d_; ++i) {
                for (int32_t j = i + 1; j < d_; ++j) {
                    auto u = g_[(i * tailCount) * colsPad];
                    auto v = g_[(j * tailCount) * colsPad];
                    Mul(tmp_, u, u, tailCount * colsPad);
                    WholeReduceSum(params_, tmp_, colsPad, tailCount, 1, 1, colsPad / 8);
                    Mul(tmp_, v, v, tailCount * colsPad);
                    WholeReduceSum(params_[r8], tmp_, colsPad, tailCount, 1, 1, colsPad / 8);
                    Mul(tmp_, u, v, tailCount * colsPad);
                    WholeReduceSum(params_[2 * r8], tmp_, colsPad, tailCount, 1, 1, colsPad / 8);
                    Select(params_[2 * r8], participantMask_, params_[2 * r8], 0.0f,
                        SELMODE::VSEL_TENSOR_SCALAR_MODE, kPad, 1,
                        {1,1,1,static_cast<uint8_t>(r8/8),
                         static_cast<uint8_t>(r8/8),static_cast<uint8_t>(r8/8)});
                    RotationThreshold(params_, activeMask_, kPad, tailTol, r8);
                    Add(params_[15 * r8], params_[15 * r8], params_[6 * r8], kPad);
                    RotationCoefficients(params_, activeMask_, signMask_, kPad, r8);
                    Adds(broadcast_, params_[11 * r8], 0.0f, kPad);
                    Adds(broadcast_[64], params_[12 * r8], 0.0f, kPad);
                    Muls(broadcast_[128], params_[12 * r8], -1.0f, kPad);
                    MakeResidentCoefficients(kPad);
                    RotateResidentRows(u, v, colsPad, tailCount);
                    if (computeQ)
                        RotateResidentRows(residentQ_[(i * tailCount) * d_],
                            residentQ_[(j * tailCount) * d_], d_, tailCount);
                }
            }
            VectorToScalar();
            bool allDone = true;
            for (int32_t k = 0; k < tailCount; ++k) {
                if (done[k]) continue;
                ++rowSweeps[k];
                completed[k] = rowSweeps[k];
                const int32_t active = static_cast<int32_t>(
                    params_[15 * r8 + k].GetValue(0) + 0.5f);
                remainingRotations[k] = active;
                if (!fixed && active == 0 && rowSweeps[k] >= minSweeps) done[k] = true;
                if (active == 0) hitZero[k] = true;
                if (rowSweeps[k] >= maxSweeps) done[k] = true;
                allDone = allDone && done[k];
            }
            if (allDone) break;
        }

        SetFlag<HardEvent::V_MTE3>(v2m3_);
        WaitFlag<HardEvent::V_MTE3>(v2m3_);
        DrainMTE3();
        for (int32_t row = 0; row < d_; ++row) {
            for (int32_t k = 0; k < tailCount; ++k) {
                const int64_t dst = static_cast<int64_t>(matrixIds[k]) * d_ * colsPad +
                    static_cast<int64_t>(row) * colsPad;
                DataCopy(matrix[dst], g_[(row * tailCount + k) * colsPad], colsPad);
                if (computeQ) {
                    const int64_t qdst = static_cast<int64_t>(matrixIds[k]) * d_ * d_ +
                        static_cast<int64_t>(row) * d_;
                    DataCopy(q[qdst], residentQ_[(row * tailCount + k) * d_], d_);
                }
            }
        }
        SetFlag<HardEvent::MTE3_V>(m3v_);
        WaitFlag<HardEvent::MTE3_V>(m3v_);
        for (int32_t k = 0; k < tailCount; ++k)
            converged[k] = hitZero[k];
    }

    __aicore__ inline LocalTensor<float> G() { return g_; }
    __aicore__ inline LocalTensor<float> R() { return r_; }
    __aicore__ inline LocalTensor<float> Trans() { return trans_; }
    __aicore__ inline LocalTensor<float> Params() { return params_; }
    __aicore__ inline LocalTensor<float> Tmp() { return tmp_; }
    __aicore__ inline LocalTensor<float> Tmp2() { return tmp2_; }
    __aicore__ inline void M2V() { SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_); }
    __aicore__ inline void V2M2() { SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_); }
    __aicore__ inline void V2M3() { SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_); }
    __aicore__ inline void M3V() { SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_); }
    __aicore__ inline void M2S() { SetFlag<HardEvent::MTE2_S>(m2s_); WaitFlag<HardEvent::MTE2_S>(m2s_); }
    __aicore__ inline void V2S() { VectorToScalar(); }
    __aicore__ inline void S2V() { SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_); }
    __aicore__ inline void M3M2() { SetFlag<HardEvent::MTE3_MTE2>(m3m2_); WaitFlag<HardEvent::MTE3_MTE2>(m3m2_); }
    __aicore__ inline void DrainMTE3() { SetFlag<HardEvent::MTE3_S>(m3s_); WaitFlag<HardEvent::MTE3_S>(m3s_); }

private:
    __aicore__ inline void SolveResidentTailOrder32(int32_t tailCount, int32_t kPad,
        int32_t colsPad, bool* done, int32_t* rowSweeps, int32_t* completed,
        bool* hitZero, int32_t* remainingRotations, int32_t minSweeps,
        int32_t maxSweeps, bool fixed, float tol, bool computeQ)
    {
        constexpr int32_t pairCount = 16;
        constexpr int32_t panelRows = pairCount * 8;
        constexpr int32_t panelFloats = panelRows * 32;
        constexpr int32_t valuesPerField = pairCount * 8;
        constexpr int32_t angleRepeat = 2;
        constexpr int32_t angleLanes = 64;
        static_assert(panelFloats == 4096 && valuesPerField == 128,
            "order-32 resident panels must fit reviewed UB ranges");
        auto packBase = tmp_.ReinterpretCast<int32_t>();

        while (true) {
            bool anyParticipant = false;
            for (int32_t k = 0; k < tailCount; ++k)
                anyParticipant = anyParticipant || !done[k];
            if (!anyParticipant) break;

            Duplicate(params_[14 * valuesPerField], 0.0f, valuesPerField);
            for (int32_t round = 0; round < d_ - 1; ++round) {
                int32_t rowU[pairCount], rowV[pairCount];
                auto indices = rNext_.ReinterpretCast<uint32_t>();
                for (int32_t lane = 0; lane < 8; ++lane) {
                    const int32_t sourceLane = lane < tailCount ? lane : 0;
                    for (int32_t col = 0; col < colsPad; ++col) {
                        const int32_t item = lane * colsPad + col;
                        packBase.SetValue(item, static_cast<int32_t>(
                            (sourceLane * colsPad + col) * sizeof(float)));
                    }
                }
                for (int32_t pair = 0; pair < pairCount; ++pair) {
                    const SmallCyclicPivotPair rows = SmallCyclicPivotPairForRound(
                        d_, round, pair);
                    rowU[pair] = rows.row0;
                    rowV[pair] = rows.row1;
                    const int32_t uOffset = rows.row0 * tailCount * colsPad *
                        static_cast<int32_t>(sizeof(float));
                    const int32_t vOffset = rows.row1 * tailCount * colsPad *
                        static_cast<int32_t>(sizeof(float));
                    Adds(indices.ReinterpretCast<int32_t>()[pair * kPad * colsPad],
                        packBase, uOffset, kPad * colsPad);
                    Adds(indices.ReinterpretCast<int32_t>()[panelFloats +
                        pair * kPad * colsPad], packBase, vOffset, kPad * colsPad);
                }
                SetFlag<HardEvent::S_V>(s2v_);
                WaitFlag<HardEvent::S_V>(s2v_);
                Gather(trans_, g_, indices, 0, 2 * panelFloats);

                Mul(rNext_, trans_, trans_, panelFloats);
                WholeReduceSum(params_, rNext_, colsPad, valuesPerField,
                    1, 1, colsPad / 8);
                Mul(rNext_, trans_[panelFloats], trans_[panelFloats], panelFloats);
                WholeReduceSum(params_[valuesPerField], rNext_, colsPad, valuesPerField,
                    1, 1, colsPad / 8);
                Mul(rNext_, trans_, trans_[panelFloats], panelFloats);
                WholeReduceSum(params_[2 * valuesPerField], rNext_, colsPad, valuesPerField,
                    1, 1, colsPad / 8);

                VectorToScalar();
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
                const UnaryRepeatParams participantRepeat{1, 1, 8, 8};
                const BinaryRepeatParams participantBinary{1, 1, 1, 8, 8, 8};
                CompareScalar(participantMask_, broadcast_, 1.0f, CMPMODE::EQ,
                    angleLanes, angleRepeat, participantRepeat);
                Select(params_, participantMask_, params_, 0.0f,
                    SELMODE::VSEL_TENSOR_SCALAR_MODE, angleLanes, angleRepeat,
                    participantBinary);
                Select(params_[valuesPerField], participantMask_,
                    params_[valuesPerField], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    angleLanes, angleRepeat, participantBinary);
                Select(params_[2 * valuesPerField], participantMask_,
                    params_[2 * valuesPerField], 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                    angleLanes, angleRepeat, participantBinary);
                RotationThresholdRepeated(params_, activeMask_, angleLanes,
                    angleRepeat, valuesPerField, tol);
                RotationCoefficientsRepeated(params_, activeMask_, signMask_,
                    angleLanes, angleRepeat, valuesPerField);

                // Apply each disjoint pair directly to resident B and Q rows.
                // The paired angle reductions above are batched over all rows/matrices.
                for (int32_t pair = 0; pair < pairCount; ++pair) {
                    Adds(broadcast_, params_[11 * valuesPerField + pair * kPad],
                        0.0f, kPad);
                    Adds(broadcast_[64], params_[12 * valuesPerField + pair * kPad],
                        0.0f, kPad);
                    Muls(broadcast_[128], params_[12 * valuesPerField + pair * kPad],
                        -1.0f, kPad);
                    MakeResidentCoefficients(kPad);
                    RotateResidentRows(g_[(rowU[pair] * tailCount) * colsPad],
                        g_[(rowV[pair] * tailCount) * colsPad], colsPad, tailCount);
                    if (computeQ)
                        RotateResidentRows(residentQ_[(rowU[pair] * tailCount) * d_],
                            residentQ_[(rowV[pair] * tailCount) * d_], d_, tailCount);
                }
                VectorToScalar();
            }

            VectorToScalar();
            bool allDone = true;
            for (int32_t lane = 0; lane < tailCount; ++lane) {
                if (done[lane]) continue;
                ++rowSweeps[lane];
                completed[lane] = rowSweeps[lane];
                int32_t active = 0;
                for (int32_t pair = 0; pair < pairCount; ++pair)
                    active += static_cast<int32_t>(params_[14 * valuesPerField +
                        pair * kPad + lane].GetValue(0) + 0.5f);
                remainingRotations[lane] = active;
                if (active == 0) hitZero[lane] = true;
                if (!fixed && active == 0 && rowSweeps[lane] >= minSweeps) done[lane] = true;
                if (rowSweeps[lane] >= maxSweeps) done[lane] = true;
                allDone = allDone && done[lane];
            }
            if (allDone) break;
            SetFlag<HardEvent::S_V>(s2v_);
            WaitFlag<HardEvent::S_V>(s2v_);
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
    LocalTensor<float> residentQ_;
    LocalTensor<uint32_t> transposeIdx_, nextTransposeIdx_, nextRowIdx_, aIdx_, bIdx_, cIdx_;
    LocalTensor<uint8_t> identityMask_, activeMask_, signMask_, participantMask_;
    int32_t d_, capacity_, pairs_, matrixFloats_, worksetFloats_, pivotStride_, angleStride_;
    int32_t residentCapacity_, residentBSize_;
    int32_t m2v_, v2m2_, v2s_, s2v_, v2m3_, m3v_, m2s_, m3m2_, m3s_;
    bool prepared_;
};

}  // namespace batched_gesvdj
