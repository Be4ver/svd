#pragma once

#include "kernel_operator.h"
#include "small_rotation.hpp"
#include "small_task_queue.hpp"
#include "queue_protocol.hpp"
#include "small_common.hpp"

namespace batched_gesvdj {
using namespace AscendC;

class SmallVector {
public:
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR input, GM_ADDR matrix,
        GM_ADDR gram, GM_ADDR rotations, GM_ADDR flags, GM_ADDR scales,
        GM_ADDR sigma, GM_ADDR vt, GM_ADDR status, GM_ADDR bout, GM_ADDR q, GM_ADDR qout,
        int32_t rows, int32_t cols, int32_t batch, int32_t d, bool computeQ,
        GM_ADDR residentGatherTemplates)
    {
        rows_ = rows;
        cols_ = cols;
        batch_ = batch;
        d_ = d;
        colsPad_ = 32;
        computeQ_ = computeQ;
        input_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        matrix_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matrix));
        gram_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gram));
        rotations_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rotations));
        scales_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
        sigma_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
        vt_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vt));
        status_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(status));
        bout_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bout));
        if (computeQ_) {
            q_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q));
            qout_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qout));
        }
        rotation_.Init(pipe, d_, residentGatherTemplates);
        m2v_ = pipe->FetchEventID(HardEvent::MTE2_V);
        m2s_ = pipe->FetchEventID(HardEvent::MTE2_S);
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

    __aicore__ inline void Initialize()
    {
        const int32_t worker = GetBlockIdx();
        const int32_t first = worker / 2 + (worker & 1) * 20;
        for (int32_t m = first; m < batch_; m += 40) InitializeMatrix(m);
    }

    __aicore__ inline void RunQueue(SmallSignals& signals, int32_t queueDepth,
        int32_t activeCores, int32_t maxSweeps, float tol, bool fixed)
    {
        const int32_t worker = GetBlockIdx();
        const int32_t core = worker / 2;
        const int32_t lane = worker & 1;
        const int32_t depth = core < activeCores ? queueDepth : 0;
        const int64_t token = 1;
        int32_t completedSweeps = 0, completedMatrices = 0;
        int32_t maxRemainingRotations = 0;
        bool allConverged = true;
        int32_t polls = 0;
        while (signals.Read(signals.StopLine(worker)) != token) {
            if ((++polls & 1023) == 0 && signals.Aborted(core)) return;
            int32_t selected = -1;
            int64_t oldest = 0x7fffffffffffffffLL;
            SmallQueueDescriptor selectedDescriptor{};
            for (int32_t head = lane; head < depth; head += 2 * SmallUbBatchWidth(d_)) {
                if (!SmallQueueIsBatchHead(head, SmallUbBatchWidth(d_))) continue;
                const SmallQueueDescriptor descriptor = signals.ReadQueueHead(
                    core * queueDepth + head);
                if (descriptor.mailbox != kQueueReady) continue;
                if (descriptor.entry.ticket < oldest) {
                    oldest = descriptor.entry.ticket;
                    selected = head;
                    selectedDescriptor = descriptor;
                }
            }
            if (selected < 0) continue;

            const int32_t head = core * queueDepth + selected;
            const int32_t count = SmallQueueBatchCount(selected, depth,
                SmallUbBatchWidth(d_));
            SmallQueueEntry entries[kMaxSmallUbBatchWidth]{};
            signals.ReadQueueBatch(head, count, entries, selectedDescriptor);
            int32_t gramSlots[kMaxSmallUbBatchWidth], gramIndex[kMaxSmallUbBatchWidth];
            int32_t gramCount = 0;
            int32_t tailIndex[kMaxSmallUbBatchWidth], tailCount = 0;
            for (int32_t i = 0; i < count; ++i) {
                if (entries[i].state == kQueueGramReady) {
                    gramSlots[gramCount] = head + 2 * i;
                    gramIndex[gramCount++] = i;
                } else if (entries[i].state == kQueueTailReady) {
                    tailIndex[tailCount++] = i;
                } else if (entries[i].state == kQueueFinalizeReady) {
                    FinalizeMatrix(entries[i].matrix);
                    entries[i].state = kQueueDone;
                }
            }

            if (gramCount) {
                int32_t active[kMaxSmallUbBatchWidth]{};
                int32_t maxCompleted = 0;
                for (int32_t k = 0; k < gramCount; ++k) {
                    const auto& e = entries[gramIndex[k]];
                    if (e.sweep > maxCompleted) maxCompleted = e.sweep;
                }
                const int32_t gramSweeps = SmallQueueGramSweepCount(0, d_,
                    maxCompleted, maxSweeps, fixed);
                rotation_.LoadGramBatch(gram_, gramSlots, gramCount);
                rotation_.RunQueueGramBatch(rotations_, gramSlots, gramCount,
                    gramSweeps, tol, active);
                for (int32_t k = 0; k < gramCount; ++k) {
                    auto& e = entries[gramIndex[k]];
                    e.activeRotations = active[k];
                    e.sweepsProcessed = gramSweeps;
                    e.state = kQueueResultReady;
                }
            }

            // Resident batch width is clamped by the UB budget for [B,Q] rows;
            // process the selected queue tail in one or more aligned chunks.
            int32_t cursor = 0;
            const int32_t tailWidth = SmallResidentTailWidth(d_);
            const int32_t chunks = ResidentTailChunkCount(tailCount, tailWidth);
            for (int32_t chunkIndex = 0; chunkIndex < chunks; ++chunkIndex) {
                const int32_t chunk = ResidentTailChunkSize(tailCount, tailWidth, chunkIndex);
                int32_t ids[kMaxSmallUbBatchWidth], firstSweep[kMaxSmallUbBatchWidth];
                int32_t sweeps[kMaxSmallUbBatchWidth], converged[kMaxSmallUbBatchWidth];
                int32_t remaining[kMaxSmallUbBatchWidth];
                for (int32_t k = 0; k < chunk; ++k) {
                    auto& e = entries[tailIndex[cursor + k]];
                    ids[k] = e.matrix;
                    firstSweep[k] = e.sweep;
                }
                rotation_.SolveResidentTail(matrix_, q_, computeQ_, colsPad_, ids,
                    firstSweep, chunk, SmallGramPreludeSweepTarget(d_), maxSweeps,
                    fixed, tol, sweeps, converged, remaining);
                for (int32_t k = 0; k < chunk; ++k) {
                    auto& e = entries[tailIndex[cursor + k]];
                    e.sweep = sweeps[k];
                    e.activeRotations = remaining[k] < 0 ? 0 : remaining[k];
                    FinalizeMatrix(e.matrix);
                    e.state = kQueueDone;
                }
                cursor += chunk;
            }

            for (int32_t i = 0; i < count; ++i) {
                if (entries[i].state == kQueueDone) {
                    ++completedMatrices;
                    completedSweeps = completedSweeps > entries[i].sweep
                        ? completedSweeps : entries[i].sweep;
                    allConverged = allConverged && entries[i].activeRotations == 0;
                    if (entries[i].activeRotations > maxRemainingRotations)
                        maxRemainingRotations = entries[i].activeRotations;
                }
            }
            M3S();
            signals.PublishQueueBatch(head, count, entries, kQueueResultReady);
        }
        rotation_.DrainMTE3();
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
        SetFlag<HardEvent::S_MTE3>(s2m3_);
        WaitFlag<HardEvent::S_MTE3>(s2m3_);
        DataCopy(status_[worker * 8], outputCtrl_, 8);
        SetFlag<HardEvent::MTE3_S>(m3s_);
        WaitFlag<HardEvent::MTE3_S>(m3s_);
        signals.Publish(signals.AckLine(worker), token);
    }

private:
    __aicore__ inline void LoadRawRow(int32_t m, int32_t row)
    {
        auto tile = rotation_.G();
        if (row >= rows_) { Duplicate(tile, 0.0f, colsPad_); return; }
        S2V();
        Duplicate(tile, 0.0f, colsPad_);
        DataCopyExtParams input{1, static_cast<uint32_t>(cols_ * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{true, 0,
            static_cast<uint8_t>((8 - cols_ % 8) % 8), 0};
        M3M2();
        DataCopyPad(tile, input_[static_cast<int64_t>(m) * rows_ * cols_ +
            static_cast<int64_t>(row) * cols_], input, pad);
        M2V();
    }

    __aicore__ inline void InitializeMatrix(int32_t m)
    {
        auto row = rotation_.G();
        auto tmp = rotation_.Tmp();
        auto tmp2 = rotation_.Tmp2();
        auto scalar = rotation_.Params();
        float scale = 0.0f;
        for (int32_t i = 0; i < rows_; ++i) {
            LoadRawRow(m, i);
            Abs(tmp, row, colsPad_);
            ReduceMax(tmp2, tmp, row, colsPad_, false);
            V2S();
            const float v = tmp2.GetValue(0);
            if (v > scale) scale = v;
        }
        if (scale == 0.0f) scale = 1.0f;
        auto scaleGlobal = scales_[static_cast<int64_t>(m) * 8];
        scalar.SetValue(0, scale);
        S2M3();
        DataCopy(scaleGlobal, scalar, 8);
        M3S();

        const float pre = scale < 1e-20f ? 18446744073709551616.0f :
            (scale > 1e20f ? 5.421010862427522e-20f : 1.0f);
        const float inverse = 1.0f / (scale * pre);
        for (int32_t i = 0; i < d_; ++i) {
            if (i < rows_) LoadRawRow(m, i);
            else { S2V(); Duplicate(row, 0.0f, colsPad_); }
            Muls(row, row, pre, colsPad_);
            Muls(row, row, inverse, colsPad_);
            auto dst = matrix_[static_cast<int64_t>(m) * d_ * colsPad_ +
                static_cast<int64_t>(i) * colsPad_];
            V2M3();
            DataCopy(dst, row, colsPad_);
            M3V();
        }
        if (computeQ_) {
            auto eye = rotation_.Tmp();
            for (int32_t i = 0; i < d_; ++i) {
                Duplicate(eye, 0.0f, d_);
                eye.SetValue(i, 1.0f);
                V2M3();
                DataCopy(q_[static_cast<int64_t>(m) * d_ * d_ + i * d_], eye, d_);
                M3V();
            }
        }
    }

    __aicore__ inline void FinalizeMatrix(int32_t m)
    {
        auto matrixRows = rotation_.G();
        auto bRows = rotation_.R();
        auto vtRows = rotation_.Trans();
        auto tmp = rotation_.Tmp();
        auto scalar = rotation_.Params();

        // The first workset is large enough for one [d,32] matrix at every
        // supported order. Load once, reduce all row norms in UB, then prepare
        // padded B/Vt rows in two other non-overlapping worksets.
        M3M2();
        DataCopy(matrixRows, matrix_[static_cast<int64_t>(m) * d_ * colsPad_],
            d_ * colsPad_);
        M2V();
        M3M2();
        DataCopy(scalar, scales_[static_cast<int64_t>(m) * 8], 8);
        M2S();
        const float scale = scalar.GetValue(0);

        for (int32_t i = 0; i < rows_; ++i) {
            auto row = matrixRows[i * colsPad_];
            Mul(tmp, row, row, colsPad_);
            ReduceSum(scalar[i], tmp, row, colsPad_);
        }
        rotation_.V2S();

        float largest = 0.0f;
        for (int32_t i = 0; i < rows_; ++i) {
            const float norm2 = scalar.GetValue(i);
            const float norm = sqrt(norm2 > 0.0f ? norm2 : 0.0f);
            if (norm > largest) largest = norm;
        }

        const auto bLayout = SmallFinalizeRowCopyLayout(cols_);
        const auto vtLayout = bLayout;
        for (int32_t i = 0; i < rows_; ++i) {
            auto src = matrixRows[i * colsPad_];
            auto b = bRows[i * colsPad_];
            auto vt = vtRows[i * colsPad_];
            const float norm2 = scalar.GetValue(i);
            const float norm = sqrt(norm2 > 0.0f ? norm2 : 0.0f);
            scalar.SetValue(i, norm * scale);

            // B keeps the rotated magnitude; Vt stores the normalized row.
            Muls(b, src, scale, colsPad_);
            if (norm > 1e-6f * (largest > 1e-30f ? largest : 1e-30f))
                Muls(vt, src, 1.0f / norm, colsPad_);
            else
                Duplicate(vt, 0.0f, colsPad_);
        }

        // Skip the zero-padded UB columns while writing compact output rows.
        // Source rows stay immutable until the single MTE3->Vector completion
        // event below, so all row copies can be queued without row-level waits.
        V2M3();
        for (int32_t i = 0; i < rows_; ++i) {
            DataCopyPad(bout_[static_cast<int64_t>(m) * rows_ * cols_ + i * cols_],
                bRows[i * colsPad_],
                DataCopyExtParams{bLayout.blockCount, bLayout.blockBytes,
                    bLayout.sourceStrideBytes, bLayout.destinationStrideBytes, 0});
            DataCopyPad(vt_[static_cast<int64_t>(m) * rows_ * cols_ + i * cols_],
                vtRows[i * colsPad_],
                DataCopyExtParams{vtLayout.blockCount, vtLayout.blockBytes,
                    vtLayout.sourceStrideBytes, vtLayout.destinationStrideBytes, 0});
        }
        S2M3();
        DataCopyPad(sigma_[static_cast<int64_t>(m) * rows_], scalar,
            DataCopyExtParams{1, static_cast<uint32_t>(rows_ * sizeof(float)), 0, 0, 0});

        if (computeQ_) {
            // G is no longer needed after preparing B/Vt. The V_MTE2 event
            // orders its last vector read before this full-matrix overwrite.
            rotation_.V2M2();
            DataCopy(matrixRows, q_[static_cast<int64_t>(m) * d_ * d_], d_ * d_);
            M2V();
            const auto qLayout = SmallFinalizeRowCopyLayout(rows_);
            V2M3();
            for (int32_t i = 0; i < rows_; ++i) {
                DataCopyPad(qout_[static_cast<int64_t>(m) * rows_ * rows_ + i * rows_],
                    matrixRows[i * d_], DataCopyExtParams{qLayout.blockCount,
                        qLayout.blockBytes, qLayout.sourceStrideBytes,
                        qLayout.destinationStrideBytes, 0});
            }
        }
        M3V();
    }

    __aicore__ inline void M2V() { SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_); }
    __aicore__ inline void M2S() { SetFlag<HardEvent::MTE2_S>(m2s_); WaitFlag<HardEvent::MTE2_S>(m2s_); }
    __aicore__ inline void V2S() { SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_); }
    __aicore__ inline void S2V() { SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_); }
    __aicore__ inline void S2M3() { SetFlag<HardEvent::S_MTE3>(s2m3_); WaitFlag<HardEvent::S_MTE3>(s2m3_); }
    __aicore__ inline void V2M3() { SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_); }
    __aicore__ inline void M3V() { SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_); }
    __aicore__ inline void M3S() { SetFlag<HardEvent::MTE3_S>(m3s_); WaitFlag<HardEvent::MTE3_S>(m3s_); }
    __aicore__ inline void M3M2() { SetFlag<HardEvent::MTE3_MTE2>(m3m2_); WaitFlag<HardEvent::MTE3_MTE2>(m3m2_); }

    SmallRotation rotation_;
    GlobalTensor<float> input_, matrix_, gram_, rotations_, scales_, sigma_, vt_, q_, qout_;
    GlobalTensor<float> bout_;
    GlobalTensor<float> status_;
    LocalTensor<float> outputCtrl_;
    int32_t rows_, cols_, batch_, d_, colsPad_, maxBatch_ = 0;
    int32_t m2v_, m2s_, v2s_, s2v_, s2m3_, v2m3_, m3v_, m3s_, m3m2_;
    bool computeQ_;
};

}  // namespace batched_gesvdj
