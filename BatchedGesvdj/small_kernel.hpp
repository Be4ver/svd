#pragma once

#include "kernel_operator.h"
#include "queue_protocol.hpp"
#include "small_common.hpp"
#ifdef __DAV_C220_CUBE__
#include "small_cube.hpp"
#endif
#ifdef __DAV_C220_VEC__
#include "small_rotation.hpp"
#include "small_vector.hpp"
#endif

namespace batched_gesvdj {
using namespace AscendC;

#ifdef __DAV_C220_VEC__
__aicore__ inline void RunAiv(GM_ADDR input, GM_ADDR matrix, GM_ADDR gram,
    GM_ADDR rotations, GM_ADDR scales, GM_ADDR sigma, GM_ADDR vt, GM_ADDR status,
    GM_ADDR bout, GM_ADDR q, GM_ADDR qout, GM_ADDR sync,
    GM_ADDR residentGatherTemplates,
    int32_t rows, int32_t cols, int32_t batch, int32_t gramOrder, int32_t queueDepth,
    int32_t activeCores, int32_t maxSweeps, float tol, bool fixed, bool computeQ)
{
    TPipe pipe;
    const int32_t queueSlots = kAicCount * queueDepth;
    SmallSignals signals;
    signals.Init(sync, queueSlots);
    SmallVector vec;
    vec.Init(&pipe, input, matrix, gram, rotations, nullptr, scales, sigma, vt,
        status, bout, q, qout, rows, cols, batch, gramOrder, computeQ,
        residentGatherTemplates);
    vec.Initialize();
    vec.DrainWrites();
    const int32_t worker = GetBlockIdx();
    signals.Publish(signals.InitLine(worker), 1);
    vec.RunQueue(signals, queueDepth, activeCores, maxSweeps, tol, fixed);
}
#endif

#ifdef __DAV_C220_CUBE__
__aicore__ inline void RunAic(GM_ADDR matrix, GM_ADDR gram, GM_ADDR rotations,
    GM_ADDR q, GM_ADDR sync, int32_t rows, int32_t cols, int32_t batch,
    int32_t gramOrder, int32_t queueDepth, int32_t maxSweeps, float tol,
    bool fixed, bool computeQ)
{
    TPipe pipe;
    const int32_t core = GetBlockIdx();
    const int32_t activeCores = batch < kAicCount ? batch : kAicCount;
    const int32_t localCount = core < batch ? (batch - 1 - core) / kAicCount + 1 : 0;
    const int32_t queueSlots = kAicCount * queueDepth;
    const int32_t batchWidth = SmallUbBatchWidth(gramOrder);
    SmallSignals signals;
    signals.Init(sync, queueSlots);
    SmallCube cube;
    cube.Init(&pipe, matrix, gram, rotations, q, gramOrder, 32, computeQ);

    // Initialization handoff: each AIV has normalized its disjoint B/Q rows;
    // the paired AIC waits for both lane tokens before the first Cube Gram.
    const int64_t token = 1;
    for (int32_t lane = 0; lane < 2; ++lane)
        if (!signals.Wait(signals.InitLine(2 * core + lane), token)) {
            signals.Abort(core);
            return;
        }

    SmallQueueEntry entries[kMaxSmallUbBatchWidth * 2]{};
    int32_t nextOrdinal = 0, completed = 0, polls = 0;
    int64_t ticket = 0;

    // Prime a bounded 2*K per-core ring. The two AIV lanes own even/odd slots;
    // queue memory is bounded independently of the total batch size.
    for (int32_t slot = 0; slot < queueDepth; ++slot) {
        auto& e = entries[slot];
        e.ticket = ticket++;
        e.lane = slot & 1;
        if (nextOrdinal < localCount) {
            e.matrix = core + kAicCount * nextOrdinal++;
            e.sweep = 0;
            e.activeRotations = 0;
            e.sweepsProcessed = 0;
            e.state = SmallQueueInitialState(gramOrder);
            if (e.state == kQueueGramReady)
                cube.GramToSlot(e.matrix, core * queueDepth + slot);
        } else {
            e.state = kQueueEmpty;
        }
    }
    for (int32_t lane = 0; lane < 2; ++lane) {
        const int32_t head = lane;
        const int32_t laneDepth = (queueDepth - head + 1) / 2;
        const int32_t count = laneDepth < batchWidth ? laneDepth : batchWidth;
        bool ready = false;
        SmallQueueEntry batchEntries[kMaxSmallUbBatchWidth]{};
        for (int32_t i = 0; i < count; ++i)
        {
            batchEntries[i] = entries[SmallQueueBatchSlot(head, i)];
            ready = ready || batchEntries[i].state == kQueueGramReady ||
                batchEntries[i].state == kQueueTailReady;
        }
        signals.PublishQueueBatch(core * queueDepth + head, count,
            batchEntries, ready ? kQueueReady : kQueueEmpty);
    }

    while (completed < localCount) {
        if ((++polls & 4095) == 0 && signals.Aborted(core)) break;
        for (int32_t lane = 0; lane < 2; ++lane) {
            const int32_t head = lane;
            const int32_t laneDepth = (queueDepth - head + 1) / 2;
            const int32_t count = laneDepth < batchWidth ? laneDepth : batchWidth;
            if (count == 0) continue;
            const int32_t queueHead = core * queueDepth + head;
            if (signals.Read(signals.QueueLine(queueHead)) != kQueueResultReady) continue;
            SmallQueueEntry batchEntries[kMaxSmallUbBatchWidth]{};
            signals.ReadQueueBatch(queueHead, count, batchEntries);
            bool ready = false;
            for (int32_t i = 0; i < count; ++i) {
                auto& e = batchEntries[i];
                const int32_t localSlot = SmallQueueBatchSlot(head, i);
                const int32_t globalSlot = core * queueDepth + localSlot;
                if (e.state == kQueueDone) {
                    ++completed;
                    e.state = kQueueEmpty;
                } else if (e.state == kQueueResultReady) {
                    const SmallQueueAction action = SmallQueueActionForResult(
                        e.activeRotations, gramOrder, fixed,
                        e.sweep + e.sweepsProcessed - 1, maxSweeps);
                    cube.ApplyRotation(e.matrix, globalSlot);
                    e.sweep += e.sweepsProcessed;
                    if (action == SmallQueueAction::ApplyAndResidentTail) {
                        e.state = kQueueTailReady;
                    } else if (action == SmallQueueAction::ApplyAndFinalize) {
                        e.state = kQueueFinalizeReady;
                    } else {
                        e.state = kQueueGramReady;
                        cube.GramToSlot(e.matrix, globalSlot);
                    }
                }
                if (e.state == kQueueEmpty && nextOrdinal < localCount) {
                    e.matrix = core + kAicCount * nextOrdinal++;
                    e.sweep = 0;
                    e.lane = lane;
                    e.activeRotations = 0;
                    e.sweepsProcessed = 0;
                    e.state = SmallQueueInitialState(gramOrder);
                    if (e.state == kQueueGramReady)
                        cube.GramToSlot(e.matrix, globalSlot);
                    e.ticket = ticket++;
                }
                ready = ready || e.state == kQueueGramReady || e.state == kQueueTailReady ||
                    e.state == kQueueFinalizeReady;
            }
            signals.PublishQueueBatch(queueHead, count, batchEntries,
                ready ? kQueueReady : kQueueEmpty);
        }
    }

    for (int32_t lane = 0; lane < 2; ++lane)
        signals.Publish(signals.StopLine(2 * core + lane), token);
    for (int32_t lane = 0; lane < 2; ++lane)
        if (!signals.Wait(signals.AckLine(2 * core + lane), token)) signals.Abort(core);
}
#endif

}  // namespace batched_gesvdj

extern "C" __global__ __aicore__ void batched_gesvdj_small(
    GM_ADDR input, GM_ADDR matrix, GM_ADDR gram, GM_ADDR rotations,
    GM_ADDR scales, GM_ADDR sigma, GM_ADDR vt, GM_ADDR status, GM_ADDR bout,
    GM_ADDR q, GM_ADDR qout, GM_ADDR sync, GM_ADDR residentGatherTemplates,
    int32_t rows, int32_t cols, int32_t batch, int32_t gramOrder,
    int32_t queueDepth, int32_t maxSweeps, float tol, int32_t fixed,
    int32_t computeQ)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_C220_VEC__
    batched_gesvdj::RunAiv(input, matrix, gram, rotations, scales, sigma, vt,
        status, bout, q, qout, sync, residentGatherTemplates, rows, cols, batch,
        gramOrder, queueDepth,
        batch < 20 ? batch : 20, maxSweeps, tol, fixed != 0, computeQ != 0);
#elif defined(__DAV_C220_CUBE__)
    batched_gesvdj::RunAic(matrix, gram, rotations, q, sync, rows, cols, batch,
        gramOrder, queueDepth, maxSweeps, tol, fixed != 0, computeQ != 0);
#endif
}
