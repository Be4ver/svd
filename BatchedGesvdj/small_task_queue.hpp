#pragma once

#include "small_path_contract.hpp"

#include <cstdint>

namespace batched_gesvdj {

#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#define SMALL_TASK_QUEUE_INLINE __aicore__ inline
#else
#define SMALL_TASK_QUEUE_INLINE inline
#endif

enum SmallQueueState : int32_t {
    kQueueEmpty = 0,
    kQueueGramReady = 1,
    kQueueTailReady = 2,
    kQueueResultReady = 3,
    kQueueFinalizeReady = 4,
    kQueueDone = 5,
    kQueueReady = 6,
};

SMALL_TASK_QUEUE_INLINE constexpr SmallQueueState SmallQueueInitialState(int32_t gramOrder,
    int32_t preludeSweeps)
{
    return gramOrder == 8 ||
        ((gramOrder == 16 || gramOrder == 24 || gramOrder == 32) && preludeSweeps <= 0)
        ? kQueueTailReady : kQueueGramReady;
}

SMALL_TASK_QUEUE_INLINE constexpr SmallQueueState SmallQueueInitialState(int32_t gramOrder)
{
    return SmallQueueInitialState(gramOrder, SmallGramPreludeSweepTarget(gramOrder));
}

struct SmallQueueEntry {
    int64_t ticket;
    int32_t matrix;
    int32_t sweep;
    int32_t lane;
    int32_t activeRotations;
    int32_t state;
    int32_t sweepsProcessed;
};

struct SmallQueueDescriptor {
    int32_t mailbox;
    SmallQueueEntry entry;
};

SMALL_TASK_QUEUE_INLINE SmallQueueDescriptor DecodeSmallQueueDescriptor(const int64_t* words)
{
    return SmallQueueDescriptor{static_cast<int32_t>(words[0]),
        SmallQueueEntry{words[1], static_cast<int32_t>(words[2]),
            static_cast<int32_t>(words[3]), static_cast<int32_t>(words[4]),
            static_cast<int32_t>(words[5]), static_cast<int32_t>(words[6]),
            static_cast<int32_t>(words[7])}};
}



SMALL_TASK_QUEUE_INLINE constexpr bool SmallQueueIsBatchHead(int32_t slot, int32_t batchWidth)
{
    return slot >= 0 && batchWidth > 0 && slot % (2 * batchWidth) < 2;
}

SMALL_TASK_QUEUE_INLINE constexpr int32_t SmallQueueBatchSlot(int32_t head, int32_t item)
{
    return head + 2 * item;
}

SMALL_TASK_QUEUE_INLINE constexpr int32_t SmallQueueBatchCount(int32_t head, int32_t depth,
    int32_t batchWidth)
{
    if (head < 0 || head >= depth || batchWidth <= 0) return 0;
    const int32_t count = (depth - 1 - head) / 2 + 1;
    return count < batchWidth ? count : batchWidth;
}

}  // namespace batched_gesvdj

#undef SMALL_TASK_QUEUE_INLINE
