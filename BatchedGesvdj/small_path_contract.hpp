#pragma once

#include <cstdint>

namespace batched_gesvdj {

#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#define BATCHED_GESVDJ_INLINE __aicore__ inline
#else
#define BATCHED_GESVDJ_INLINE inline
#endif

enum class SmallQueueAction : int32_t {
    ApplyAndRequeue,
    ApplyAndResidentTail,
    ApplyAndFinalize,
};

constexpr int32_t kMaxSmallGramOrder = 32;
constexpr int32_t kMaxSmallUbBatchWidth = 32;
constexpr int32_t kSmallVectorRepeatChunkElements = 64;
constexpr int32_t kSmallRotationCoefficientBufferFloats = 2048;

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateRepeatGroupWidth(int32_t gramOrder)
{
    return gramOrder == 8 ? 32 : gramOrder == 16 ? 16 : gramOrder == 32 ? 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateFullRepeatWidth(int32_t gramOrder)
{
    return gramOrder == 8 ? 32 : gramOrder == 16 ? 16 : gramOrder == 32 ? 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramCoefficientPlaneFloats(int32_t gramOrder)
{
    const int32_t width = SmallGramRotateFullRepeatWidth(gramOrder);
    return width == 0 ? 0 : width * gramOrder * gramOrder / 2;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateChunkScratchFloats(int32_t gramOrder)
{
    const int32_t width = SmallGramRotateFullRepeatWidth(gramOrder);
    return width == 0 ? 0 : width * kSmallVectorRepeatChunkElements;
}

struct SmallFloatRange {
    int32_t begin;
    int32_t end;
};

BATCHED_GESVDJ_INLINE constexpr SmallFloatRange SmallGramCoefficientPlaneRange(
    int32_t gramOrder, int32_t planeIndex)
{
    if (gramOrder != 32 || planeIndex < 0 || planeIndex >= 2) return {0, 0};
    const int32_t begin = planeIndex * SmallGramCoefficientPlaneFloats(gramOrder);
    return {begin, begin + SmallGramCoefficientPlaneFloats(gramOrder)};
}

BATCHED_GESVDJ_INLINE constexpr SmallFloatRange SmallGramRotateScratchRange(
    int32_t gramOrder)
{
    return gramOrder == 32 ? SmallFloatRange{0, SmallGramRotateChunkScratchFloats(gramOrder)}
                           : SmallFloatRange{0, 0};
}

struct SmallCyclicPivotPair {
    int32_t row0;
    int32_t row1;
};

BATCHED_GESVDJ_INLINE constexpr SmallCyclicPivotPair SmallCyclicPivotPairForRound(
    int32_t gramOrder, int32_t round, int32_t pairIndex)
{
    if ((gramOrder != 8 && gramOrder != 16 && gramOrder != 32) ||
        round < 0 || round >= gramOrder - 1 || pairIndex < 0 || pairIndex >= gramOrder / 2) {
        return {-1, -1};
    }
    const int32_t ringSize = gramOrder - 1;
    if (pairIndex == 0) return {gramOrder - 1, round};
    const int32_t row0 = (round + pairIndex) % ringSize;
    const int32_t row1 = (round - pairIndex + ringSize) % ringSize;
    return {row0, row1};
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRepeatGroupCount(int32_t matrices,
    int32_t gramOrder)
{
    const int32_t groupWidth = SmallGramRotateRepeatGroupWidth(gramOrder);
    return matrices <= 0 || groupWidth == 0 ? 0 :
        (matrices + groupWidth - 1) / groupWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRepeatGroupSize(int32_t matrices,
    int32_t groupIndex, int32_t gramOrder)
{
    const int32_t groupWidth = SmallGramRotateRepeatGroupWidth(gramOrder);
    if (groupIndex < 0) return 0;
    const int32_t offset = groupIndex * groupWidth;
    if (matrices <= 0 || groupWidth == 0 || offset >= matrices) return 0;
    const int32_t remaining = matrices - offset;
    return remaining < groupWidth ? remaining : groupWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateChunkCount(int32_t gramOrder)
{
    const int32_t halfMatrix = gramOrder * gramOrder / 2;
    return (halfMatrix + kSmallVectorRepeatChunkElements - 1) /
        kSmallVectorRepeatChunkElements;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateChunkElements(int32_t gramOrder,
    int32_t chunkIndex)
{
    const int32_t halfMatrix = gramOrder * gramOrder / 2;
    const int32_t offset = chunkIndex * kSmallVectorRepeatChunkElements;
    if (offset < 0 || offset >= halfMatrix) return 0;
    const int32_t remaining = halfMatrix - offset;
    return remaining < kSmallVectorRepeatChunkElements
        ? remaining : kSmallVectorRepeatChunkElements;
}

struct SmallFinalizeCopyLayout {
    uint16_t blockCount;
    uint32_t blockBytes;
    uint32_t sourceStrideBytes;
    uint32_t destinationStrideBytes;
};

BATCHED_GESVDJ_INLINE constexpr int32_t SmallFinalizeScratchFloats(int32_t gramOrder)
{
    return gramOrder * 32;
}

BATCHED_GESVDJ_INLINE constexpr SmallFinalizeCopyLayout SmallFinalizeRowCopyLayout(int32_t cols)
{
    return {1, static_cast<uint32_t>(cols * sizeof(float)), 0, 0};
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramOrderForRows(int32_t rows)
{
    return rows >= 1 && rows <= 8 ? 8 :
           rows <= 16 && rows >= 9 ? 16 :
           rows <= 32 && rows >= 17 ? 32 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallUbBatchWidth(int32_t gramOrder)
{
    return gramOrder == 8 ? 32 : gramOrder == 16 ? 16 : gramOrder == 32 ? 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramBatchElements(int32_t gramOrder,
    int32_t count)
{
    return count > 0 && count <= SmallUbBatchWidth(gramOrder)
        ? count * gramOrder * gramOrder : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRepeatStrideBlocks(int32_t gramOrder)
{
    return SmallUbBatchWidth(gramOrder) > 0 ? gramOrder * gramOrder / 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramCoefficientRepeatStrideBlocks(
    int32_t gramOrder)
{
    return (gramOrder == 8 || gramOrder == 16 || gramOrder == 32)
        ? gramOrder * gramOrder / 16 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallBatchedGatherSourceOffsetBytes(int32_t matrixIndex,
    int32_t matrixElements)
{
    return matrixIndex >= 0 && matrixElements > 0
        ? matrixIndex * matrixElements * static_cast<int32_t>(sizeof(float)) : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentTailWidth(int32_t gramOrder)
{
    return gramOrder == 8 ? 16 : gramOrder == 16 ? 16 : gramOrder == 32 ? 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr uint32_t SmallResidentGatherLaneOffsetBytes(
    int32_t residentCount, int32_t lane, int32_t column)
{
    if (residentCount < 1 || residentCount > 8 || lane < 0 || lane >= 8 ||
        column < 0 || column >= 32) return 0;
    const int32_t sourceLane = lane < residentCount ? lane : 0;
    return static_cast<uint32_t>((sourceLane * 32 + column) * sizeof(float));
}

BATCHED_GESVDJ_INLINE constexpr bool SmallResidentLaneParticipates(int32_t lane,
    int32_t residentCount, bool completed)
{
    return lane >= 0 && lane < residentCount && !completed;
}

BATCHED_GESVDJ_INLINE constexpr int32_t ResidentTailChunkCount(int32_t items, int32_t chunkWidth)
{
    return items <= 0 || chunkWidth <= 0 ? 0 : (items + chunkWidth - 1) / chunkWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t ResidentTailChunkSize(int32_t items, int32_t chunkWidth,
    int32_t chunkIndex)
{
    if (items <= 0 || chunkWidth <= 0 || chunkIndex < 0) return 0;
    const int32_t offset = chunkIndex * chunkWidth;
    if (offset >= items) return 0;
    const int32_t remaining = items - offset;
    return remaining < chunkWidth ? remaining : chunkWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramPreludeSweepTarget(int32_t gramOrder)
{
    return gramOrder == 8 ? 3 : gramOrder == 16 ? 4 : gramOrder == 32 ? 5 : 0;
}

// Use fixed order-specific prelude counts; active pivots affect the rotation
// coefficients but never the number of Gram sweeps in this stage.
BATCHED_GESVDJ_INLINE constexpr int32_t SmallQueueGramSweepCount(int32_t,
    int32_t gramOrder, int32_t completedSweeps, int32_t maxSweeps, bool)
{
    const int32_t remaining = SmallGramPreludeSweepTarget(gramOrder) - completedSweeps;
    const int32_t sweepBudget = maxSweeps - completedSweeps;
    if (remaining <= 0 || sweepBudget <= 0 || SmallUbBatchWidth(gramOrder) == 0) return 0;
    return remaining < sweepBudget ? remaining : sweepBudget;
}

BATCHED_GESVDJ_INLINE constexpr bool ShouldEnterResidentTail(int32_t,
    int32_t gramOrder, int32_t sweep, int32_t maxSweeps)
{
    const int32_t completed = sweep + 1;
    return SmallGramPreludeSweepTarget(gramOrder) > 0 && sweep >= 0 &&
        maxSweeps > completed && completed >= SmallGramPreludeSweepTarget(gramOrder);
}

BATCHED_GESVDJ_INLINE constexpr SmallQueueAction SmallQueueActionForResult(int32_t,
    int32_t gramOrder, bool, int32_t completedSweeps, int32_t maxSweeps)
{
    const int32_t completed = completedSweeps + 1;
    if (completed >= maxSweeps) return SmallQueueAction::ApplyAndFinalize;
    if (ShouldEnterResidentTail(0, gramOrder, completedSweeps, maxSweeps))
        return SmallQueueAction::ApplyAndResidentTail;
    return SmallQueueAction::ApplyAndRequeue;
}

}  // namespace batched_gesvdj

#undef BATCHED_GESVDJ_INLINE
