#pragma once

namespace blocked_jacobi {

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_SORT_AICORE __aicore__
#else
#define BLOCKED_JACOBI_SORT_AICORE
#endif

constexpr int kSortWidth = 32;
constexpr int kSortMaxRun = 2048;
constexpr int kSortMaxRuns = 4;

struct SortRun {
    int begin;
    int paddedCount;
    int validCount;
};

struct SortPartitionPlan {
    int rowCount;
    int paddedCount;
    int runCount;
    SortRun runs[kSortMaxRuns];
};

// Sort32 accepts a repeat count up to 255; keeping each fully sorted run at
// or below 2048 entries also keeps every MrgSort input queue within C220's
// 4095-entry limit.
BLOCKED_JACOBI_SORT_AICORE constexpr SortPartitionPlan MakeSortPartitionPlan(int rows)
{
    SortPartitionPlan plan{};
    plan.rowCount = rows;
    plan.paddedCount = ((rows + kSortWidth - 1) / kSortWidth) * kSortWidth;
    plan.runCount = (plan.paddedCount + kSortMaxRun - 1) / kSortMaxRun;
    if (plan.runCount == 0) return plan;

    const int totalBlocks = plan.paddedCount / kSortWidth;
    const int blocksPerRun = totalBlocks / plan.runCount;
    const int extraBlocks = totalBlocks % plan.runCount;
    int begin = 0;
    for (int i = 0; i < plan.runCount; ++i) {
        const int paddedCount = (blocksPerRun + (i < extraBlocks ? 1 : 0)) * kSortWidth;
        const int remaining = rows - begin;
        const int validCount = remaining <= 0 ? 0 : (remaining < paddedCount ? remaining : paddedCount);
        plan.runs[i] = {begin, paddedCount, validCount};
        begin += paddedCount;
    }
    return plan;
}

#undef BLOCKED_JACOBI_SORT_AICORE

} // namespace blocked_jacobi
