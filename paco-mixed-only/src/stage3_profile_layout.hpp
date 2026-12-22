#pragma once
#include "pair_version_cache.hpp"

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_STAGE3_PROFILE_AICORE __aicore__
#else
#define BLOCKED_JACOBI_STAGE3_PROFILE_AICORE
#endif

namespace blocked_jacobi {

// The profile area is an array of two-cache-line records.  A record contains
// sixteen signed 64-bit counters, so its first slot is line * 8 and its last
// slot is in the following cache line.
struct Stage3ProfileLayout {
    static constexpr int CounterCount = 16;
    static constexpr int RecordLines = 2;

    BLOCKED_JACOBI_STAGE3_PROFILE_AICORE static constexpr int BaseLines(
        int coreLines, int skipLines) {
        return coreLines + skipLines;
    }

    BLOCKED_JACOBI_STAGE3_PROFILE_AICORE static constexpr int ActorCount(int workers) {
        return workers + workers / 2;
    }

    BLOCKED_JACOBI_STAGE3_PROFILE_AICORE static constexpr int RecordLine(
        int sweep, int actor, int workers) {
        return (sweep * ActorCount(workers) + actor) * RecordLines;
    }

    BLOCKED_JACOBI_STAGE3_PROFILE_AICORE static constexpr int TotalLines(
        int maxSweeps, int workers) {
        return maxSweeps > 0 && workers > 0
            ? maxSweeps * ActorCount(workers) * RecordLines : 0;
    }

    BLOCKED_JACOBI_STAGE3_PROFILE_AICORE static constexpr int WorkspaceLines(
        int workers, int blocks, int qAccumJobs, bool skipEnabled,
        int maxSweeps, bool profileEnabled) {
        return PairCacheWorkspaceLayout::TotalLines(workers, blocks, qAccumJobs, skipEnabled, maxSweeps) +
            (profileEnabled ? TotalLines(maxSweeps, workers) : 0);
    }

    BLOCKED_JACOBI_STAGE3_PROFILE_AICORE static constexpr int CounterOffset(
        int profileBase, int sweep, int actor, int workers, int slot) {
        return (profileBase + RecordLine(sweep, actor, workers)) * 8 + slot;
    }
};
} // namespace blocked_jacobi

#undef BLOCKED_JACOBI_STAGE3_PROFILE_AICORE
