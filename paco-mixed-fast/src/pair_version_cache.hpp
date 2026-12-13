#pragma once

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_PAIR_CACHE_AICORE __aicore__
#else
#define BLOCKED_JACOBI_PAIR_CACHE_AICORE
#endif

namespace blocked_jacobi {
struct PairCacheWorkspaceLayout {
    BLOCKED_JACOBI_PAIR_CACHE_AICORE static constexpr int CoreLines(int workers, int blocks, int qAccumJobs) {
        const int base = 4 * workers + 2 * blocks + 1;
        return qAccumJobs ? base + 4 * qAccumJobs + workers / 2 + 1 : base;
    }
    BLOCKED_JACOBI_PAIR_CACHE_AICORE static constexpr int PairCacheLines(int blocks) {
        return blocks + 3 * blocks * blocks;
    }
    BLOCKED_JACOBI_PAIR_CACHE_AICORE static constexpr int SkipStatsBaseLine(int workers, int blocks, int qAccumJobs) {
        return CoreLines(workers, blocks, qAccumJobs) + PairCacheLines(blocks);
    }
    BLOCKED_JACOBI_PAIR_CACHE_AICORE static constexpr int TotalLines(int workers, int blocks, int qAccumJobs,
                                                                     bool skipEnabled, int maxSweeps) {
        return CoreLines(workers, blocks, qAccumJobs) +
            (skipEnabled ? PairCacheLines(blocks) + workers * maxSweeps : 0);
    }
    BLOCKED_JACOBI_PAIR_CACHE_AICORE static constexpr int SkipStatsLine(int baseLine, int workers, int worker, int sweep) {
        return baseLine + sweep * workers + worker;
    }
};

BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr int PairCheckMode(int round) {
    return round == 0 ? 1 : 2;
}

BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr bool CanSkipUnchangedPair(
    int sweep, int round, int cachedMode,
    long long blockEpochA, long long checkedEpochA,
    long long blockEpochB, long long checkedEpochB) {
    return sweep > 0 && cachedMode == PairCheckMode(round) &&
           blockEpochA == checkedEpochA && blockEpochB == checkedEpochB;
}
} // namespace blocked_jacobi

#undef BLOCKED_JACOBI_PAIR_CACHE_AICORE
