#pragma once
#include <cstdint>

#ifndef SVD_COMPACT_PAIR_CACHE
#define SVD_COMPACT_PAIR_CACHE 0
#endif
#ifndef SVD_FUSED_SKIP
#define SVD_FUSED_SKIP 0
#endif
#ifndef SVD_ROW_GENERATIONS
#define SVD_ROW_GENERATIONS 0
#endif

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
        return blocks + (SVD_COMPACT_PAIR_CACHE ? blocks*(blocks-1)/2 : 3*blocks*blocks);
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

// A row updated in matching e publishes modification generation e+1.
// An unchanged test of the pair in e certifies both rows through e. All
// later visits wait for BOTH versions before reading either generation.
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr int PairCheckIndex(int a,int b) {
    const int lo=a<b ? a : b, hi=a<b ? b : a;
    return hi*(hi-1)/2+lo;
}
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr int64_t PairCheckStamp(int round,int epoch) {
    return (static_cast<int64_t>(epoch)<<2) | PairCheckMode(round);
}
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr bool CanSkipStampedPair(
        int sweep,int round,int64_t stamp,int64_t a,int64_t b) {
    return sweep>0 && (stamp&3)==PairCheckMode(round) && a<=(stamp>>2) && b<=(stamp>>2);
}

// The compact cache can carry a last-write generation in bits 32..47 of
// each B version. A cacheable solve has at most 255*200=51000 epochs,
// and 256*255*200/2=6528000 Apply requests across ALL lanes. Non-cacheable
// solves retain their full sequence numbers and unmodified version words.
constexpr bool kRowGenerations=SVD_ROW_GENERATIONS && SVD_COMPACT_PAIR_CACHE;
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr bool UseRowGenerations(
    bool cache,int blocks,int sweeps) {
    return kRowGenerations && cache && blocks>=2 && blocks<=256 && sweeps>0 && sweeps<=200;
}
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr int RowEpoch(int64_t word) {
    return static_cast<int>(static_cast<uint32_t>(word));
}
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr int64_t RowGeneration(int64_t word) {
    return kRowGenerations ? word>>32 : 0;
}

// Only a negative Apply carries generations. Its magnitude holds the
// sequence (bits 0..29), generations in task.a,task.b order (30..45 and
// 46..61), and the optional skipped-Gram tag. A positive Apply always
// sets both generations to the new epoch. No tag reaches either ack.
constexpr int64_t kSkipGramTag=int64_t(1)<<(kRowGenerations?62:48);
constexpr int64_t kApplySequenceMask=(int64_t(1)<<30)-1;
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr int64_t ApplyRequestValue(
    int64_t token,bool changed,bool skipped,int64_t rowA=0,int64_t rowB=0) {
    return changed ? token : -(token | (SVD_FUSED_SKIP && skipped ? kSkipGramTag : 0) |
                              (RowGeneration(rowA)<<30) | (RowGeneration(rowB)<<46));
}
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr bool SkipsGramMailbox(int64_t value) {
    return SVD_FUSED_SKIP && value<0 && ((-value)&kSkipGramTag)!=0;
}
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr int64_t ApplyRequestToken(int64_t value,bool linked=false) {
    const int64_t mask=linked ? kApplySequenceMask : SVD_FUSED_SKIP ? ~kSkipGramTag : int64_t(-1);
    return value<0 ? (-value)&mask : value;
}
BLOCKED_JACOBI_PAIR_CACHE_AICORE constexpr int64_t PublishedRow(
    int epoch,int64_t request,bool second,bool linked) {
    if (!linked) return epoch;
    const int64_t generation=request>0 ? epoch : ((-request)>>(second?46:30))&0xffff;
    return (generation<<32) | epoch;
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
