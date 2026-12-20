#pragma once

#ifndef SVD_GROUP_MICRO_BATCH
#define SVD_GROUP_MICRO_BATCH 0
#endif

#ifndef SVD_MICRO_PAIR_SUFFIX
#define SVD_MICRO_PAIR_SUFFIX 0
#endif

#ifndef SVD_MICRO_ADAPTIVE
#define SVD_MICRO_ADAPTIVE 0
#endif

#ifndef SVD_REFINE_MICRO_FACTORS
#define SVD_REFINE_MICRO_FACTORS 0
#endif

namespace triangular {
// One AIV receives a cyclic subsequence. A group combines independent
// matrices only along vector lanes, never along a reduction dimension.
constexpr int MicroWidth(int n) { return n==8 ? 8 : n==16 || n==24 || n==32 ? 4 : 1; }
constexpr int kMinGrouped=3;

// Count each member of a wide group and, if enabled, an exact pair.
// A lone remainder always uses the single-matrix implementation.
constexpr int GroupedCount(int n,int batch,int lanes,bool sorted,bool enabled,
                           bool pairSuffix=SVD_MICRO_PAIR_SUFFIX!=0) {
    if(!enabled || sorted || lanes<1 || batch<lanes || MicroWidth(n)==1) return 0;
    const int width=MicroWidth(n);
    const int minimum=pairSuffix?2:kMinGrouped;
    int result=0;
    for(int lane=0;lane<lanes;++lane) {
        const int count=1+(batch-1-lane)/lanes;
        const int tail=count%width;
        result+=count-(tail<minimum?tail:0);
    }
    return result;
}
// The widest instantiated group that actually runs. If no lane owns
// three matrices, a nonzero grouped count can only refer to pairs.
constexpr int GroupCapacity(int n,int batch,int lanes,int grouped) {
    return !grouped?1:batch<=2*lanes?2:MicroWidth(n);
}
} // namespace triangular
