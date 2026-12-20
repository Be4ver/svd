#pragma once

#ifndef SVD_JOIN_SHORT_Q
#define SVD_JOIN_SHORT_Q 0
#endif
#ifndef SVD_ANTIDIAGONAL_PAIRS
#define SVD_ANTIDIAGONAL_PAIRS 0
#endif
#ifndef SVD_INTERLEAVE_LONG_PAIRS
#define SVD_INTERLEAVE_LONG_PAIRS 0
#endif

namespace blocked_jacobi {
// Precision flags 0..5 are already used by the Jacobi kernel. No change to
// the public kernel signature, QR launch parameters or global-phase paths.
constexpr int kBalancedPairs = 1 << 6;
constexpr int kSweepPairs = 1 << 7;

enum class PairSchedule { Auto, Static, Sweep, Balanced };

// A choice of mathematical partners is independent of lane scheduling.
// One spare bit switches the build default for a single Jacobi launch.
// Older requests and global Q consumers continue to use the build default.
enum class PairOrder { Auto, Circle, Anti, Finish };
constexpr int kTogglePairOrder = 1 << 23;
constexpr bool kDefaultAnti = SVD_ANTIDIAGONAL_PAIRS != 0;
constexpr bool UseAntiOrder(PairOrder order, bool seed) {
    return order==PairOrder::Auto ? kDefaultAnti :
           order==PairOrder::Anti || (order==PairOrder::Finish && !seed);
}
constexpr int PairOrderFlags(bool anti) {
    return anti==kDefaultAnti ? 0 : kTogglePairOrder;
}
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool DecodeAntiOrder(int flags) {
    return kDefaultAnti != ((flags & kTogglePairOrder) != 0);
}
constexpr const char* PairOrderName(int nb,bool anti) {
    return !(nb & (nb-1)) ? "xor" : anti ? "antidiagonal" : "circle";
}

// The launch uses 20 AICs with two lanes apiece. Only single-matrix
// antidiagonal sweeps with at least three jobs per AIC were profiled in
// the long-queue study. Odd lengths also alternate the first slot's parity.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool InterleaveLongPairs(int nb,int jobs,bool balanced,bool anti) {
    return SVD_INTERLEAVE_LONG_PAIRS && balanced && anti && 2*jobs==nb &&
           jobs>=60 && (jobs&1);
}

// With at most one pair per AIC per round, a joint B/Q release eliminates
// the independent Q-version queue. Every producer uses the same launch
// constants, even when a later sweep changes the owner of a row.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool JoinShortQ(int jobs,int groups,bool computeQ,bool accumulateR) {
    return SVD_JOIN_SHORT_Q && computeQ && !accumulateR && jobs>0 && jobs<=groups;
}

// The extra lane polling and the cross-round handoff are not free. On
// 910B3 the low-precision pass benefits above one pair per AIC, whereas
// the FP32 finish still loses time with 32 or fewer pairs on 20 groups.
constexpr PairSchedule ChoosePairSchedule(PairSchedule request, int jobs, int groups, bool coreLocal, bool fp16) {
    if (!coreLocal) return PairSchedule::Static;
    if (request != PairSchedule::Auto) return request;
    return jobs > (fp16 ? groups : (groups * 8) / 5) ? PairSchedule::Balanced : PairSchedule::Sweep;
}

constexpr int PairScheduleFlags(PairSchedule mode) {
    return mode == PairSchedule::Balanced ? kBalancedPairs : mode == PairSchedule::Sweep ? kSweepPairs : 0;
}

// Two private Gram buffers per AIV, also used to address two B rotations
// (four when Q is deferred). Final sorting can reuse the old jobs-sized area.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr int PairScratchCount(int jobs, int groups, bool balanced) {
    return balanced && jobs < 4 * groups ? 4 * groups : jobs;
}

constexpr const char* PairScheduleName(PairSchedule mode) {
    return mode == PairSchedule::Balanced ? "balanced" : mode == PairSchedule::Sweep ? "sweep" : "static";
}
}
