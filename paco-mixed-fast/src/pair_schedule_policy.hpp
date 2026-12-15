#pragma once

namespace blocked_jacobi {
// Precision flags 0..5 are already used by the Jacobi kernel. No change to
// the public kernel signature, QR launch parameters or global-phase paths.
constexpr int kBalancedPairs = 1 << 6;
constexpr int kSweepPairs = 1 << 7;

enum class PairSchedule { Auto, Static, Sweep, Balanced };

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
constexpr int PairScratchCount(int jobs, int groups, bool balanced) {
    return balanced && jobs < 4 * groups ? 4 * groups : jobs;
}

constexpr const char* PairScheduleName(PairSchedule mode) {
    return mode == PairSchedule::Balanced ? "balanced" : mode == PairSchedule::Sweep ? "sweep" : "static";
}
}
