#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__)
#define MP_STOP_INLINE __aicore__ inline
#else
#define MP_STOP_INLINE inline
#endif
namespace blocked_jacobi {
// A mixed-only stagnation safeguard. A plateau is not convergence: FP32
// still performs strict refinement. Nearly fully active sweeps cannot trigger
// it; an active tail of at most 3/4 must fail to improve by 1% for four sweeps.
struct MixedStage1StopPolicy {
    int best=0x7fffffff,stale=0;
    MP_STOP_INLINE bool Observe(int sweep,int activePairs,int totalPairs) {
        if(activePairs<=0 || totalPairs<=0) return false;
        if(static_cast<int64_t>(activePairs)*100 < static_cast<int64_t>(best)*99) {
            best=activePairs; stale=0;
        } else ++stale;
        return sweep>=8 && static_cast<int64_t>(activePairs)*4<=static_cast<int64_t>(totalPairs)*3 && stale>=4;
    }
};
}
#undef MP_STOP_INLINE
