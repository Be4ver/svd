#pragma once
#include <cstdint>
#if defined(__CCE_AICORE__)
#include "kernel_operator.h"
#else
#include <stdexcept>
#endif

// The AIV-only solvers assign the same disjoint matrices on every pass.
// They can replay without cross-core barriers. Each worker owns its line,
// including workers with no panels. Single solves use ACL event timing.
namespace svd_replay {
constexpr int words = 8;
constexpr int bytes = words * sizeof(uint64_t);
#if defined(__CCE_AICORE__)
__aicore__ inline void Record(GM_ADDR base, int rep, int workers, uint64_t start) {
    using namespace AscendC;
    GlobalTensor<int64_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(base));
    const int index = (rep * workers + GetBlockIdx()) * words;
    PipeBarrier<PIPE_ALL>();
    dst.SetValue(index, GetSystemCycle() - start);
    DataSyncBarrier<MemDsbT::DDR>();
    DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(dst[index]);
    DataSyncBarrier<MemDsbT::DDR>();
}
#else
inline float Milliseconds(const uint64_t* lines, int rep, int workers) {
    uint64_t peak = 0;
    for (int i = 0; i < workers; ++i) {
        const auto ticks = lines[(rep * workers + i) * words];
        if (ticks > peak) peak = ticks;
    }
    if (!peak || peak == UINT64_MAX) throw std::runtime_error("invalid batch device timer");
    return static_cast<float>(peak / 50000.0);
}
#endif
} // namespace svd_replay
