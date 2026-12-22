#pragma once

#include <cstdint>

namespace blocked_jacobi {

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_AIV_PARTITION_AICORE __aicore__
#else
#define BLOCKED_JACOBI_AIV_PARTITION_AICORE
#endif

struct AivRange {
    int begin;
    int end;
};

// Split [0, total) into deterministic, disjoint half-open ranges.
BLOCKED_JACOBI_AIV_PARTITION_AICORE constexpr AivRange MakeAivRange(
    int total, int endpoint, int endpointCount)
{
    if (total <= 0 || endpointCount <= 0 || endpoint < 0 || endpoint >= endpointCount)
        return {0, 0};
    const int64_t count = endpointCount;
    return {
        static_cast<int>(static_cast<int64_t>(total) * endpoint / count),
        static_cast<int>(static_cast<int64_t>(total) * (endpoint + 1) / count),
    };
}

#undef BLOCKED_JACOBI_AIV_PARTITION_AICORE

} // namespace blocked_jacobi
