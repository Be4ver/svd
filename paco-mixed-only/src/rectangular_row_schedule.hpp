#pragma once

namespace blocked_jacobi {

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_ROW_SCHEDULE_AICORE __aicore__
#else
#define BLOCKED_JACOBI_ROW_SCHEDULE_AICORE
#endif

struct RectRowRange {
    int begin;
    int end;
};

// Balanced, contiguous half-open row range owned by one worker.
BLOCKED_JACOBI_ROW_SCHEDULE_AICORE constexpr RectRowRange RectRowPartition(
    int rows, int worker, int workers)
{
    return {rows * worker / workers, rows * (worker + 1) / workers};
}

#undef BLOCKED_JACOBI_ROW_SCHEDULE_AICORE

} // namespace blocked_jacobi
