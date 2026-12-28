#include "kernel_operator.h"
#include "../svd_replay.hpp"
#include "small_vector.hpp"

// The direct solver starts with its own B and optional Q already in UB.
// It never hands a work item to Cube. Each AIV owns its disjoint matrix
// IDs, one status line and one profile line, even for an empty assignment.
extern "C" __global__ __aicore__ void batched_gesvdj_resident(GM_ADDR input,
    GM_ADDR sigma, GM_ADDR vt, GM_ADDR status, GM_ADDR bout, GM_ADDR qout,
    GM_ADDR profile, int32_t rows, int32_t cols, int32_t batch, int32_t order,
    int32_t maxSweeps, float tol, int32_t fixed, int32_t computeQ,
    int32_t rowPermutation, int32_t rowReorderSweep, int32_t policy, int32_t reduceMode, int32_t repeat)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace batched_gesvdj;
    AscendC::TPipe pipe;
    SmallVector vec;
    vec.Init(&pipe, input, sigma, vt, status, bout, qout, profile, rows, cols, batch, order,
        computeQ != 0, rowPermutation != 0, policy, reduceMode);
    for (int rep = 0; rep < repeat; ++rep) {
        const uint64_t start = AscendC::GetSystemCycle();
        vec.RunResidentDirect(maxSweeps, tol, fixed != 0, rowReorderSweep);
        if (repeat > 1)
            svd_replay::Record(profile + kSmallProfileEndpointCount * kSmallProfileLineBytes,
                               rep, kWorkerCount, start);
    }
}
