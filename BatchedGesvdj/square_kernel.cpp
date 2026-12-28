#include "kernel_operator.h"
#include "../svd_replay.hpp"
#include "small_vector.hpp"
#include "square_rotation.hpp"

// AIV w owns matrices (w / 2) + (w % 2) * 20 + 40*i. No Gram queue, no AIC
// consumer and no shared slot to release. Each worker writes its own status
// and profile line even when it receives no matrices.
extern "C" __global__ __aicore__ void batched_gesvdj_square(GM_ADDR input,
    GM_ADDR sigma, GM_ADDR vt, GM_ADDR status, GM_ADDR bout, GM_ADDR qout,
    GM_ADDR profile, int32_t n, int32_t rows, int32_t cols, int32_t batch, int32_t maxSweeps, float tol,
    int32_t computeQ, int32_t rowPermutation, int32_t narrow, int32_t diagnostics, int32_t repeat)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace batched_gesvdj;
    AscendC::TPipe pipe;
    SmallVector vec;
    const int32_t policy = 1 | (narrow << 2) | (diagnostics << 4) |
        ((n == 32 ? 2 : 6) << 11);
    // The wavefront runs on an n-by-n UB panel. All GM transfers and the
    // public Q stride still use the unpadded dimensions.
    vec.Init(&pipe, input, sigma, vt, status, bout, qout, profile, rows, cols, batch, n,
        computeQ != 0, rowPermutation != 0, policy, 1);
    for (int rep = 0; rep < repeat; ++rep) {
        const uint64_t start = AscendC::GetSystemCycle();
        if (n == 16)
            vec.RunResidentDirect<16>(maxSweeps, tol, false, 0);
        else if (n == 24)
            vec.RunResidentDirect<24>(maxSweeps, tol, false, 0);
        else
            vec.RunResidentDirect<32>(maxSweeps, tol, false, 0);
        if (repeat > 1)
            svd_replay::Record(profile + kSmallProfileEndpointCount * kSmallProfileLineBytes,
                               rep, kWorkerCount, start);
    }
}
