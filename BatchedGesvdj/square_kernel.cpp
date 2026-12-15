#include "kernel_operator.h"
#include "small_vector.hpp"
#include "square_rotation.hpp"

// AIV w owns matrices (w / 2) + (w % 2) * 20 + 40*i. No Gram queue, no AIC
// consumer and no shared slot to release. Each worker writes its own status
// and profile line even when it receives no matrices.
extern "C" __global__ __aicore__ void batched_gesvdj_square(GM_ADDR input,
    GM_ADDR sigma, GM_ADDR vt, GM_ADDR status, GM_ADDR bout, GM_ADDR qout,
    GM_ADDR profile, int32_t n, int32_t batch, int32_t maxSweeps, float tol,
    int32_t computeQ, int32_t rowPermutation, int32_t narrow, int32_t diagnostics)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace batched_gesvdj;
    AscendC::TPipe pipe;
    SmallSignals signals;
    signals.Init(nullptr, 0, profile);
    SmallVector vec;
    const int32_t policy = 1 | (narrow << 2) | (diagnostics << 4) |
        ((n == 32 ? 2 : 6) << 11);
    vec.Init(&pipe, input, nullptr, nullptr, nullptr, nullptr, nullptr,
        sigma, vt, status, bout, nullptr, qout, n, n, batch, n,
        computeQ != 0, rowPermutation != 0, policy, 1);
    if (n == 16)
        vec.RunResidentDirect<16>(signals, maxSweeps, tol, false, 0);
    else if (n == 24)
        vec.RunResidentDirect<24>(signals, maxSweeps, tol, false, 0);
    else
        vec.RunResidentDirect<32>(signals, maxSweeps, tol, false, 0);
}
