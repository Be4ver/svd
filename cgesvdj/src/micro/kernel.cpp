#include "../../../svd_device_input.hpp"
#include "../../../svd_ring.hpp"
#include "../../../svd_narrow.hpp"
#include "kernel_operator.h"
#include "../../../svd_vector.hpp"
#include "contract.hpp"

extern "C" __global__ __aicore__ void cgesvdj_micro(GM_ADDR input, GM_ADDR sigma,
    GM_ADDR output, GM_ADDR trace, int32_t order, int32_t columns, int32_t length,
    int32_t maxSweeps, float tol, int32_t flags, int32_t repeat)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if(!svd_pre::Small(input,trace+repeat*bcj::TraceWords*sizeof(uint64_t),
                       2*order*length,flags>>8,columns,length,(flags&4)?0:39)) return;
    for (int rep = 0; rep < repeat; ++rep) {
        AscendC::TPipe pipe;
        GM_ADDR record = trace + rep * bcj::TraceWords * sizeof(uint64_t);
        if (order == 1) {
            svd_vector::Normalize<true>(pipe, input, sigma, (flags & 2) ? output : nullptr,
                                        nullptr, record, columns);
        } else if (flags & 4) {
            svd_narrow::Jacobi<true>().Run(pipe, input, sigma, output, record, order, columns,
                                           length, maxSweeps, tol, flags & 2);
        } else {
            svd_ring::Jacobi<true>().Run(pipe, input, sigma, output, record, order, columns,
                                         length, maxSweeps, tol, flags & 2);
        }
    }
}
