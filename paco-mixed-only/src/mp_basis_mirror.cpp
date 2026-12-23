#include "mp_basis_mirror_device.hpp"

extern "C" __global__ __aicore__ void mp_basis_mirror(GM_ADDR w,int n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    MirrorGram().Run(pipe,w,n,GetBlockNum());
#endif
}
