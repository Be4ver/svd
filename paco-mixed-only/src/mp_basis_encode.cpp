#include "mp_basis_encode_device.hpp"

extern "C" __global__ __aicore__ void mp_basis_encode(GM_ADDR left,GM_ADDR right,GM_ADDR packed,int n,int d) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    EncodeRows().Run(pipe,left,right,packed,n,d,GetBlockNum());
#endif
}
