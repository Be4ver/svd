#include "mp_basis_mm_device.hpp"

extern "C" __global__ __aicore__ void mp_basis_mm(GM_ADDR left,GM_ADDR right,GM_ADDR w,int n,int d,int shape) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIC_ONLY);
#ifdef __DAV_C220_CUBE__
    TPipe pipe;
    if(d) RowProduct<half>().Run(pipe,left,right,w,n,d,shape);
    else RowProduct<float>().Run(pipe,left,right,w,n,d,shape);
#endif
}
