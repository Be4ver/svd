#include "fused_common.hpp"
#include "small_vt_policy.hpp"
#include "rectangular_vector.hpp"

// Apply the production sort and output restore without running a QR.
// No input aliases a write. The norm vector also supplies dummy scales
// and singular values, which do not contribute to the recovered Q.
extern "C" __global__ __aicore__ void order_probe(GM_ADDR norms, GM_ADDR packed,
    GM_ADDR order, GM_ADDR inverse, GM_ADDR source, GM_ADDR restored,
    GM_ADDR sigma, int m, int batch, int layout) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const int n=layout==2?m+1:1;
    RectangularVectorStage(nullptr,packed,nullptr,nullptr,norms,norms,order,inverse,
        nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
        nullptr,nullptr,nullptr,nullptr,m,1,batch,4,1,0);
    blocked_jacobi::DeviceBarrier();
    if(layout!=0) {
        RectangularVectorStage(nullptr,nullptr,nullptr,nullptr,norms,nullptr,nullptr,
            inverse,nullptr,nullptr,norms,nullptr,source,nullptr,nullptr,source,
            nullptr,sigma,nullptr,restored,m,n,batch,2,1,0);
        blocked_jacobi::DeviceBarrier();
    }
}
