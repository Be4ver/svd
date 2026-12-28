#include "../../svd_device_input.hpp"
#include "../../svd_ring.hpp"

extern "C" __global__ __aicore__ void mp_ring(GM_ADDR input,GM_ADDR sigma,GM_ADDR factors,
    GM_ADDR status,int32_t k,int32_t width,int32_t length,int32_t limit,float tol,
    int32_t normalize,int32_t repeats,GM_ADDR samples) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    using namespace AscendC;
    if(!svd_pre::Small(input,status+repeats*32,((k+1)/2*2)*length,k,width,length,39)) return;
    for(int rep=0;rep<repeats;++rep) {
        const int64_t start=GetSystemCycle();
        TPipe pipe;
        svd_ring::Jacobi<false>().Run(pipe,input,sigma,factors,status+rep*32,k,width,length,
                                      limit,tol,normalize);
        GlobalTensor<int64_t> ticks;
        ticks.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(samples));
        ticks.SetValue(rep,GetSystemCycle()-start);
        DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(ticks[rep]);
    }
#endif
}
