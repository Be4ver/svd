#include "mp_micro_device.hpp"

extern "C" __global__ __aicore__ void mp_micro(GM_ADDR input,GM_ADDR sigma,GM_ADDR vt,
    GM_ADDR left,GM_ADDR status,int32_t n,float scale,float tol,int32_t limit,int32_t sorted,
    int32_t rows,int32_t cols,int32_t repeats,GM_ADDR samples) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    for(int rep=0;rep<repeats;++rep) {
        int64_t start=GetSystemCycle();
        GM_ADDR record=status+rep*32;
        if(n==8) MicroJacobi<8>().Run(input,sigma,vt,left,record,scale,tol,limit,sorted,false,rows,cols);
        else if(n==16) MicroJacobi<16>().Run(input,sigma,vt,left,record,scale,tol,limit,sorted,false,rows,cols);
        else if(n==24) MicroJacobi<24>().Run(input,sigma,vt,left,record,scale,tol,limit,sorted,false,rows,cols);
        else if(n==32) MicroJacobi<32>().Run(input,sigma,vt,left,record,scale,tol,limit,sorted,false,rows,cols);
        PipeBarrier<PIPE_ALL>();
        GlobalTensor<int64_t> ticks;
        ticks.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(samples));
        ticks.SetValue(rep,GetSystemCycle()-start);
        DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(ticks[rep]);
    }
#endif
}
