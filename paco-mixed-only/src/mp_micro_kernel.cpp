#include "../../svd_device_input.hpp"
#include "../../svd_narrow.hpp"
#include "mp_micro_device.hpp"
#include "../../svd_vector.hpp"

extern "C" __global__ __aicore__ void mp_micro(GM_ADDR input,GM_ADDR sigma,GM_ADDR vt,
    GM_ADDR left,GM_ADDR status,int32_t n,float scale,float tol,int32_t limit,int32_t sorted,
    int32_t rows,int32_t cols,int32_t repeats,GM_ADDR samples) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if(n==1 || (sorted&8)) {
        const int width=((rows>cols?rows:cols)+7)/8*8;
        const int pitch=width+(n>1 && (sorted&1)?(n+7)/8*8:0);
        if(!svd_pre::Small(input,status+repeats*32,n*pitch,n,width,pitch,0)) return;
    }
    for(int rep=0;rep<repeats;++rep) {
        int64_t start=GetSystemCycle();
        GM_ADDR record=status+rep*32;
        if(n==1) {
            TPipe pipe;
            svd_vector::Normalize<false>(pipe,input,sigma,left,vt,record,
                                         ((rows>cols?rows:cols)+7)/8*8);
        } else if(sorted&8) { // resident Jacobi, including unpadded small squares
            TPipe pipe;
            const int width=((rows>cols?rows:cols)+7)/8*8;
            svd_narrow::Jacobi<false>().Run(pipe,input,sigma,left,record,n,width,
                                            width+((sorted&1)?(n+7)/8*8:0),limit,tol,sorted&2);
        } else if(n==8) MicroJacobi<8>().Run(input,sigma,vt,left,record,scale,tol,limit,sorted,false,rows,cols);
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
