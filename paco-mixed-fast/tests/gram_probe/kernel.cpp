#include "fused_cube.hpp"
#include "gram_diagonal_vector.hpp"

// Four row blocks. Round zero fills every self-product. In the next
// matching compare compact XY^T with an independent full Gram launch.
extern "C" __global__ __aicore__ void gram_probe(GM_ADDR input, GM_ADDR scratch,
        GM_ADDR assembled, int d, int cp, int round, int pattern) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    using namespace blocked_jacobi;
    TPipe pipe;
    const int b=d/2, count=d*d, plane=6*count;
#ifdef __DAV_C220_CUBE__
    FusedCube<float> cube;
    cube.Init(&pipe,input,nullptr,scratch,nullptr,nullptr,nullptr,b,4,cp,
              false,true,nullptr,false,1,false);
    for(int p=0;p<2;++p) cube.GramJob(FullPairTask(p,0,4),p,plane,false);
    for(int p=0;p<2;++p) cube.GramJob(FullPairTask(p,round,4),2+p,plane,true);
    for(int p=0;p<2;++p) cube.GramJob(FullPairTask(p,round,4),4+p,0,false);
    // GetSystemCycle is zero on this CAModel. Use a separate launch
    // per pattern with the same six warmup/reference pairs in all of
    // them. Retain both the full and the assembled results to compare.
    if(pattern) for(int pass=0;pass<2;++pass) {
        for(int p=0;p<2;++p)
            cube.GramJob(FullPairTask(p,round,4),(pattern==3?2:4)+p,pattern==1?0:plane,pattern==3);
    }
#endif
    DeviceBarrier();
#ifdef __DAV_C220_VEC__
    const int p=GetBlockIdx();
    const int a=PairBlock(p,0,round,4), y=PairBlock(p,1,round,4);
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,96*1024);
    auto g=buf.Get<float>();
    GlobalTensor<float> src,dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scratch));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(assembled));
    const int s2m=pipe.FetchEventID(HardEvent::S_MTE2);
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    SetFlag<HardEvent::S_MTE2>(s2m);
    WaitFlag<HardEvent::S_MTE2>(s2m);
    LoadPairGram(g,src,2+p,d,plane,a,y);
    SetFlag<HardEvent::MTE2_V>(m2v);
    WaitFlag<HardEvent::MTE2_V>(m2v);
    MirrorPairGram(g,g[count],g[count+b*b],d);
    SetFlag<HardEvent::V_MTE3>(v2m);
    WaitFlag<HardEvent::V_MTE3>(v2m);
    DataCopy(dst[p*count],g,count);
    SetFlag<HardEvent::MTE3_S>(m3s);
    WaitFlag<HardEvent::MTE3_S>(m3s);
#endif
    DeviceBarrier();
}
