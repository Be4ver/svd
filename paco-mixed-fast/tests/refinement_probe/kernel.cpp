#include "fused_common.hpp"
#include "block_rotation.hpp"

// A single simulated AIV alternates both pairing modes. Match the owner's
// AcquireInputs / ReleaseOutputs around every independent ParametersJob.
extern "C" __global__ __aicore__ void pair_probe(GM_ADDR rows,GM_ADDR grams,GM_ADDR rotations,
        GM_ADDR flags,int d,int cp,int jobs,int onlyCross,int halfMode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    using namespace AscendC;
    using namespace blocked_jacobi;
    TPipe pipe;
    BlockRotation rotation;
    rotation.Init(&pipe,d);
    GlobalTensor<float> x,g,r,f;
    GlobalTensor<half> rh;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rows));
    g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(grams));
    r.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rotations));
    rh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(rotations));
    f.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(flags));
    const int s2m2=pipe.FetchEventID(HardEvent::S_MTE2),m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    SparseGramRefinement refinement;
    refinement.Init(x,g,rotation.Scratch(),cp,d,
        {(int)pipe.FetchEventID(HardEvent::MTE2_S),(int)pipe.FetchEventID(HardEvent::MTE2_V),
         (int)pipe.FetchEventID(HardEvent::V_S),(int)pipe.FetchEventID(HardEvent::S_V),
         (int)pipe.FetchEventID(HardEvent::S_MTE3),m3s,
         (int)pipe.FetchEventID(HardEvent::MTE3_MTE2),(int)pipe.FetchEventID(HardEvent::V_MTE2),s2m2},d/2);
    for(int j=0;j<jobs;++j) {
        SetFlag<HardEvent::S_MTE2>(s2m2); WaitFlag<HardEvent::S_MTE2>(s2m2);
        const bool cross=onlyCross || (j&1);
        refinement.SelectMatrix(j);
        if(onlyCross==2) {
            // Call the real correction on a frozen Gram and inspect GM
            // before a rotation can hide a one-bit difference in the dot.
            refinement.Run(j,0,1,0x1.4p-22f);
            continue;
        }
        if(halfMode) rotation.Run(g,rh,f,j,d,1,0.01f,cross,true);
        else rotation.Run(g,r,f,j,d,1,0x1.4p-22f,cross,true,0,1,&refinement,0,1);
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    }
#endif
}
