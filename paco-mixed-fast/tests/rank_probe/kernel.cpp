#include "fused_vector.hpp"
using namespace blocked_jacobi;
using namespace AscendC;

// Exercise exactly the large-row production paths without allocating
// a full N x N matrix or simulating any pair rotations. A single lane
// owns the first floor(N/40) B rows. The permutation pass uses one AIV
// as in production and all forty lanes consume its disjoint rank slices.
#ifdef __DAV_C220_VEC__
template<class T>
__aicore__ inline void RankPhase(GM_ADDR matrix, GM_ADDR norms, GM_ADDR scales,
                                 GM_ADDR sigma, GM_ADDR order, GM_ADDR vt, int n,
                                 int phase, bool keepOrder) {
    TPipe pipe;
    FusedVector<T> vec;
    vec.Init(&pipe,matrix,matrix,nullptr,nullptr,nullptr,nullptr,scales,nullptr,
             norms,sigma,phase==3?vt:nullptr,nullptr,nullptr,nullptr,nullptr,
             order,n,n,1,64,keepOrder,false,40,40,true,false,true);
    if(phase==0) vec.FinalizeNorms();
    else if(phase==1) vec.FinalizeSort();
    else if(phase==2 || phase==3) vec.FinalizeRankOutputs();
    else if(phase==4 && sizeof(T)==4) vec.InitializeScalePartials();
}
#endif

extern "C" __global__ __aicore__ void rank_probe(
    GM_ADDR matrix, GM_ADDR norms, GM_ADDR scales, GM_ADDR sigma, GM_ADDR order,
    GM_ADDR vt, int n, int phase, int fp16, int keepOrder) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if(fp16) RankPhase<half>(matrix,norms,scales,sigma,order,vt,n,phase,keepOrder!=0);
    else RankPhase<float>(matrix,norms,scales,sigma,order,vt,n,phase,keepOrder!=0);
#endif
}
