#pragma once

// Post-projection 64-column panels only. All GM regions below are private
// to this launch and can be reused by the normal Householder path on a miss.
namespace guarded_panel {
using namespace AscendC;
constexpr int n=64, nn=n*n;

#ifdef __DAV_C220_CUBE__
// The K dimension is partitioned instead of atomically accumulating
// into one 64x64 tile. Each FIX store has exactly one writer. For the
// accepted panel, the same distribution computes Q = X * (R^-T)^T.
template<bool formQ>
__aicore__ inline void Tiles(const __gm__ RectangularArgs* r)
{
    GlobalTensor<float> x,y,z;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->raw));
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(formQ?r->t:r->raw));
    z.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(formQ?r->qout:r->qrA));
    TPipe pipe;
    BatchQrMatmul<float,float,float> mm;
    mm.Init(&pipe);
    mm.SetMatrixLdM(x,y,z,formQ?r->m:n,n,n,n,n);
    for(int i=GetBlockIdx();i<r->m/n;i+=GetBlockNum()) {
        const int start=i*nn;
        mm.Process(start,formQ?0:start,start,n,n,n,-1,formQ,false,!formQ);
    }
}
#endif

#ifdef __DAV_C220_VEC__
// Lanes 0..31 reduce two adjacent rows each. Up to 128 tiles at m=8192
// fit in 64 KiB UB. Lanes 32..39 still join every phase boundary.
__aicore__ inline void Combine(const __gm__ RectangularArgs* r)
{
    const int lane=GetBlockIdx(),rows=2*n;
    if(lane>=32) return;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,64*1024);
    auto data=storage.Get<float>();
    GlobalTensor<float> parts,gram;
    parts.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->qrA));
    gram.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->work));
    int count=r->m/n;
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    DataCopy(data,parts[lane*rows],DataCopyParams{static_cast<uint16_t>(count),rows/8,(nn-rows)/8,0});
    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    while(count>1) {
        const int keep=(count+1)/2;
        Add(data,data,data[keep*rows],(count/2)*rows);
        count=keep;
    }
    SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
    DataCopy(gram[lane*rows],data,rows);
}

// G=X^T X, E=I. Each accepted pivot forms one upper row of R and
// performs the same column elimination on X, represented by E X^T.
// E ends up equal to R^-T. It also supplies an inexpensive test for
// amplification of errors in the diagonally scaled Gram matrix.
__aicore__ inline int64_t Factor(const __gm__ RectangularArgs* r)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,80*1024);
    auto g=storage.Get<float>(), e=g[nn], tmp=e[nn], prod=tmp[nn];
    auto coeff=prod[nn], diagonal=coeff[n*8];
    static_assert(4*nn+9*n<=80*256);
    GlobalTensor<float> gram,upper,inverse;
    gram.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->work));
    upper.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->bout));
    inverse.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->t));
    const int m2s=pipe.FetchEventID(HardEvent::MTE2_S);
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2s=pipe.FetchEventID(HardEvent::V_S);
    const int s2v=pipe.FetchEventID(HardEvent::S_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    DataCopy(g,gram,nn);
    Duplicate(e,0.f,nn);
    SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
    SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
    for(int i=0;i<n;++i) {
        diagonal.SetValue(i,g.GetValue(i*(n+1)));
        e.SetValue(i*(n+1),1.f);
    }
    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
    const BinaryRepeatParams outer{1,0,1,8,1,0};
    for(int i=0;i<n;++i) {
        SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
        const float pivot=g.GetValue(i*(n+1)),norm2=diagonal.GetValue(i);
        // Fail closed before sqrt, including for zero/NaN and tiny columns.
        if(!(norm2>1e-26f && norm2<1e20f && pivot>norm2*(1.f/128.f) && pivot<=norm2))
            return kPanelSmallPivot;
        const float inv=1.f/sqrt(pivot);
        SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
        const int pos=i*n;
        Muls(g[pos],g[pos],inv,n);
        if(i) Duplicate(g[pos],0.f,i);
        Muls(e[pos],e[pos],inv,n);
        if(i+1==n) break;
        Brcb(coeff,g[pos],8,{1,8});
        const int rest=n-i-1;
        Mul(tmp,coeff[(i+1)*8],g[pos],uint64_t(n),rest,outer);
        Mul(prod,coeff[(i+1)*8],e[pos],uint64_t(n),rest,outer);
        Sub(g[pos+n],g[pos+n],tmp,rest*n);
        Sub(e[pos+n],e[pos+n],prod,rest*n);
    }
    // ||E diag(||X_j||)||_F^2 is 64 for orthogonal columns. A large
    // inverse also catches dependence spread over many moderate pivots.
    Mul(tmp,e,e,nn);
    Mul(prod,tmp,diagonal,uint64_t(n),n,{1,1,1,8,8,0});
    ReduceSum(prod,prod,prod,nn);
    SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
    const float measure=prod.GetValue(0);
    if(!(measure>=32.f && measure<=256.f)) return kPanelLargeInverse;
    SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
    DataCopy(upper,g,nn);
    if(r->computeU) DataCopy(inverse,e,nn);
    // PublishChoice may immediately reuse the first UB cache line.
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    return kPanelAccepted;
}

// Use the MTE3 queue observed by DeviceBarrier, just like the two
// matrices. DCCI on a scalar store may finish *after* a cross-core flag,
// at which point readers could disagree about the Householder fallback.
__aicore__ inline void PublishChoice(GlobalTensor<int64_t> line,int64_t value)
{
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,64);
    auto data=storage.Get<int64_t>();
    for(int i=0;i<8;++i) data.SetValue(i,value);
    const int s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
    SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
    DataCopy(line,data,8);
}
#endif

// All 60 endpoints follow the same immutable decision. Only AIV0 publishes
// this cache line. No waiter rewrites it, even during Householder fallback.
__aicore__ inline bool Try(const __gm__ RectangularArgs* r)
{
    GlobalTensor<int64_t> line;
    line.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(r->ticks)+40*8);
#ifdef __DAV_C220_CUBE__
    Tiles<false>(r);
#endif
    blocked_jacobi::DeviceBarrier(); // 20 FIX queues -> partial Gram readers
#ifdef __DAV_C220_VEC__
    Combine(r);
#endif
    blocked_jacobi::DeviceBarrier(); // 32 two-row MTE3 writes -> one pivot owner
#ifdef __DAV_C220_VEC__
    if(GetBlockIdx()==0) {
        const int64_t choice=Factor(r);
        PublishChoice(line,choice);
    }
#endif
    blocked_jacobi::DeviceBarrier(); // panel decision, optional R and E -> all endpoints
    DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(line);
    DataSyncBarrier<MemDsbT::DDR>();
    const int64_t choice=*reinterpret_cast<volatile __gm__ int64_t*>(line.GetPhyAddr(0));
    if(choice!=kPanelAccepted) return false;
#ifdef __DAV_C220_CUBE__
    if(r->computeU) Tiles<true>(r);
#endif
    blocked_jacobi::DeviceBarrier(); // Q FIX writes -> completion publication
    return true;
}
} // namespace guarded_panel
