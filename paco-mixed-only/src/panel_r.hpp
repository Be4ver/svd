#pragma once
// Final R-only Householder panel. The 32 column owners keep two columns
// each in UB for the entire panel. Lanes 32..39 join the same 64 phases.
// qrA is column-major, immutable until its owning lane has loaded both
// columns. Every scratch column stores a reflector followed by eight copies
// of tau, for one aligned GM write per column and one matching read.
// Scratch is dead after the panel. No WY update or Q is needed here.
namespace panel_r {
constexpr int heightLimit=8192;
#ifdef __DAV_C220_VEC__
using namespace AscendC;
constexpr int owners=32, ubBytes=168*1024;
static_assert((5*heightLimit+3*8+128)*sizeof(float)<=ubBytes && ubBytes<=192*1024);
// W allocation has at least 128*m floats, even at the minimum height.
static_assert(64*(128+8)<=128*128);

__aicore__ inline void Pivot(LocalTensor<float> x,int i,float value)
{
    uint64_t mask[2]={uint64_t(1)<<(i&63),0};
    Duplicate(x,value,mask,1,1,8);
}

__aicore__ inline float Make(LocalTensor<float> x,LocalTensor<float> save,
                             LocalTensor<float> dots,int m,int pivot)
{
    // Preserve the first 64 elements for R extraction. The subsequent
    // transpose will only read this prefix, and ExtractNativeR masks the
    // strictly lower triangle. Elements below the pivot are dead in R.
    Copy(save,x,uint64_t(64),1,{1,1,8,8});
    const float x0=x.GetValue(pivot);
    Mul(dots,x,x,m);
    if(pivot) Duplicate(dots,0.f,pivot);
    ReduceSum(dots,dots,dots,m);
    const float norm2=dots.GetValue(0);
    float tau=0.f;
    if(norm2<=1.1754943508222875e-38f || norm2==x0*x0) {
        Duplicate(x,0.f,m);
    } else {
        const float alpha=x0<0 ? -sqrt(norm2) : sqrt(norm2);
        tau=1.f/(norm2+x0*alpha);
        Pivot(save,pivot,-alpha);
        if(pivot) Duplicate(x,0.f,pivot);
        Pivot(x,pivot,x0+alpha);
    }
    Duplicate(x[m],tau,8);
    return tau;
}

__aicore__ inline void Apply(LocalTensor<float> x,LocalTensor<float> y,
                            LocalTensor<float> v,LocalTensor<float> dots,int m)
{
    const float tau=v.GetValue(m);
    if(tau==0.f) return;
    Mul(dots,x,v,m);
    Mul(dots[m],y,v,m);
    ReduceSum(dots,dots,dots,m);
    ReduceSum(dots[m],dots[m],dots[m],m);
    const float dx=-tau*dots.GetValue(0),dy=-tau*dots.GetValue(m);
    Axpy(x,v,dx,m);
    Axpy(y,v,dy,m);
}

__aicore__ inline void Last(const __gm__ RectangularArgs* r,int height,int start,
                            __gm__ float* scratch)
{
    const int lane=GetBlockIdx(),m=height-start,stride=m+8;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,ubBytes);
    auto x=storage.Get<float>(), y=x[stride], v=y[stride];
    auto dots=v[stride],save=dots[2*m];
    GlobalTensor<float> cols,broadcast;
    cols.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->qrA)+start*(height+1));
    broadcast.SetGlobalBuffer(scratch);
    const int v2m2=pipe.FetchEventID(HardEvent::V_MTE2);
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int m2s=pipe.FetchEventID(HardEvent::MTE2_S);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    if(lane<owners) {
        DataCopy(x,cols[lane*2*height],m);
        DataCopy(y,cols[(lane*2+1)*height],m);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
    }
    for(int k=0;k<owners;++k) {
        float tau=0.f;
        if(k==lane) {
            tau=Make(x,save,dots,m,2*k);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            if(k+1<owners) DataCopy(broadcast[k*2*stride],x,stride);
        }
        // All 40 AIVs join the release for column 2*k. While its owner
        // constructs the second reflector, later owners apply the first.
        CrossCoreSetFlag<0x0,PIPE_MTE3>(0);
        CrossCoreWaitFlag(0);
        if(k==lane) {
            if(tau!=0.f) {
                Mul(dots,y,x,m);
                ReduceSum(dots,dots,dots,m);
                Axpy(y,x,-tau*dots.GetValue(0),m);
            }
            Make(y,save[64],dots,m,2*k+1);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            if(k+1<owners) DataCopy(broadcast[(k*2+1)*stride],y,stride);
        } else if(k<lane && lane<owners) {
            DataCopy(v,broadcast[k*2*stride],stride);
            SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
            SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
            Apply(x,y,v,dots,m);
            SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
        }
        // All 40 AIVs now release column 2*k+1. Slots are write-once
        // until the 60-endpoint panel-complete barrier in mp_panel_qr.
        CrossCoreSetFlag<0x0,PIPE_MTE3>(0);
        CrossCoreWaitFlag(0);
        if(k<lane && lane<owners) {
            DataCopy(v,broadcast[(k*2+1)*stride],stride);
            SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
            SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
            Apply(x,y,v,dots,m);
            SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
        }
    }
    if(lane<owners) {
        DataCopy(cols[lane*2*height],save,64);
        DataCopy(cols[(lane*2+1)*height],save[64],64);
    }
}
__aicore__ inline void Run(const __gm__ RectangularArgs* r)
{
    Last(r,r->m,0,reinterpret_cast<__gm__ float*>(r->w));
}
#endif
} // namespace panel_r
