#pragma once
#include "panel_r.hpp"

#ifdef __DAV_C220_VEC__
namespace panel_wy {
using namespace AscendC;
// AIVs 0..31 own two columns of the active panel and two rows of T.
// The first 64*(8+256) floats in W are private to AIV until the end
// of the panel. Each entry is [tau x8, 32 blocks of two dot products
// plus six zeroes]. CUBE has its own W region beyond this prefix.
constexpr int row=256, stride=row+8;
static_assert(64*stride<=kQdwhWVecTotal+kQdwhWGap);
constexpr int ubBytes=176*1024;
// m is an active, 64-aligned height. The dot scratch is 2*max(m,256).
static_assert((5*panel_r::heightLimit+3*8+2*128+2*row+stride+8)*sizeof(float)<=ubBytes);
static_assert(ubBytes<=192*1024 && row<=panel_r::heightLimit);

__aicore__ inline void TakeDots(LocalTensor<float> x,LocalTensor<float> y,
                               LocalTensor<float> v,LocalTensor<float> d,int m)
{
    Mul(d,x,v,m);
    Mul(d[m],y,v,m);
    ReduceSum(d,d,d,m);
    ReduceSum(d[m],d[m],d[m],m);
}

__aicore__ inline void Run(const __gm__ RectangularArgs* r,int height,int start,int yBase,int tBase) {
    const int lane=GetBlockIdx(),p=2*lane,m=height-start,span=m+8;
    GlobalTensor<float> a,reflector,coef,t;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->qrA)+start*height+start);
    reflector.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->y)+yBase);
    coef.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->w));
    t.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->t)+tBase);
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,ubBytes);
    auto x=storage.Get<float>(),y=x[span],v=y[span],dots=v[span];
    // The two R prefixes, two contiguous T rows and two dispersed T
    // rows are disjoint. prior receives one W row and h publishes a pair.
    auto save=dots[2*max(m,row)],out=save[128],w=out[128];
    auto prior=w[2*row],h=prior[stride];
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int m2s=pipe.FetchEventID(HardEvent::MTE2_S);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int v2m2=pipe.FetchEventID(HardEvent::V_MTE2);
    const int s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
    if(lane<32) {
        DataCopy(x,a[p*height],m);
        DataCopy(y,a[(p+1)*height],m);
        Duplicate(out,0.f,128+2*row);
        Duplicate(h,0.f,8);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
    }
    float firstTau=0.f;
    for(int k=0;k<=64;++k) {
        // Keep both UB addresses explicit. Selecting the pivot tensor
        // with ?: lost every odd reflector in the C220 simulator.
        if(k<64 && k==p) {
            firstTau=panel_r::Make(x,save,dots,m,p);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            DataCopy(reflector[p*height],x,m);
            DataCopy(coef[p*stride],x[m],8);
            out.SetValue(p,-firstTau);
            w.SetValue(lane*8,-firstTau);
        } else if(k<64 && k==p+1) {
            const float tau=panel_r::Make(y,save[64],dots,m,p+1);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            DataCopy(reflector[(p+1)*height],y,m);
            DataCopy(coef[(p+1)*stride],y[m],8);
            out.SetValue(64+p+1,-tau);
            w.SetValue(row+lane*8+1,-tau);
        }
        // All 40 lanes publish column k and the dot row of column k-1.
        // Iteration 64 drains the last dot row without making a pivot.
        CrossCoreSetFlag<0x0,PIPE_MTE3>(0);
        CrossCoreWaitFlag(0);
        if(lane>=32) continue;
        const int j=k-1;
        const int len=8*((j>>1)+1);
        const bool consume=j>p+1;
        if(consume) DataCopy(prior,coef[j*stride],len+8);
        if(k<64 && k!=p && k!=p+1) {
            DataCopy(v,reflector[k*height],m);
            if(p>k) DataCopy(v[m],coef[k*stride],8);
        }
        if(consume || (k<64 && k!=p && k!=p+1)) {
            SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
            SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
        }
        if(consume) {
            // Match the original eight-element spacing and reduction
            // order, even when the final row of W is partially filled.
            Mul(dots,prior[8],w,len);
            Mul(dots[row],prior[8],w[row],len);
            ReduceSum(dots,dots,dots,len);
            ReduceSum(dots[row],dots[row],dots[row],len);
            const float tau=prior.GetValue(0);
            const float xj=-tau*dots.GetValue(0),yj=-tau*dots.GetValue(row);
            const int pos=(j/2)*8+(j&1);
            w.SetValue(pos,xj);
            w.SetValue(row+pos,yj);
            out.SetValue(j,xj);
            out.SetValue(64+j,yj);
        }
        if(k==64) break;
        if(k<p) {
            panel_r::Apply(x,y,v,dots,m);
        } else if(k==p) {
            if(firstTau!=0.f) {
                Mul(dots,x,y,m);
                ReduceSum(dots,dots,dots,m);
                Axpy(y,x,-firstTau*dots.GetValue(0),m);
            }
        } else {
            if(k==p+1) {
                Mul(dots,x,y,m);
                ReduceSum(dots,dots,dots,m);
                const float xy=dots.GetValue(0);
                const float firstSecond=-y.GetValue(m)*(-firstTau*xy);
                w.SetValue(lane*8+1,firstSecond);
                out.SetValue(p+1,firstSecond);
                panel_r::Pivot(h,0,xy);
            } else {
                TakeDots(x,y,v,dots,m);
                panel_r::Pivot(h,0,dots.GetValue(0));
                panel_r::Pivot(h,1,dots.GetValue(m));
            }
        }
        // Unused lanes of h remain zero. For k==p+1 this owner's first
        // term is needed by earlier T rows, the second is still zero.
        if(k>=p) {
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            DataCopy(coef[k*stride+8+lane*8],h,8);
        }
        SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
    }
    if(lane<32) {
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
        DataCopy(a[p*height],save,64);
        DataCopy(a[(p+1)*height],save[64],64);
        DataCopy(t[p*64],out,128);
    }
}

// Native batch-one QR uses 64-column panels for both input layouts.
// AIC owns the trailing update, full Q accumulation and thin Q replay.
// Only this vector path changes. The two mode-2 flags are paired per
// AIC, hence both sides of Run need the all-AIV mode-0 rendezvous.
__aicore__ inline void Window(const __gm__ RectangularArgs* r, bool skipQ = false, int limit = 0) {
    const int height=(r->m+63)/64*64;
    const int fullWidth=(r->n+63)/64*64;
    const int width=(limit>0 && limit<fullWidth)?limit:fullWidth;
    const bool wantQ=r->computeU && !skipQ;
    const bool thin=wantQ && (r->reserved & kRectangularNativeQrThin)!=0;
    for(int start=0;start<width;start+=64) {
        CrossCoreWaitFlag(2);
        CrossCoreSetFlag<0x0,PIPE_MTE3>(0);
        CrossCoreWaitFlag(0);
        const int slot=(start/64)&1;
        if(!wantQ && start+64==width) {
            // The preceding AIC update can still use W and the opposite
            // Y slot. With start>=64, 64*(height-start+8) fits in our
            // Y slot. At start==0 there is no previous update and all
            // three Y slots are available. No later kernel reads Y.
            auto scratch=reinterpret_cast<__gm__ float*>(r->y)+slot*64*height;
            panel_r::Last(r,height,start,scratch);
        } else {
            // Full Q consumes alternating Y slots. Thin Q retains all Y
            // until the reverse replay. T is always double-buffered.
            Run(r,height,start,(thin?start:slot*64)*height,slot*16384);
        }
        CrossCoreSetFlag<0x0,PIPE_MTE3>(0);
        CrossCoreWaitFlag(0);
        CrossCoreSetFlag<0x2,PIPE_MTE3>(1);
    }
}
} // namespace panel_wy
#endif
