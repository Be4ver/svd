#include "../../svd_device_input.hpp"
#include "kernel_operator.h"
#include "contract.hpp"
#include "cube_product.hpp"

using namespace AscendC;
namespace cgesvdj {
using Plan = const __gm__ Args*;
constexpr int C = 1024;
constexpr int64_t kTimerHz = 50000000;

template<class T> __aicore__ inline GlobalTensor<T> Global(uint64_t address) {
    GlobalTensor<T> x;
    x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
    return x;
}
template<class T> __aicore__ inline void Clean(GlobalTensor<T> x, int offset=0) {
    DataSyncBarrier<MemDsbT::DDR>();
    DataCacheCleanAndInvalid<T, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(x[offset]);
    DataSyncBarrier<MemDsbT::DDR>();
}
__aicore__ inline int64_t Read(GlobalTensor<int64_t> x,int offset) {
    Clean(x,offset);
    return *reinterpret_cast<volatile __gm__ int64_t*>(x[offset].GetPhyAddr(0));
}
// Pair-mailbox polling is on the critical path of the asynchronous blocked
// schedule.  A full Read() on every spin performs a DDR barrier and cache
// invalidation, which is much more expensive than the volatile GM load itself.
// Keep the same visibility operation, but amortize it over a short polling
// window.  The producer still publishes with Write(), so no ordering contract
// changes here.
template<int bits=0>
__aicore__ inline int WaitEpoch(GlobalTensor<int64_t> x,int offset,int64_t epoch) {
    int spins=0;
    for(;;++spins) {
        if((spins&31)==0) Clean(x,offset);
        const auto word=*reinterpret_cast<volatile __gm__ int64_t*>(x[offset].GetPhyAddr(0));
        if((word>>bits)==epoch) return int(word&((1<<bits)-1));
    }
}
__aicore__ inline void Write(GlobalTensor<int64_t> x,int offset,int64_t value) {
    x.SetValue(offset,value);
    Clean(x,offset);
}
// All launched AIVs, including lanes with no assigned columns, arrive once.
// This orders MTE3 writes of a round before the next matching's MTE2 reads.
__aicore__ inline void VectorBarrier() {
#ifdef __DAV_C220_VEC__
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0x0, PIPE_MTE3>(0);
    CrossCoreWaitFlag(0);
#endif
}
// Copied from paco-mixed-only/src/fused_common.hpp. Every resident AIC and
// AIV joins this phase, including zero-work endpoints. Flags 0..3 reserved.
__aicore__ inline void MixedBarrier() {
    PipeBarrier<PIPE_ALL>();
#ifdef __DAV_C220_VEC__
    CrossCoreSetFlag<0x0, PIPE_MTE3>(0);
    CrossCoreWaitFlag(0);
    CrossCoreSetFlag<0x2, PIPE_MTE3>(2);
    CrossCoreWaitFlag(3);
#else
    CrossCoreWaitFlag(2);
    CrossCoreSetFlag<0x0, PIPE_FIX>(1);
    CrossCoreWaitFlag(1);
    CrossCoreSetFlag<0x2, PIPE_FIX>(3);
#endif
}

// Reuse the product workspace after the final output permutation.
__aicore__ inline bool CanCompleteByQr(Plan p) {
    return QrCompletionEnabled(p->block,p->basisSteps,p->cores,p->refresh,p->reserved2);
}

#ifdef __DAV_C220_VEC__
class VectorSolver {
    Plan p;
    TPipe pipe;
    TBuf<TPosition::VECCALC> work, candidate, previous;
    LocalTensor<float> z, cr, ci, vr, vi;
    GlobalTensor<float> a,b,v,product,uout,vout,norms,sigma;
    GlobalTensor<int32_t> order;
    GlobalTensor<int64_t> lanes,status,trace;
    int lane,workers;
    int64_t compute=0,waiting=0,tasks=0,mte=0;

    __aicore__ inline float Sum(LocalTensor<float> x,int n) {
        ReduceSum(z[11*C],x,z[10*C],n);
        PipeBarrier<PIPE_V>();
        return z.GetValue(11*C);
    }
    __aicore__ inline void AddKahan(float x,float& sum,float& error) {
        const float y=x-error, t=sum+y;
        error=(t-sum)-y;
        sum=t;
    }
    __aicore__ inline void Load(GlobalTensor<float> x,int first,int second,int stride,int offset,int n) {
        const int64_t start=GetSystemCycle();
        DataCopy(z,x[first*stride+offset],n);
        DataCopy(z[C],x[p->kp*stride+first*stride+offset],n);
        DataCopy(z[2*C],x[second*stride+offset],n);
        DataCopy(z[3*C],x[p->kp*stride+second*stride+offset],n);
        PipeBarrier<PIPE_ALL>();
        mte+=GetSystemCycle()-start;
    }
    // Final norms need just one column. Keep the same reduction tree and
    // compensated tile sum as Gram(), using 4096-element chunks in candidate UB.
    __aicore__ inline float ColumnNorm(int col) {
        constexpr int chunk=4096;
        float sum=0, error=0;
        const int base=col*p->hp, plane=p->kp*p->hp;
        for(int off=0;off<p->hp;off+=chunk) {
            const int n=min(chunk,p->hp-off);
            DataCopy(cr,b[base+off],n);
            DataCopy(ci,b[plane+base+off],n);
            PipeBarrier<PIPE_ALL>();
            Mul(cr[chunk],cr,cr,n);
            Mul(ci[chunk],ci,ci,n);
            PipeBarrier<PIPE_V>();
            Add(cr[chunk],cr[chunk],ci[chunk],n);
            PipeBarrier<PIPE_V>();
            ReduceSum(z[11*C],cr[chunk],z[8*C],n);
            PipeBarrier<PIPE_ALL>();
            AddKahan(z.GetValue(11*C),sum,error);
        }
        return sqrt(max(0.f,sum));
    }
    __aicore__ inline void Gram(int first,int second,float& alpha,float& beta,float& gr,float& gi) {
        alpha=beta=gr=gi=0;
        float ea=0,eb=0,er=0,ei=0;
        for(int off=0;off<p->hp;off+=C) {
            const int n=min(C,p->hp-off);
            Load(b,first,second,p->hp,off,n);
            Mul(z[4*C],z,z,n); MulAddDst(z[4*C],z[C],z[C],n);
            AddKahan(Sum(z[4*C],n),alpha,ea);
            Mul(z[4*C],z[2*C],z[2*C],n); MulAddDst(z[4*C],z[3*C],z[3*C],n);
            AddKahan(Sum(z[4*C],n),beta,eb);
            Mul(z[4*C],z,z[2*C],n); MulAddDst(z[4*C],z[C],z[3*C],n);
            AddKahan(Sum(z[4*C],n),gr,er);
            Mul(z[4*C],z,z[3*C],n); Mul(z[5*C],z[C],z[2*C],n);
            Sub(z[4*C],z[4*C],z[5*C],n);
            AddKahan(Sum(z[4*C],n),gi,ei);
        }
    }
    __aicore__ inline void Rotate(GlobalTensor<float> x,int first,int second,int stride,
                                  float c,float sr,float si) {
        for(int off=0;off<stride;off+=C) {
            const int n=min(C,stride-off);
            Load(x,first,second,stride,off,n);
            // J = [[c,s],[-conj(s),c]], s = c*t*gamma/abs(gamma).
            // Independent destinations allow four cosine products and
            // two groups of four signed AXPYs. Preserve all four sources.
            Muls(z[4*C],z,c,n);
            Muls(z[5*C],z[C],c,n);
            Muls(z[6*C],z[2*C],c,n);
            Muls(z[7*C],z[3*C],c,n);
            Axpy(z[4*C],z[2*C],-sr,n); Axpy(z[5*C],z[3*C],-sr,n);
            Axpy(z[6*C],z,sr,n);        Axpy(z[7*C],z[C],sr,n);
            Axpy(z[4*C],z[3*C],-si,n); Axpy(z[5*C],z[2*C],si,n);
            Axpy(z[6*C],z[C],-si,n);   Axpy(z[7*C],z,si,n);
            PipeBarrier<PIPE_ALL>();
            const int64_t start=GetSystemCycle();
            DataCopy(x[first*stride+off],z[4*C],n);
            DataCopy(x[p->kp*stride+first*stride+off],z[5*C],n);
            DataCopy(x[second*stride+off],z[6*C],n);
            DataCopy(x[p->kp*stride+second*stride+off],z[7*C],n);
            PipeBarrier<PIPE_ALL>();
            mte+=GetSystemCycle()-start;
        }
    }
    __aicore__ inline void NormalizeColumns() {
        // Apply the same positive scaling to B and V to preserve B=A*V.
        // This corrects FP32 norm drift without changing column directions.
        const int64_t start=GetSystemCycle();
        for(int col=lane;col<p->k;col+=workers) {
            float norm=0,error=0;
            for(int off=0;off<p->kp;off+=C) {
                const int n=min(C,p->kp-off);
                DataCopy(z,v[col*p->kp+off],n);
                DataCopy(z[C],v[p->kp*p->kp+col*p->kp+off],n);
                PipeBarrier<PIPE_ALL>();
                Mul(z[4*C],z,z,n); MulAddDst(z[4*C],z[C],z[C],n);
                AddKahan(Sum(z[4*C],n),norm,error);
            }
            float factor=1.f/sqrt(norm);
            factor*=1.5f-0.5f*norm*factor*factor;
            for(int which=0;which<2;++which) {
                auto x=which?v:b; const int stride=which?p->kp:p->hp;
                for(int off=0;off<stride;off+=C) {
                    const int n=min(C,stride-off);
                    DataCopy(z,x[col*stride+off],n);
                    DataCopy(z[C],x[p->kp*stride+col*stride+off],n);
                    PipeBarrier<PIPE_ALL>();
                    Muls(z,z,factor,n); Muls(z[C],z[C],factor,n);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(x[col*stride+off],z,n);
                    DataCopy(x[p->kp*stride+col*stride+off],z[C],n);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        // Normalization transfer/compute time has its own scope and is
        // included in ComputeTicks, outside the pair-only MteTicks scope.
        compute+=GetSystemCycle()-start;
        WaitRound();
    }
    __aicore__ inline void WaitRound() {
        const int64_t t=GetSystemCycle();
        VectorBarrier();
        waiting+=GetSystemCycle()-t;
    }
    __aicore__ inline void SetPhase(int phase) {
        if(lane==0) Write(status,PhaseId,phase);
    }
public:
    __aicore__ inline VectorSolver(Plan plan):p(plan) {
        lane=GetBlockIdx(); workers=2*p->cores;
        pipe.InitBuffer(work,12*C*sizeof(float));
        pipe.InitBuffer(candidate,2*kMaxDimension*sizeof(float));
        // 176 KiB total. A full complex basis column remains in UB
        // throughout both its inner product and its projection update.
        pipe.InitBuffer(previous,2*kMaxDimension*sizeof(float));
        vr=previous.Get<float>(); vi=vr[kMaxDimension];
        z=work.Get<float>(); cr=candidate.Get<float>(); ci=cr[kMaxDimension];
        a=Global<float>(p->a); b=Global<float>(p->b); v=Global<float>(p->v);
        product=Global<float>(p->product); uout=Global<float>(p->uout); vout=Global<float>(p->vout);
        norms=Global<float>(p->norms); sigma=Global<float>(p->sigma); order=Global<int32_t>(p->order);
        lanes=Global<int64_t>(p->lanes); status=Global<int64_t>(p->status); trace=Global<int64_t>(p->trace);
    }
__aicore__ inline float FloorRatio(Plan p) {
    const float weakSq=(p->block==32 && p->refresh && p->kp>=512)
        ? (p->weakRelative*p->weakRelative) : 0.f;
    return max(1.e-14f,weakSq);
}
__aicore__ inline void PublishFloor(float localPeak) {
        norms.SetValue(lane*16,localPeak);
        Clean(norms,lane*16);
        WaitRound();
        if(lane==0) {
            float peak=localPeak;
            for(int i=1;i<workers;++i) {
                Clean(norms,i*16);
                peak=max(peak,norms.GetValue(i*16));
            }
            const float updated=max(p->floorSquared,peak*FloorRatio(p));
            if(updated>p->floorSquared) {
                const_cast<__gm__ Args*>(p)->floorSquared=updated;
                Clean(Global<int32_t>(reinterpret_cast<uint64_t>(p)),48);
            }
        }
        WaitRound();
        Clean(Global<int32_t>(reinterpret_cast<uint64_t>(p)),48);
    }
    __aicore__ inline void InitializeMatrix(int qrStride=0) {
        SetPhase(Initialize);
        constexpr int chunk=8192;
        float localPeak=0.f;
        const int hp=p->hp, kp=p->kp, hk=hp*kp, kk=kp*kp;
        if(!qrStride) {
            const int total=2*hk;
            for(int off=lane*chunk;off<total;off+=workers*chunk) {
                const int n=min(chunk,total-off);
                DataCopy(cr,a[off],n);
                PipeBarrier<PIPE_ALL>();
                DataCopy(b[off],cr,n);
                PipeBarrier<PIPE_ALL>();
            }
        } else {
            for(int j=lane;j<kp;j+=workers) {
                float energy=0.f,err=0.f;
                for(int off=0;off<hp;off+=C) {
                    const int n=min(C,hp-off);
                    Duplicate(z,0.f,n); Duplicate(z[C],0.f,n);
                    PipeBarrier<PIPE_ALL>();
                    if(j<p->k && off<=j) {
                        const int count=min(n,j+1-off);
                        DataCopyExtParams cp{1,uint32_t(count*4),0,0,0};
                        DataCopyPadExtParams<float> pad{true,0,uint8_t((8-count%8)%8),0.f};
                        DataCopyPad(z,a[j*qrStride+off],cp,pad);
                        DataCopyPad(z[C],a[(kp+j)*qrStride+off],cp,pad);
                    }
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(b[j*hp+off],z,n);
                    DataCopy(b[hk+j*hp+off],z[C],n);
                    if(j<p->k && off<=j) {
                        Mul(z[4*C],z,z,n); MulAddDst(z[4*C],z[C],z[C],n);
                        AddKahan(Sum(z[4*C],n),energy,err);
                    }
                    PipeBarrier<PIPE_ALL>();
                }
                if(j<p->k) localPeak=max(localPeak,energy);
            }
        }
        // Initialize V = diag(I_k, 0) cleanly with a resident zero tile in ci.
        Duplicate(ci,0.f,chunk);
        Duplicate(cr,0.f,chunk);
        PipeBarrier<PIPE_ALL>();
        for(int j=lane;j<kp;j+=workers) {
            for(int off=0;off<kp;off+=chunk) {
                const int n=min(chunk,kp-off);
                DataCopy(v[kk+j*kp+off],ci,n);
                if(j<p->k && j>=off && j<off+n) {
                    cr.SetValue(j-off,1.f);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(v[j*kp+off],cr,n);
                    PipeBarrier<PIPE_ALL>();
                    cr.SetValue(j-off,0.f);
                    PipeBarrier<PIPE_ALL>();
                } else {
                    DataCopy(v[j*kp+off],ci,n);
                }
            }
        }
        PipeBarrier<PIPE_MTE3>();
        WaitRound();
        if(qrStride) PublishFloor(localPeak);
    }
    __aicore__ inline void Diagonalize(int limit,int prior,bool final) {
        SetPhase(Jacobi);
        // Refresh consumes V even when the user requested no short factor.
        // Only the final pass may omit V and its paired norm correction.
        const bool needV=!final || !(p->reserved2&kNoShort);
        const int even=p->k+(p->k&1);
        // The final iteration only checks convergence. maxSweeps is the
        // maximum number of applying sweeps, with no off-by-one rotation.
        for(int sweep=0;sweep<=limit;++sweep) {
            int active=0;
            for(int round=0;round<even-1;++round) {
                const int64_t begin=GetSystemCycle();
                for(int pair=lane;pair<even/2;pair+=workers) {
                    const int first=pair==0?even-1:(round+pair)%(even-1);
                    const int second=pair==0?round:(round+even-1-pair)%(even-1);
                    if(first>=p->k || second>=p->k) continue;
                    float alpha,beta,gr,gi;
                    Gram(first,second,alpha,beta,gr,gi);
                    ++tasks;
                    if(alpha<=p->floorSquared || beta<=p->floorSquared) continue;
                    // The same binary scale as in ComplexBlockVector keeps
                    // near-floor components normal during the squared test.
                    constexpr float boost=0x1p16f;
                    const float re=gr*boost,im=gi*boost,cut=p->tolerance*boost;
                    const float mag2=re*re+im*im;
                    if(mag2<=(cut*cut)*(alpha*beta)) continue;
                    ++active;
                    if(sweep==limit) continue;
                    const float delta=(beta-alpha)*(0.5f*boost);
                    const float factor=(delta<0?-1.f:1.f)/(abs(delta)+sqrt(delta*delta+mag2));
                    const float tr=factor*re,ti=factor*im;
                    const float length=1.f+tr*tr+ti*ti;
                    float c=1.f/sqrt(length);
                    c*=1.5f-0.5f*length*c*c;
                    Rotate(b,first,second,p->hp,c,c*tr,c*ti);
                    if(needV) Rotate(v,first,second,p->kp,c,c*tr,c*ti);
                }
                compute+=GetSystemCycle()-begin;
                WaitRound();
            }
            Write(lanes,lane*8,active);
            WaitRound();
            if(lane==0) {
                int total=0;
                for(int i=0;i<workers;++i) total+=Read(lanes,i*8);
                status.SetValue(Sweeps,prior+sweep+(total && sweep<limit?1:0));
                status.SetValue(Converged,total==0?1:0);
                Clean(status);
            }
            WaitRound();
            if(Read(status,Converged)) break;
            if(needV && sweep<limit) NormalizeColumns();
        }
        Write(trace,lane*8+ComputeTicks,compute);
        Write(trace,lane*8+WaitTicks,waiting);
        Write(trace,lane*8+Tasks,tasks);
        Write(trace,lane*8+MteTicks,mte);
        Write(trace,lane*8+ArithmeticTicks,max(int64_t(0),compute-mte));
    }
    // Floor scan of B after fused ComplexProjectCube wrote B directly.
    __aicore__ inline void ScanRefreshFloor() {
        constexpr int chunk=4096;
        const int hp=p->hp, size=hp*p->kp;
        float localPeak=0.f;
        for(int col=lane;col<p->k;col+=workers) {
            float energy=0.f, err=0.f;
            const int base=col*hp;
            for(int off=0;off<hp;off+=chunk) {
                const int n=min(chunk,hp-off);
                DataCopy(cr,b[base+off],n);
                DataCopy(ci,b[size+base+off],n);
                PipeBarrier<PIPE_ALL>();
                Mul(cr[chunk],cr,cr,n);
                Mul(ci[chunk],ci,ci,n);
                PipeBarrier<PIPE_V>();
                Add(cr[chunk],cr[chunk],ci[chunk],n);
                PipeBarrier<PIPE_V>();
                ReduceSum(z[11*C],cr[chunk],z[8*C],n);
                PipeBarrier<PIPE_ALL>();
                AddKahan(z.GetValue(11*C),energy,err);
            }
            localPeak=max(localPeak,energy);
        }
        WaitRound();
        PublishFloor(localPeak);
    }
    template<bool seed=false> __aicore__ inline void NormsAndSort() {
        if constexpr(seed) {
            // product has four disjoint planes until the first QR. Preserve B/V.
            b=product;
            uout=product[2*p->hp*p->kp];
        } else SetPhase(Output);
        for(int j=lane;j<p->k;j+=workers) {
            norms.SetValue(j*16,ColumnNorm(j));
            Clean(norms,j*16);
        }
        WaitRound();
        if(lane==0) {
            auto ix=ci.ReinterpretCast<int32_t>();
            for(int j=0;j<p->k;++j) {
                Clean(norms,j*16);
                cr.SetValue(j,norms.GetValue(j*16)); ix.SetValue(j,j);
            }
            // Shell sort, ordered by (-norm, original index) even on equal norms.
            for(int gap=p->k/2;gap>0;gap/=2) {
                for(int j=gap;j<p->k;++j) {
                    const float s=cr.GetValue(j); const int index=ix.GetValue(j);
                    int q=j;
                    while(q>=gap) {
                        const float prev=cr.GetValue(q-gap); const int id=ix.GetValue(q-gap);
                        if(prev>s || (prev==s && id<index)) break;
                        cr.SetValue(q,prev); ix.SetValue(q,id); q-=gap;
                    }
                    cr.SetValue(q,s); ix.SetValue(q,index);
                }
            }
            for(int j=0;j<p->k;++j) { sigma.SetValue(j,cr.GetValue(j)); order.SetValue(j,ix.GetValue(j)); }
            for(int j=0;j<p->kp;j+=16) { Clean(sigma,j); Clean(order,j); }
        }
        WaitRound();
        // Load order and sigma once into previous (vr, vi) via MTE2 instead of per-column Clean().
        auto ordUb=vr.ReinterpretCast<int32_t>();
        auto sigUb=vi;
        DataCopy(ordUb,order,p->kp);
        DataCopy(sigUb,sigma,p->kp);
        PipeBarrier<PIPE_ALL>();
        constexpr int chunk=8192;
        const int hp=p->hp, kp=p->kp, hk=hp*kp, kk=kp*kp;
        for(int j=lane;j<(seed?kp:p->k);j+=workers) {
            const int from=j<p->k?ordUb.GetValue(j):j;
            const float s=j<p->k?sigUb.GetValue(j):0.f;
            const float inv=s>0?1.f/s:0.f;
            if(seed || !(p->reserved2&kNoLong)) {
                for(int off=0;off<hp;off+=chunk) {
                    const int n=min(chunk,hp-off);
                    DataCopy(cr,b[from*hp+off],n);
                    DataCopy(ci,b[hk+from*hp+off],n);
                    PipeBarrier<PIPE_ALL>();
                    Muls(cr,cr,inv,n); Muls(ci,ci,inv,n);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(uout[j*hp+off],cr,n);
                    DataCopy(uout[hk+j*hp+off],ci,n);
                    PipeBarrier<PIPE_ALL>();
                }
            }
            if constexpr(seed) continue;
            if(p->reserved2&kNoShort) continue;
            for(int off=0;off<kp;off+=chunk) {
                const int n=min(chunk,kp-off);
                DataCopy(cr,v[from*kp+off],n);
                DataCopy(ci,v[kk+from*kp+off],n);
                PipeBarrier<PIPE_ALL>();
                DataCopy(vout[j*kp+off],cr,n);
                DataCopy(vout[kk+j*kp+off],ci,n);
                PipeBarrier<PIPE_ALL>();
            }
        }
        WaitRound();
    }
    __aicore__ inline float CandidateNorm() {
        const int h=p->hp;
        Mul(z,cr,cr,h); MulAddDst(z,ci,ci,h);
        ReduceSum(z[11*C],z,z[8*C],h);
        PipeBarrier<PIPE_ALL>();
        return sqrt(max(0.f,z.GetValue(11*C)));
    }
    // Parallel across all active AIVs. Each lane accumulates diag(U U^H)
    // on its disjoint 8-aligned row slice [r0, r0+rlen).
    __aicore__ inline int LeastCoveredRow(int col,int r0,int rlen) {
        const int h=p->hp,area=p->kp*h;
        float localWeight=1e30f;
        int localBest=0;
        if(rlen>0) {
            Duplicate(cr,0.f,rlen);
            PipeBarrier<PIPE_ALL>();
            for(int prev=0;prev<col;++prev) {
                DataCopy(vr,uout[prev*h+r0],rlen);
                DataCopy(vi,uout[area+prev*h+r0],rlen);
                PipeBarrier<PIPE_ALL>();
                MulAddDst(cr,vr,vr,rlen);
                MulAddDst(cr,vi,vi,rlen);
                PipeBarrier<PIPE_ALL>();
            }
            const int end=min(r0+rlen,int(p->h));
            for(int i=r0;i<end && localWeight>0.f;++i) {
                const float value=cr.GetValue(i-r0);
                if(value<localWeight) { localWeight=value; localBest=i; }
            }
        }
        norms.SetValue(lane*16,localWeight);
        Clean(norms,lane*16);
        Write(lanes,lane*8,localBest);
        WaitRound();
        if(lane==0) {
            int best=localBest;
            float weight=localWeight;
            for(int i=1;i<workers && weight>0.f;++i) {
                Clean(norms,i*16);
                const float value=norms.GetValue(i*16);
                const int idx=int(Read(lanes,i*8));
                if(value<weight) { weight=value; best=idx; }
            }
            Write(lanes,0,best);
        }
        WaitRound();
        return int(Read(lanes,0));
    }
    // Two-pass Classical Gram-Schmidt (CGS2) parallelized across all AIVs:
    // dot products are column-partitioned (disjoint 64-byte blocks in norms),
    // updates are row-partitioned on [r0, r0+rlen).
    __aicore__ inline void Orthogonalize(int col,int target,int r0,int rlen) {
        if(col<=0) return;
        const int h=p->hp,area=p->kp*h;
        const int colBlocks=(col+15)/16;
        const int p0=(colBlocks*lane/workers)*16;
        const int p1=min(col,(colBlocks*(lane+1)/workers)*16);
        for(int pass=0;pass<2;++pass) {
            for(int chunk=p0;chunk<p1;chunk+=512) {
                const int cnt=min(512,p1-chunk);
                const int pad=(cnt+15)/16*16;
                Duplicate(z[9*C],0.f,pad);
                Duplicate(z[9*C+512],0.f,pad);
                PipeBarrier<PIPE_ALL>();
                for(int t=0;t<cnt;++t) {
                    const int prev=chunk+t;
                    DataCopy(vr,uout[prev*h],h);
                    DataCopy(vi,uout[area+prev*h],h);
                    PipeBarrier<PIPE_ALL>();
                    Mul(z,vr,cr,h); MulAddDst(z,vi,ci,h);
                    ReduceSum(z[11*C],z,z[8*C],h);
                    Mul(z,vi,cr,h); Muls(z,z,-1.f,h); MulAddDst(z,vr,ci,h);
                    ReduceSum(z[11*C+8],z,z[8*C],h);
                    PipeBarrier<PIPE_ALL>();
                    z.SetValue(9*C+t,z.GetValue(11*C));
                    z.SetValue(9*C+512+t,z.GetValue(11*C+8));
                }
                PipeBarrier<PIPE_ALL>();
                DataCopy(norms[chunk],z[9*C],pad);
                DataCopy(norms[p->kp+chunk],z[9*C+512],pad);
                PipeBarrier<PIPE_ALL>();
            }
            WaitRound(); // All dot products committed to norms[0..kp-1] and norms[kp..2*kp-1].
            if(rlen>0) {
                for(int base=0;base<col;base+=512) {
                    const int cnt=min(512,col-base);
                    const int pad=(cnt+15)/16*16;
                    DataCopy(z[9*C],norms[base],pad);
                    DataCopy(z[9*C+512],norms[p->kp+base],pad);
                    PipeBarrier<PIPE_ALL>();
                    for(int t=0;t<cnt;++t) {
                        const int prev=base+t;
                        const float gr=z.GetValue(9*C+t),gi=z.GetValue(9*C+512+t);
                        DataCopy(vr,uout[prev*h+r0],rlen);
                        DataCopy(vi,uout[area+prev*h+r0],rlen);
                        PipeBarrier<PIPE_ALL>();
                        Axpy(cr[r0],vr,-gr,rlen); Axpy(ci[r0],vi,-gr,rlen);
                        Axpy(cr[r0],vi,gi,rlen); Axpy(ci[r0],vr,-gi,rlen);
                        PipeBarrier<PIPE_ALL>();
                    }
                }
                DataCopy(uout[target*h+r0],cr[r0],rlen);
                DataCopy(uout[area+target*h+r0],ci[r0],rlen);
                PipeBarrier<PIPE_ALL>();
            }
            WaitRound(); // Updated candidate visible across all lanes.
            DataCopy(cr,uout[target*h],h);
            DataCopy(ci,uout[area+target*h],h);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void CompleteWeak() {
        const int64_t start=GetSystemCycle();
        const int hp=p->hp,area=p->kp*hp;
        if(lane==0) {
            Clean(sigma); const float largest=sigma.GetValue(0);
            // Sorted spectrum. Locate the weak suffix with logarithmic
            // cache-line reads instead of invalidating each scalar entry.
            int first=(p->reserved2&kNoLong)?p->k:0,last=p->k;
            while(first<last) {
                const int mid=(first+last)/2;
                Clean(sigma,mid);
                if(sigma.GetValue(mid)>largest*p->weakRelative) first=mid+1;
                else last=mid;
            }
            const int weak=p->k-first;
            const bool byQr=CanCompleteByQr(p) && QrCompletionCount(weak,p->k,hp);
            Write(status,WeakColumns,weak);
            lanes.SetValue(0,first);
            lanes.SetValue(1,byQr?1:0);
            lanes.SetValue(2,largest>0.f?1:0);
            Clean(lanes,0);
            if(!byQr && first>=p->k) SetPhase(Complete);
        }
        WaitRound();
        Clean(lanes,0);
        const int first=int(lanes.GetValue(0));
        const bool byQr=lanes.GetValue(1)!=0;
        const bool nonzero=lanes.GetValue(2)!=0;
        if(!byQr && first<p->k) {
            const int blocks=hp/8;
            const int r0=(blocks*lane/workers)*8;
            const int r1=(blocks*(lane+1)/workers)*8;
            const int rlen=r1-r0;
            // For an orthonormal prefix of j<h columns, some coordinate
            // has complement norm >=sqrt((h-j)/h)>=1/sqrt(h).
            const float minimum=0.5f/sqrt(float(p->h));
            for(int j=first;j<p->k;++j) {
                float norm=0.f;
                for(int attempt=0;attempt<=p->h;++attempt) {
                    const int index=attempt==1?LeastCoveredRow(j,r0,rlen):
                        (j+(attempt>1?attempt-1:0))%p->h;
                    Duplicate(cr,0.f,hp); Duplicate(ci,0.f,hp);
                    PipeBarrier<PIPE_ALL>();
                    cr.SetValue(index,1.f);
                    PipeBarrier<PIPE_ALL>();
                    if(nonzero) Orthogonalize(j,j,r0,rlen);
                    norm=CandidateNorm();
                    if(norm>minimum) break;
                }
                if(norm<=minimum) {
                    if(lane==0) Write(status,Error,1);
                    break;
                }
                if(rlen>0) {
                    Muls(cr[r0],cr[r0],1.f/norm,rlen);
                    Muls(ci[r0],ci[r0],1.f/norm,rlen);
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(uout[j*hp+r0],cr[r0],rlen);
                    DataCopy(uout[area+j*hp+r0],ci[r0],rlen);
                    PipeBarrier<PIPE_ALL>();
                }
                WaitRound();
            }
            if(lane==0) SetPhase(Complete);
            WaitRound();
        }
        Write(trace,lane*8+FinalizeTicks,GetSystemCycle()-start);
    }
};
#endif

// TQue double-buffered AIV negation of V_i -> vout[0..kk-1] before RefreshComplex.
#ifdef __DAV_C220_VEC__
__aicore__ inline void NegateImagV(Plan p) {
    constexpr int chunk=8192;
    TPipe pipe;
    TQue<QuePosition::VECIN,2> qIn;
    TQue<QuePosition::VECOUT,2> qOut;
    pipe.InitBuffer(qIn,2,chunk*sizeof(float));
    pipe.InitBuffer(qOut,2,chunk*sizeof(float));
    const int64_t kk=int64_t(p->kp)*p->kp;
    auto src=Global<float>(p->v)[kk];
    auto dst=Global<float>(p->vout);
    for(int64_t off=int64_t(GetBlockIdx())*chunk;off<kk;off+=int64_t(2*p->cores)*chunk) {
        const int n=int((kk-off)<chunk?(kk-off):chunk);
        auto x=qIn.AllocTensor<float>();
        DataCopy(x,src[off],n);
        qIn.EnQue(x);
        x=qIn.DeQue<float>();
        auto y=qOut.AllocTensor<float>();
        Muls(y,x,-1.f,n);
        qIn.FreeTensor(x);
        qOut.EnQue(y);
        y=qOut.DeQue<float>();
        DataCopy(dst[off],y,n);
        qOut.FreeTensor(y);
    }
    PipeBarrier<PIPE_ALL>();
}
#endif

// Fused complex refresh B = V * acube directly into p->b (no 4-plane staging).
__aicore__ inline void RefreshComplex(Plan p) {
#ifdef __DAV_C220_VEC__
    NegateImagV(p);
#endif
    MixedBarrier(); // NEG_VI_READY publishes -V_i in vout[0..kk-1].
#ifdef __DAV_C220_CUBE__
    const int64_t start=GetSystemCycle();
    TPipe pipe;
    const int h=p->hp, k=p->kp;
    const int64_t hk=int64_t(h)*k, kk=int64_t(k)*k;
    ProjectRowsComplex(pipe,
        reinterpret_cast<GM_ADDR>(p->v),
        reinterpret_cast<GM_ADDR>(p->v+kk*4),
        reinterpret_cast<GM_ADDR>(p->vout),
        reinterpret_cast<GM_ADDR>(p->acube),
        reinterpret_cast<GM_ADDR>(p->acube+hk*4),
        reinterpret_cast<GM_ADDR>(p->b),
        reinterpret_cast<GM_ADDR>(p->b+hk*4),
        k,h,k);
    auto trace=Global<int64_t>(p->trace);
    const int off=(2*p->cores+GetBlockIdx())*8;
    const int64_t prior=Read(trace,off+RefreshTicks);
    Write(trace,off+RefreshTicks,prior+GetSystemCycle()-start);
#endif
}
} // namespace cgesvdj

__aicore__ inline void SolveOriginal(cgesvdj::Plan p) {
    using namespace cgesvdj;
#ifdef __DAV_C220_VEC__
    VectorSolver solver(p);
    solver.InitializeMatrix();
    solver.Diagonalize(p->refresh?min(2,int(p->maxSweeps)):int(p->maxSweeps),0,!p->refresh);
#endif
    MixedBarrier(); // JACOBI_DONE publishes B and V to all engines.
    if(p->refresh) {
#ifdef __DAV_C220_VEC__
        if(GetBlockIdx()==0) Write(Global<int64_t>(p->status),PhaseId,CubeRefresh);
#endif
        RefreshComplex(p);
        MixedBarrier(); // REFRESH_DONE publishes B directly to AIV.
#ifdef __DAV_C220_VEC__
        solver.ScanRefreshFloor();
        const int prior=Read(Global<int64_t>(p->status),Sweeps);
        solver.Diagonalize(p->maxSweeps-prior,prior,true);
#endif
    }
#ifdef __DAV_C220_VEC__
    solver.NormsAndSort();
    solver.CompleteWeak();
#endif
    MixedBarrier(); // OUTPUT_DONE releases all buffers to the host.
}

#ifdef __DAV_C220_CUBE__
#define CGESVDJ_AIC_NOINLINE static __aicore__ __attribute__((noinline))
#else
#define CGESVDJ_AIC_NOINLINE __aicore__ inline
#endif

#include "adaptive_plan.hpp"
#include "rank_one.hpp"
#include "blocked_cube.hpp"
#include "blocked_vector.hpp"
#include "qr_basis.hpp"

namespace cgesvdj {
__aicore__ inline void InitializeBlocked(Plan p) {
#ifdef __DAV_C220_VEC__
    VectorSolver solver(p); solver.InitializeMatrix();
#endif
    MixedBarrier(); // INITIALIZED publishes B and identity V.
}
__aicore__ inline void FinalizeBlocked(Plan p) {
#ifdef __DAV_C220_VEC__
    VectorSolver solver(p); solver.NormsAndSort(); solver.CompleteWeak();
#endif
    MixedBarrier(); // OUTPUT_SORTED publishes both factors and WeakColumns.
    if(CanCompleteByQr(p)) {
        const int weak=Read(Global<int64_t>(p->status),WeakColumns);
        // All 60 endpoints read the same immutable count after the MIX
        // barrier. No lane may leave an augmented QR panel early.
        if(QrCompletionCount(weak,p->k,p->hp)) {
#ifdef __DAV_C220_VEC__
            const int64_t start=GetSystemCycle();
#endif
            CompleteByQr(p,p->k-weak);
#ifdef __DAV_C220_VEC__
            auto trace=Global<int64_t>(p->trace);
            const int pos=GetBlockIdx()*8+FinalizeTicks;
            Write(trace,pos,Read(trace,pos)+GetSystemCycle()-start);
            if(!GetBlockIdx()) Write(Global<int64_t>(p->status),PhaseId,Complete);
#endif
            MixedBarrier(); // OUTPUT_DONE releases the completed weak suffix.
        }
    }
}
template<class T=float>
CGESVDJ_AIC_NOINLINE void BlockedSweeps(Plan p,int limit,int prior,bool refinement=false,bool exact=false) {
    constexpr int Block=32;
    constexpr bool seed=sizeof(T)==2;
    auto status=Global<int64_t>(p->status);
    auto lanes=Global<int64_t>(p->lanes);
    auto trace=Global<int64_t>(p->trace);
    int64_t compute=0,waiting=0,tasks=0;
    int64_t gramTicks=0,applyTicks=0;
    if(p->pairCache) {
#ifdef __DAV_C220_VEC__
        const int nb=p->kp/Block;
        auto versions=Global<int64_t>(p->rowVersions), cache=Global<int64_t>(p->pairCache);
        for(int row=GetBlockIdx();row<nb;row+=2*p->cores) {
            versions.SetValue(row*8+2,0);
            Write(versions,row*8,1);
        }
        for(int pair=GetBlockIdx();pair<nb*nb;pair+=2*p->cores) {
            Write(cache,pair*8,0); Write(cache,pair*8+1,0);
        }
#endif
        MixedBarrier(); // CACHE_RESET includes all endpoints after initialization or basis refresh.
    }
    if(p->pipeline) {
#ifdef __DAV_C220_VEC__
        const int count=p->kp/(2*Block),base=2*p->cores+count;
        auto versions=Global<int64_t>(p->rowVersions);
        for(int row=GetBlockIdx();row<2*count;row+=2*p->cores) Write(versions,row*8+1,0);
        for(int i=GetBlockIdx();i<2*count;i+=2*p->cores) Write(lanes,(base+i)*8,0);
#endif
        MixedBarrier(); // MAILBOX_RESET releases per-pair Gram/rotation epochs for this stage.
    }
#ifdef __DAV_C220_VEC__
    ComplexBlockVector<T> solver(p,false);
    if(GetBlockIdx()==0) Write(status,PhaseId,seed?SeedJacobi:Jacobi);
#else
    ComplexBlockCube<T> solver(p);
    // Only after the last refresh may a values-only/long-only solve discard V.
    solver.SetNeedV(!refinement || !(p->reserved2&kNoShort));
#endif
    int64_t sequence=0;
    // Refresh always follows the initial stage. Its terminal check would
    // be discarded, so only the final stage needs a check-only sweep.
    const int stop=seed?limit:limit+(refinement || !p->refresh?1:0);
    bool fineOnly=exact;
    const bool large=p->reserved2&kLargePipeline;
    const bool compact=p->reserved2&kCompactBand;
    const int64_t phaseStart=GetSystemCycle();
    unsigned prefetched=0;
    for(int sweep=0;sweep<stop;++sweep) {
        int active=0;
        const int nb=p->kp/Block;
        const int coarseSweeps=int((p->reserved2>>16)&15u);
        const bool coarse=!fineOnly && refinement && coarseSweeps && sweep<limit && sweep<p->bandPasses+coarseSweeps;
        solver.SetCoarse(coarse);
        const bool band=!fineOnly && refinement && sweep<p->bandPasses && sweep<limit &&
                        (compact || (nb&(nb-1))==0);
        const int rounds=band?(compact?2*max(1,nb/16):max(1,nb/16)):nb-1;
        for(int round=0;round<rounds;++round) {
            const int matching=band && compact?nb+round:
                               band && (p->reserved2&2u)?(sweep*rounds+round)%(nb-1):round;
            if(p->pipeline) {
                const int count=nb/2,base=2*p->cores+count;
                const int64_t epoch=sequence+round+1;
#ifdef __DAV_C220_CUBE__
                if(p->pipeline==2) {
                    // Give both AIV lanes work before waiting for an Apply.
                    // Each pair retains its own scratch, flag and epoch until
                    // the same owner publishes its two updated rows.
                    const int first=GetBlockIdx(),stride=p->cores;
                    const int ahead=2*stride;
                    const int span=((count-first+stride-1)/stride)*stride;
                    for(int pair=first;pair<count+ahead;pair+=stride) {
                        // While draining this matching's last two Apply jobs,
                        // reuse the first two slots, already consumed by this
                        // same AIC. Both slots stay private through epoch+1.
                        int job=pair,match=matching;
                        bool future=false, futureReady=false;
                        // Only reuse slot `job = pair - span` for epoch+1 when
                        // span > ahead (so job < previous was already drained
                        // in an earlier iteration; otherwise job == previous
                        // races on lanes[base+count+job] and deadlocks).
                        if(large && span>ahead && pair>=count && round+1<rounds) {
                            job=pair-span;
                            match=matching+1;
                            // For consecutive XOR masks within a group of 8,
                            // each input comes from the same group of 8 slots.
                            // Slots 0..19 depend on 0..23, 20..39 on 16..39.
                            // Both sets precede the respective drain frontier
                            // (24 and 44, or 88 and 108). At the boundary,
                            // never block on a row potentially still in flight.
                            // For compact and anti-diagonal matchings there
                            // is no XOR locality assumption. Issue a future
                            // request only if both versions are already live.
                            if(!compact && count>=64 && ((match+1)&7)!=0) future=true;
                            else if(solver.RowsReady(job,match,epoch)) { future=true; futureReady=true; }
                        }
                        const unsigned bit=job==first?1u:job==first+stride?2u:0u;
                        if(pair<count && (prefetched&bit)) prefetched^=bit;
                        else if(pair<count || future) {
                            int64_t start=GetSystemCycle();
                            if(!futureReady) solver.WaitRows(job,match,epoch-1+int64_t(future));
                            if(future) prefetched|=bit;
                            waiting+=GetSystemCycle()-start; start=GetSystemCycle();
                            const int state=solver.GramJob(job,match,sweep==limit || (!future && round==0));
                            gramTicks+=GetSystemCycle()-start;
                            const int64_t release=epoch+int64_t(future);
                            Write(lanes,(base+job)*8,large?4*release+state:release);
                        }
                        const int previous=pair-ahead;
                        if(previous>=0) {
                            int64_t start=GetSystemCycle();
                            const int off=(base+count+previous)*8;
                            const int state=large?WaitEpoch<2>(lanes,off,epoch):WaitEpoch(lanes,off,epoch);
                            waiting+=GetSystemCycle()-start; start=GetSystemCycle();
                            if(sweep<limit && state!=kPairSkipped) solver.ApplyJob(previous,matching,state==kCached?0:state);
                            solver.PublishRows(previous,matching,epoch,state);
                            applyTicks+=GetSystemCycle()-start;
                        }
                    }
                } else {
                    for(int pair=GetBlockIdx();pair<count;pair+=p->cores) {
                        int64_t start=GetSystemCycle();
                        solver.GramJob(pair,matching,sweep==limit || round==0);
                        gramTicks+=GetSystemCycle()-start;
                        // This pair's Fixpipe/queues have drained before publication.
                        Write(lanes,(base+pair)*8,epoch);
                    }
                    for(int pair=GetBlockIdx();pair<count;pair+=p->cores) {
                        int64_t start=GetSystemCycle();
                        WaitEpoch(lanes,(base+count+pair)*8,epoch);
                        waiting+=GetSystemCycle()-start; start=GetSystemCycle();
                        if(sweep<limit) solver.ApplyJob(pair,matching);
                        applyTicks+=GetSystemCycle()-start;
                    }
                }
#else
                const int worker=GetBlockIdx();
                for(int pair=worker/2+(worker%2)*p->cores;pair<count;pair+=2*p->cores) {
                    int64_t start=GetSystemCycle();
                    const int off=(base+pair)*8;
                    int state=large?WaitEpoch<2>(lanes,off,epoch):WaitEpoch(lanes,off,epoch);
                    waiting+=GetSystemCycle()-start; start=GetSystemCycle();
                    if(state!=kPairSkipped) {
                        state=solver.Rotations(prior+sweep,round,sweep==limit,pair,state,matching);
                        active+=state==1;
                    }
                    compute+=GetSystemCycle()-start;
                    // Rotations drains MTE3 before releasing this private slot.
                    Write(lanes,(base+count+pair)*8,large?4*epoch+state:epoch);
                }
#endif
                const int64_t start=GetSystemCycle();
                // Round mode releases all pairs together. Async mode uses
                // the per-row B/V completion versions published above.
                if(p->pipeline==1) MixedBarrier(); // APPLY_DONE has all launched endpoints.
                waiting+=GetSystemCycle()-start;
                ++tasks;
                continue;
            }
            int64_t start=GetSystemCycle();
#ifdef __DAV_C220_CUBE__
            solver.Gram(matching,sweep==limit || round==0);
            gramTicks+=GetSystemCycle()-start;
#endif
            compute+=GetSystemCycle()-start; start=GetSystemCycle();
            MixedBarrier(); // GRAM_READY transfers scratch ownership to AIV.
            waiting+=GetSystemCycle()-start; start=GetSystemCycle();
#ifdef __DAV_C220_VEC__
            active+=solver.Rotations(prior+sweep,round,sweep==limit);
#endif
            compute+=GetSystemCycle()-start; start=GetSystemCycle();
            MixedBarrier(); // ROTATION_READY transfers Q and pair flags to AIC.
            waiting+=GetSystemCycle()-start; start=GetSystemCycle();
#ifdef __DAV_C220_CUBE__
            if(sweep<limit) solver.Apply(matching);
            applyTicks+=GetSystemCycle()-start;
#endif
            compute+=GetSystemCycle()-start; start=GetSystemCycle();
            MixedBarrier(); // APPLY_DONE publishes B,V before the next Gram.
            waiting+=GetSystemCycle()-start;
            ++tasks;
        }
        sequence+=rounds;
#ifdef __DAV_C220_VEC__
        Write(lanes,GetBlockIdx()*8,active);
#endif
        MixedBarrier(); // SWEEP_COUNTS publishes each AIV's private count.
#ifdef __DAV_C220_VEC__
        if(GetBlockIdx()==0) {
            int total=0; for(int i=0;i<2*p->cores;++i) total+=Read(lanes,i*8);
            if(large && refinement) {
                // AIV 0 owns the per-sweep lines until host synchronization.
                const int idx=(3*p->cores+sweep)*8;
                trace.SetValue(idx,GetSystemCycle()-phaseStart);
                trace.SetValue(idx+1,total);
                trace.SetValue(idx+2,rounds);
                trace.SetValue(idx+3,coarse);
                Clean(trace,idx);
            }
            if constexpr(seed) {
                status.SetValue(SeedSweeps,sweep+1);
                status.SetValue(SeedStopped,total==0?1:0);
            } else {
                status.SetValue(Sweeps,prior+sweep+(total && sweep<limit?1:0));
                status.SetValue(Converged,total==0?1:0);
            }
            Clean(status);
        }
#endif
        MixedBarrier(); // SWEEP_STATUS publishes the uniform stop decision.
        // An idle coarse sweep may end the prefix, but cannot certify the
        // requested tolerance. All endpoints see the same published flag.
        if(coarse && !band && (p->reserved2&kAutoV2) && Read(status,Converged)) fineOnly=true;
        if(!band && !coarse && !(seed && p->fixedSeed) && Read(status,seed?SeedStopped:Converged)) break;
    }
#ifdef __DAV_C220_VEC__
    const int offset=GetBlockIdx()*8;
    Write(trace,offset+ComputeTicks,Read(trace,offset+ComputeTicks)+compute);
#else
    const int offset=(2*p->cores+GetBlockIdx())*8;
    if(p->pipeline) compute=gramTicks+applyTicks;
    Write(trace,offset+RefreshTicks,Read(trace,offset+RefreshTicks)+compute);
    Write(trace,offset+MteTicks,Read(trace,offset+MteTicks)+gramTicks);
    Write(trace,offset+ArithmeticTicks,Read(trace,offset+ArithmeticTicks)+applyTicks);
    Write(trace,offset+SkippedPairs,Read(trace,offset+SkippedPairs)+solver.Skipped());
#endif
    Write(trace,offset+WaitTicks,Read(trace,offset+WaitTicks)+waiting);
    Write(trace,offset+Tasks,Read(trace,offset+Tasks)+tasks);
}
#ifdef __DAV_C220_VEC__
// TQue double-buffered FP32 <-> FP16 seed conversion across both planes.
template<bool pack> __aicore__ inline void ConvertSeed(Plan p,bool original=false) {
    constexpr int chunk=8192;
    TPipe pipe;
    TQue<QuePosition::VECIN,2> qIn;
    TQue<QuePosition::VECOUT,2> qOut;
    pipe.InitBuffer(qIn,2,chunk*(pack?sizeof(float):sizeof(half)));
    pipe.InitBuffer(qOut,2,chunk*(pack?sizeof(half):sizeof(float)));
    auto fp=Global<float>(pack?(original?p->acube:p->b):p->product);
    auto low=Global<half>(p->uout);
    const int size=2*p->hp*p->kp;
    for(int off=GetBlockIdx()*chunk;off<size;off+=2*p->cores*chunk) {
        const int n=min(chunk,size-off);
        if constexpr(pack) {
            auto x=qIn.AllocTensor<float>();
            DataCopy(x,fp[off],n); qIn.EnQue(x);
            x=qIn.DeQue<float>();
            auto y=qOut.AllocTensor<half>();
            Cast(y,x,RoundMode::CAST_RINT,n); qIn.FreeTensor(x); qOut.EnQue(y);
            y=qOut.DeQue<half>();
            DataCopy(low[off],y,n); qOut.FreeTensor(y);
        } else {
            auto y=qIn.AllocTensor<half>();
            DataCopy(y,low[off],n); qIn.EnQue(y);
            y=qIn.DeQue<half>();
            auto x=qOut.AllocTensor<float>();
            Cast(x,y,RoundMode::CAST_NONE,n); qIn.FreeTensor(y); qOut.EnQue(x);
            x=qOut.DeQue<float>();
            DataCopy(fp[off],x,n); qOut.FreeTensor(x);
        }
    }
    PipeBarrier<PIPE_ALL>();
}
#endif
__aicore__ inline void SeedBasis(Plan p,int limit,bool original) {
#ifdef __DAV_C220_VEC__
    const int64_t start=GetSystemCycle();
    ConvertSeed<true>(p,original);
#endif
    MixedBarrier(); // SEED_READY: all AIV stores to uout precede half Gram loads.
    BlockedSweeps<half>(p,limit,0);
    // The last SWEEP_STATUS follows all AIC Apply stores, including the tail.
#ifdef __DAV_C220_VEC__
    ConvertSeed<false>(p);
#endif
    MixedBarrier(); // SEED_UNPACKED publishes both FP32 planes to all sorting lanes.
#ifdef __DAV_C220_VEC__
    { VectorSolver solver(p); solver.NormsAndSort<true>(); }
#endif
    MixedBarrier(); // SEED_PROJECT publishes sorted unit rows to all AICs.
#ifdef __DAV_C220_VEC__
    if(GetBlockIdx()==0) Write(Global<int64_t>(p->status),SeedTicks,GetSystemCycle()-start);
#endif
}
__aicore__ inline void SolveBlocked(Plan p) {
    int seedCap=p->seedCap,steps=p->basisSteps;
    bool structured=(p->reserved2&kStructured)!=0;
    if(p->plan) {
#ifdef __DAV_C220_VEC__
        ProbePlan(p);
#endif
        MixedBarrier(); // PLAN_READY: all 60 endpoints consume the same plan before reusing product.
        auto report=Global<int32_t>(p->plan);
        Clean(report);
        if(seedCap<0) seedCap=report.GetValue(adaptive::Cap);
        if(steps<0) steps=report.GetValue(adaptive::Steps);
        structured=report.GetValue(adaptive::Product)!=0;
        if(!steps && !seedCap && report.GetValue(adaptive::ReasonId)==adaptive::Graded &&
           Global<float>(p->plan).GetValue(adaptive::Score)>=0.9999f*p->k) {
#ifdef __DAV_C220_VEC__
            const bool solved=ProportionalColumns().Run(p);
            if(!GetBlockIdx() && solved) {
                auto status=Global<int64_t>(p->status);
                status.SetValue(WeakColumns,(p->reserved2&kNoLong)?0:p->k-1);
                status.SetValue(Converged,1);
                Write(status,PhaseId,Complete);
                report.SetValue(adaptive::OuterProduct,1);
                Clean(report);
            }
#endif
            MixedBarrier(); // Acquire the full-column decision and both output factors.
            Clean(report);
            if(*reinterpret_cast<volatile __gm__ int32_t*>(report.GetPhyAddr(adaptive::OuterProduct))) return;
        }
    }
    const bool direct=(p->reserved2&kDirectBlock) || (p->plan && steps==0 && seedCap==0);
    const bool compact=(p->reserved2&kRectQr) && !direct;
    // With no preliminary FP32 sweeps we can use the immutable input
    // directly. The first basis extraction will materialize V, including
    // the zero columns of its rectangular identity. Refresh replaces B.
    const int initial=p->refresh?min(int(p->initialSweeps),int(p->maxSweeps)):int(p->maxSweeps);
    const bool original=!compact && steps>0 && !initial && p->refresh;
    Plan work=compact?p+1:p;
    Plan finalPlan=p;
    bool finishNow=false;
    if(compact) {
        // Host provides a second immutable descriptor with hp=kp. QR may
        // overwrite a, while acube retains the original A for the final AV.
        AugmentedQr(p,true);
        MixedBarrier(); // RECT_QR_READY publishes the R prefix of every column.
#ifdef __DAV_C220_VEC__
        { VectorSolver solver(work); solver.InitializeMatrix(p->hp); }
#endif
        MixedBarrier(); // RECT_R_READY publishes compact R and identity V.
        Clean(Global<int32_t>(reinterpret_cast<uint64_t>(work)),48);
        if(!p->plan && work->kp>=64) {
            steps=(work->kp>=256 || work->kp==64)?2:1;
            seedCap=0;
            structured=(work->kp%128==0);
        }
        if(steps>0) {
#ifdef __DAV_C220_VEC__
            {
                TPipe pipe; TBuf<TPosition::VECCALC> buf;
                constexpr int tile=4096;
                pipe.InitBuffer(buf,tile*sizeof(float));
                auto z=buf.Get<float>();
                Duplicate(z,0.f,tile);
                PipeBarrier<PIPE_ALL>();
                auto qrBuf=Global<float>(work->qrWork);
                const int count=QrWords(work->kp);
                for(int off=GetBlockIdx()*tile;off<count;off+=2*work->cores*tile)
                    DataCopy(qrBuf[off],z,min(tile,count-off));
                PipeBarrier<PIPE_ALL>();
            }
#endif
            MixedBarrier(); // RECT_QR_WORK_READY clears square QR scratch before preconditioning R.
        }
    } else if(!original) {
        InitializeBlocked(p);
        if(initial || !p->refresh) BlockedSweeps<float>(p,initial,0);
    }
    if(seedCap) SeedBasis(work,seedCap,!compact && original);
#ifdef __DAV_C220_CUBE__
    const int64_t basisStart=GetSystemCycle();
#endif
    for(int step=0;step<steps;++step)
        QrBasis(work,!compact && step==0 && original,
                !compact && step+1==steps && p->refresh,
                step==0 && seedCap>0,structured);
#ifdef __DAV_C220_CUBE__
    if(steps) Write(Global<int64_t>(p->trace),
        (2*p->cores+GetBlockIdx())*8+FinalizeTicks,GetSystemCycle()-basisStart);
#endif
    if(compact) {
        BlockedSweeps<float>(work,p->maxSweeps,0,true);
        if((p->reserved2&kNoLong) && !(p->reserved2&kRefineShort)) {
            finalPlan=work;
            finishNow=true;
        }
    }
    if(!finishNow) {
        if(p->refresh && !direct) {
            RefreshComplex(p);
            MixedBarrier(); // REFRESH_READY publishes refreshed B directly.
#ifdef __DAV_C220_VEC__
            { VectorSolver solver(p); solver.ScanRefreshFloor(); }
#endif
            MixedBarrier(); // REFRESH_FLOOR publishes updated floorSquared before block Gram reads.
            Clean(Global<int32_t>(reinterpret_cast<uint64_t>(p)),48);
        }
        if(p->refresh || direct) {
            const int prior=direct?0:Read(Global<int64_t>(p->status),Sweeps);
            BlockedSweeps<float>(p,p->maxSweeps-prior,prior,true,direct);
        }
    }
    FinalizeBlocked(finalPlan);
}

// Tall QR is destructive. Replay it from the same immutable FP32 planes
// without another host submission or an intervening device-to-host copy.
__aicore__ inline void RestoreRectangle(Plan p) {
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    constexpr int tile=32768;
    pipe.InitBuffer(buf,tile*sizeof(float));
    auto x=buf.Get<float>();
    auto dst=Global<float>(p->a),src=Global<float>(p->acube);
    const int first=GetBlockIdx()*tile,stride=2*p->cores*tile;
    const int size=2*p->kp*p->hp;
    for(int off=first;off<size;off+=stride) {
        const int count=min(tile,size-off);
        DataCopy(x,src[off],count);
        PipeBarrier<PIPE_ALL>();
        DataCopy(dst[off],x,count);
        PipeBarrier<PIPE_ALL>();
    }
    // A square basis or null-space QR may have used a different workspace layout.
    if(p->hp!=p->kp) {
        auto work=Global<float>(p->qrWork);
        const int words=QrWords(p->hp);
        Duplicate(x,0.f,tile);
        PipeBarrier<PIPE_ALL>();
        for(int off=first;off<words;off+=stride) DataCopy(work[off],x,min(tile,words-off));
        PipeBarrier<PIPE_ALL>();
    }
#endif
    MixedBarrier();
}
} // namespace cgesvdj

#include "device_input.hpp"
extern "C" __global__ __aicore__ void cgesvdj_kernel(GM_ADDR descriptor,int32_t repeat,GM_ADDR metadata) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace cgesvdj;
    auto p=reinterpret_cast<Plan>(descriptor);
    if(p->abi!=kAbi) return;
    const bool rectangle=p->reserved2 & kRectQr;
#ifdef __DAV_C220_VEC__
    PrepareInput(p,repeat,metadata);
#endif
    MixedBarrier(); // INPUT_READY: AIV0 released all descriptors and the scale.
    GlobalTensor<int32_t> info;
    info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(metadata));
    Clean(info);
    if(info.GetValue(0)==svd_pre::invalid) return;
    for(int rep=0;rep<repeat;++rep) {
        const int64_t start=GetSystemCycle();
        Clean(Global<int32_t>(reinterpret_cast<uint64_t>(p)),48);
        if(rectangle) {
            Clean(Global<int32_t>(reinterpret_cast<uint64_t>(p+1)),48);
            RestoreRectangle(p);
        }
        if(p->block==32) SolveBlocked(p); else SolveOriginal(p);
        if(repeat>1) {
            // All endpoints have released the shared matrices. Reports,
            // trace and status lines are private to each repetition.
            MixedBarrier();
#ifdef __DAV_C220_VEC__
            if(!GetBlockIdx()) Write(Global<int64_t>(p->elapsed),0,GetSystemCycle()-start);
#endif
            p+=rectangle?2:1;
        }
    }
}
