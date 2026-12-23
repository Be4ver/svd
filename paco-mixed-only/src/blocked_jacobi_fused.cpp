#include "blocked_jacobi_fused_device.hpp"
#include "mp_prepare_device.hpp"
#include "mp_panel_qr_device.hpp"
#include "mp_micro_device.hpp"
#include "mp_vlow_device.hpp"
#include "mp_reorder_device.hpp"
#include "solve_product.hpp"

namespace paco {
// The four QR forms share scratch, but have disjoint publication lines.
// Only a phase ending in a full MIX barrier may release a live allocation.
PACO_PHASE void Factor(GM_ADDR descriptor,bool transposed,bool panel=false) {
    auto r=reinterpret_cast<const __gm__ RectangularArgs*>(descriptor);
    if(panel) mp_panel_qr(descriptor);
    else if(transposed) PrepareNativeQr<true>(r);
    else PrepareNativeQr<false>(r);
    DeviceBarrier();
}

__aicore__ inline int ReadField(GM_ADDR address,int index) {
    GlobalTensor<int32_t> data;
    data.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address));
    DataCacheCleanAndInvalid<int32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(data[index]);
    return data.GetValue(index);
}

PACO_PHASE void PrepareSolve(Plan p) {
#ifdef __DAV_C220_VEC__
    Prepare().Run(p->raw,p->a,nullptr,p->parts,p->plan,p->wide?p->k:p->m,
                  p->wide?p->m:p->k,p->n,p->probe,p->wantLong+2*p->wantShort);
#endif
    DeviceBarrier();
}

// A repeated solve must start with no checked pairs from its predecessor.
PACO_PHASE void ClearCache(GM_ADDR address,int bytes) {
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,16384);
    auto zeros=buf.Get<int32_t>();
    Duplicate(zeros,0,4096);
    PipeBarrier<PIPE_ALL>();
    GlobalTensor<int32_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address));
    for(int i=GetBlockIdx()*4096;i<bytes/4;i+=40*4096)
        DataCopy(dst[i],zeros,min(4096,bytes/4-i));
#endif
    DeviceBarrier();
}

template<class T>
PACO_PHASE void Diagonalize(const __gm__ Jacobi* j,GM_ADDR input,GM_ADDR initial,
                            int n,int sweeps,GM_ADDR times) {
    constexpr bool seed=sizeof(T)==2;
    const int f=j->precision;
    const PairSchedule schedule=(f & kBalancedPairs)?PairSchedule::Balanced:
                                (f & kSweepPairs)?PairSchedule::Sweep:PairSchedule::Static;
    RunJacobi<T>(input,j->matrix,nullptr,j->gram,j->rotations,j->flags,j->scales,j->status,
        j->bout,j->sigma,j->vt,j->sync,initial,j->q,nullptr,j->qout,j->order,nullptr,
        n,n,1,j->block,sweeps,1,j->tolerance,j->fixed,-1,j->qout!=nullptr,1,0,20,
        !seed,!seed,false,seed,false,schedule,(f & kGramDiagonalStorage)!=0,
        ReuseOutputNorms(f,1,-1,false,false),seed?f&(kSkipRotatedOutput|kTogglePairOrder):f);
#ifdef __DAV_C220_VEC__
    if(GetBlockIdx()==0) {
        const auto status=j->status+40*32;
        Mark(times,seed?SeedSweeps:Sweeps,ReadField(status,0));
        Mark(times,seed?SeedStopped:Converged,ReadField(status,1));
        if(seed) Mark(times,ActivePairs,ReadField(status,3));
    }
#endif
}

PACO_PHASE void FinishJacobi(Plan p,GM_ADDR b,GM_ADDR initial,GM_ADDR times) {
    if(!p->micro) {
        Diagonalize<float>(&p->high,b,initial,p->n,p->high.limit,times);
        Stamp(times,High);
        if(p->wantLong) {
#ifdef __DAV_C220_VEC__
            mp_q_reorder(p->high.qout,p->ordered,p->high.order,p->n,p->n,p->n,p->sortedDone,1);
#endif
            DeviceBarrier();
        }
        return;
    }
#ifdef __DAV_C220_VEC__
    if(GetBlockIdx()==0)
        MicroJacobi<64>().Run(b,p->rawSigma,p->high.vt,p->ordered,p->microDone,1.f,
                               p->high.tolerance,p->high.limit,false,false,64,64);
#endif
    DeviceBarrier();
#ifdef __DAV_C220_VEC__
    if(GetBlockIdx()==0) {
        Mark(times,Sweeps,ReadField(p->microDone,2));
        Mark(times,Converged,ReadField(p->microDone,3));
    }
#endif
    Stamp(times,High);
}

PACO_PHASE void FinishVectors(Plan p,GM_ADDR b,GM_ADDR left,float scale,GM_ADDR times) {
    int m=p->m,n=p->n,k=p->k;
    auto vt=p->high.vt;
    if(p->wantLong) {
        if(p->wide) Product(p,p->ordered,left,p->longSide,k,m,n);
        else Product(p,left,p->ordered,p->longSide,m,k,n);
    }
#ifdef __DAV_C220_VEC__
    int lane=GetBlockIdx();
    if(p->micro && p->wantShort && lane<8) {
        int kept=RefineRightRow(b,vt,p->ordered,p->rawSigma,p->microDone,k-8+lane);
        PublishMpVlowLane(p->scaleDone,lane,0x564c5436,kept);
    }
    if(lane==8) {
        int weak=RestoreSpectrum(p->micro?p->rawSigma:p->high.sigma,p->high.sigma,n,k,scale);
        PublishMpVlowLane(p->scaleDone,8,0x564c5436,n,weak);
    }
#endif
    DeviceBarrier();
    if(p->wantShort) {
        if(p->qrSeed) {
            Address x=p->wide?p->q:vt,y=p->wide?vt:p->q;
            if(p->micro) {
#ifdef __DAV_C220_VEC__
                MpVlowRight64(x,y,p->shortSide,p->rightDone,k);
#endif
                DeviceBarrier();
            } else Product(p,x,y,p->shortSide,k,k,n);
        } else if(p->wide) {
            Layout(vt,p->shortSide,k,k,n,k,true,false);
            DeviceBarrier();
        }
    }
    Stamp(times,Restored);
    const int weak=ReadField(p->scaleDone,8*16+3);
    Mark(times,Weak,weak);
#ifdef __DAV_C220_VEC__
    if(p->micro && p->wantShort && lane==0) {
        int kept=0;
        for(int i=0;i<8;++i) kept+=ReadField(p->scaleDone,16*i+2);
        Mark(times,Refined,kept);
    }
#endif
    if(p->wantShort && weak>0 && weak<=k) {
#ifdef __DAV_C220_VEC__
        NullRows<false>(p->shortSide,p->a,p->high.sigma,k,k,p->wide,k-weak);
#endif
        DeviceBarrier();
        Factor(p->qrNull,true);
#ifdef __DAV_C220_VEC__
        NullRows<true>(p->shortSide,p->nullQ,p->high.sigma,k,k,p->wide,k-weak);
#endif
        DeviceBarrier();
    }
}

PACO_PHASE void SolveOne(Plan p,GM_ADDR times,int steps,int cap,float scale) {
    const int m=p->m,n=p->n;
    Address b=p->b0,left=p->l0,acc=nullptr;
    Factor(p->qrInitial,false,p->panel);
    Stamp(times,Initial);
    if(cap) Diagonalize<half>(&p->low,b,nullptr,n,cap,times);
    Stamp(times,Seed);
    for(int i=0;i<steps;++i) {
        if(!p->qrSeed) {
            int mode=p->products[i];
            if(mode==3) mode=(i+1==steps)?2:1;
            int at=Step0+i*5;
            Basis(p,(!i && cap)?p->low.vt:b,b,mode,!i,times,at);
            Factor(p->qrBasis,true);
            Stamp(times,at+3);
            // W^T and then Z are dead before the next projection. B alternates
            // between two compact buffers. For tall A keep L fixed after AV.
            auto next=b==p->b0?p->b1:p->b0;
            if(i || m!=n) Product(p,p->q,b,next,n,n,n,true,true);
            b=next;
            if(m==n && (!i || p->wantLong)) {
                auto dst=left==p->l0?p->l1:p->l0;
                Product(p,left,p->q,dst,n,n,n,false,true);
                left=dst;
            } else if(m>n && i && p->wantLong) {
                auto dst=acc==p->z0?p->z1:p->z0;
                if(acc) Product(p,p->q,acc,dst,n,n,n,true,true);
                else {
                    Layout(p->q,dst,n,n,n,n,true,false);
                    DeviceBarrier();
                }
                acc=dst;
            }
            Stamp(times,at+4);
        }
        if(i==0) {
            if(m==n) Refresh(p,left,p->a,b);
            else {
                Factor(p->qrRight,true);
                Refresh(p,p->a,p->q,p->projected);
                Factor(p->qrRefresh,false,p->panel);
                if(!p->qrSeed) Product(p,p->triangle,p->q,b,n,n,n);
            }
            Stamp(times,Refreshed);
        }
    }
    FinishJacobi(p,b,acc,times);
    FinishVectors(p,b,left,scale,times);
    Stamp(times,End);
    Mark(times,Completed,version);
}
} // namespace paco

extern "C" __global__ __aicore__ void blocked_jacobi_fused(GM_ADDR descriptor) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace paco;
    Plan p=reinterpret_cast<Plan>(descriptor);
    if(p->abi!=paco::version) return;
    for(int rep=0;rep<p->repeat;++rep) {
        GM_ADDR times=p->times+int64_t(rep)*stride;
        Stamp(times,Begin);
        if(rep && !p->micro) ClearCache(p->high.sync,p->high.cacheBytes);
        PrepareSolve(p);
        const int magnitude=ReadField(p->plan,input_plan::Magnitude);
        if(!magnitude || magnitude>=0x7f800000) {
            Stamp(times,Prepared);
            return;
        }
        const int cap=p->cap<0?ReadField(p->plan,input_plan::Cap):p->cap;
        const int steps=p->steps<0?ReadField(p->plan,input_plan::Steps):p->steps;
        float scale=input_vector::Power(input_vector::Exponent(magnitude));
        Stamp(times,Prepared);
        SolveOne(p,times,steps,cap,scale);
        DeviceBarrier();
    }
}
