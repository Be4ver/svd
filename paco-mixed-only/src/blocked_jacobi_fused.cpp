#include "blocked_jacobi_fused_device.hpp"
#include "mp_prepare_device.hpp"
#include "mp_panel_qr_device.hpp"
#include "mp_fast_qr_device.hpp"
#include "mp_micro_device.hpp"
#include "mp_vlow_device.hpp"
#include "mp_reorder_device.hpp"
#include "solve_product.hpp"
#include "rank_one.hpp"

namespace paco {
// The four QR forms share scratch, but have disjoint publication lines.
// Only a phase ending in a full MIX barrier may release a live allocation.
PACO_PHASE void Factor(Plan p,GM_ADDR descriptor,bool transposed,bool panel=false,bool skipQ=false,int limit=0,bool outputT=false) {
    auto r=reinterpret_cast<const __gm__ RectangularArgs*>(descriptor);
    const bool useFast=!panel && p->fastQrA!=nullptr &&
        fast_qr::CanUseFastQr(r->m,r->n,(r->reserved & kRectangularNativeQrSort)!=0,
                              (r->reserved & kRectangularGuardedQr)!=0);
    if(panel) mp_panel_qr(descriptor);
    else if(useFast) {
        if(transposed) fast_qr::RunFastMixedQr<true>(r,p->fastQrA,p->fastQrQ,p->fastQrWs,skipQ,limit,outputT);
        else fast_qr::RunFastMixedQr<false>(r,p->fastQrA,p->fastQrQ,p->fastQrWs,skipQ,limit,outputT);
    }
    else if(transposed) PrepareNativeQr<true>(r,skipQ,limit);
    else PrepareNativeQr<false>(r,skipQ,limit);
    DeviceBarrier();
}

__aicore__ inline int ReadField(GM_ADDR address,int index) {
    GlobalTensor<int32_t> data;
    data.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(address));
    DataCacheCleanAndInvalid<int32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(data[index]);
    DataSyncBarrier<MemDsbT::DDR>();
    return *reinterpret_cast<volatile __gm__ int32_t*>(data.GetPhyAddr(index));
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

// A rank-deficient rectangular QR can leave the weak columns of its
// long factor almost parallel to a combination of earlier columns.
// For G = Z^T Z = I + E, let L be the lower part of E with half its
// diagonal, restricted to weak rows.  Z (I - L)^T cancels their Gram
// error to first order, without rotating strong columns into one another.
PACO_PHASE void CorrectWeakLong(Plan p,int first) {
    const int m=p->m,k=p->k;
    const int mp=ProductExtent(m,k),np=ProductExtent(k,k);
    // X holds Z^T, Y holds G then I-L. Projection and the short-side
    // null-space QR have finished, so the input digits can hold padded Z.
    static_assert(projection_contract::kDigits*projection_contract::kDigitBytes>=sizeof(float));
    Layout(p->longSide,p->x,k,m,p->wide?m:k,mp,!p->wide,np);
    Product(p,p->x,p->x,p->y,np,np,mp);
#ifdef __DAV_C220_VEC__
    {
        TPipe pipe;
        TBuf<TPosition::VECCALC> storage;
        pipe.InitBuffer(storage,512*sizeof(float));
        auto row=storage.Get<float>();
        GlobalTensor<float> gram;
        gram.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p->y));
        for(int i=GetBlockIdx();i<np;i+=input_plan::lanes) {
            float d=1.f;
            if(i>=first && i<k) {
                input_vector::Load(row,gram[i*np],1,i+1,np,1,np);
                PipeBarrier<PIPE_ALL>();
                Muls(row,row,-1.f,np);
                PipeBarrier<PIPE_ALL>();
                d=1.5f+0.5f*row.GetValue(i);
            } else {
                Duplicate(row,0.f,np);
                PipeBarrier<PIPE_ALL>();
            }
            row.SetValue(i,d);
            PipeBarrier<PIPE_ALL>();
            DataCopy(gram[i*np],row,np);
            PipeBarrier<PIPE_ALL>();
        }
    }
#endif
    Layout(p->x,p->digitsX,mp,np,mp,np,true,0);
    Product(p,p->digitsX,p->y,p->x,mp,np,np);
    Layout(p->x,p->longSide,p->wide?k:m,p->wide?m:k,np,p->wide?m:k,p->wide,0);
    DeviceBarrier();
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
        int kept=k+lane<8?0:RefineRightRow(b,vt,p->ordered,p->rawSigma,p->microDone,k-8+lane);
        PublishMpVlowLane(p->scaleDone,lane,0x564c5436,kept);
    }
    if(lane==8) {
        int zeroStart=k;
        int weak=RestoreSpectrum(p->micro?p->rawSigma:p->high.sigma,p->high.sigma,n,k,scale,zeroStart);
        PublishMpVlowLane(p->scaleDone,8,0x564c5436,n,weak,zeroStart);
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
            Layout(vt,p->shortSide,k,k,n,k,true,0);
            DeviceBarrier();
        }
    }
    Stamp(times,Restored);
    const int weak=ReadField(p->scaleDone,8*16+3);
    const int zeroStart=ReadField(p->scaleDone,8*16+4);
    Mark(times,Weak,weak);
#ifdef __DAV_C220_VEC__
    if(p->micro && p->wantShort && lane==0) {
        int kept=0;
        for(int i=0;i<8;++i) kept+=ReadField(p->scaleDone,16*i+2);
        Mark(times,Refined,kept);
    }
#endif
    if(p->wantShort && weak>0 && weak<=k) {
        if(!p->wide && weak<=8 && k>=256) {
#ifdef __DAV_C220_VEC__
            CompleteWeakShort(p->shortSide,p->a,p->parts,p->high.sigma,k,k-weak);
#endif
            PublishNativeQr(reinterpret_cast<const __gm__ RectangularArgs*>(p->qrNull));
        } else {
            if(p->wide) {
                Layout(p->shortSide,p->a,k,k,k,k,true,0);
                DeviceBarrier();
#ifdef __DAV_C220_VEC__
                ZeroRowsFrom(p->a,k,zeroStart);
#endif
                DeviceBarrier();
            } else {
#ifdef __DAV_C220_VEC__
                NullRows<false>(p->shortSide,p->a,p->high.sigma,k,k,false,k-weak);
#endif
                DeviceBarrier();
            }
            const int nullLimit=(zeroStart<k && k>=128)?max(64,(zeroStart+63)/64*64):0;
            const bool nullIsT=p->fastQrA!=nullptr && fast_qr::CanUseFastQr(k,k,false,false);
            Factor(p,p->qrNull,true,false,false,nullLimit,nullIsT);
            if(!nullIsT) Layout(p->nullQ,p->x,k,k,k,k,true,0);
            if(p->wide) {
                if(!nullIsT) DeviceBarrier();
                Layout(p->shortSide,p->a,k,k,k,k,true,0);
            }
            DeviceBarrier();
#ifdef __DAV_C220_VEC__
            AlignNullRowsContiguous(p->wide?p->a:p->shortSide,nullIsT?p->nullQ:p->x,k,k-weak);
#endif
            DeviceBarrier();
            if(p->wide) {
                Layout(p->a,p->shortSide,k,k,k,k,true,0);
                DeviceBarrier();
            }
        }
    }
    if(p->qrSeed && !p->micro && p->wantLong && weak>0 && weak<k)
        CorrectWeakLong(p,k-weak);
}

// The 16-column probe cannot see dependencies confined to the other
// columns. Inspect R0's entire diagonal on the vector cores when a compact
// projection is planned. The input already has a peak in [1,2). A small
// pivot is only a routing hint. It never zeros or discards a singular value.
PACO_PHASE void CheckPivots(Plan p) {
#ifdef __DAV_C220_VEC__
    using namespace input_plan;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,2048*4);
    auto tmp=storage.Get<float>();
    auto counts=tmp.ReinterpretCast<int32_t>();
    GlobalTensor<float> r;
    GlobalTensor<int32_t> partial,report;
    r.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p->b0));
    partial.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p->parts));
    report.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(p->plan));
    const int lane=GetBlockIdx(),n=p->n;
    const int start=lane*n/lanes,count=(lane+1)*n/lanes-start;
    // At most 205 padded single-float records are read by each AIV.
    DataCopyExtParams read{uint16_t(count),4,uint32_t(n*4),0,0};
    DataCopyPadExtParams<float> pad{true,0,7,0.f};
    DataCopyPad(tmp,r[start*(n+1)],read,pad);
    PipeBarrier<PIPE_ALL>(); // MTE2 -> scalar.
    int weak=0;
    for(int i=0;i<count;++i) weak+=abs(tmp.GetValue(8*i))<0x1p-10f;
    counts.SetValue(0,weak);
    PipeBarrier<PIPE_ALL>();
    DataCopy(partial[lane*line],counts,line);
    PipeBarrier<PIPE_ALL>();
    CrossCoreSetFlag<0,PIPE_MTE3>(0); CrossCoreWaitFlag(0);
    if(!lane) {
        DataCopy(counts,partial,lanes*line);
        DataCopy(counts[lanes*line],report,line);
        PipeBarrier<PIPE_ALL>();
        int total=0;
        for(int i=0;i<lanes;++i) total+=counts.GetValue(i*line);
        auto fields=counts[lanes*line];
        if(total && fields.GetValue(ReasonId)!=Orthogonal) {
            const auto choice=Choose(n,samples,1.f,0.f,p->m);
            fields.SetValue(WeakPivots,total);
            fields.SetValue(ReasonId,choice.reason);
            fields.SetValue(Cap,choice.cap);
            fields.SetValue(Steps,choice.steps);
            PipeBarrier<PIPE_ALL>(); // Replace the complete report cache line.
            DataCopy(report,fields,line);
            PipeBarrier<PIPE_ALL>();
        }
    }
#endif
    DeviceBarrier(); // All 60 MIX endpoints acquire the final plan.
}

PACO_PHASE void SolveOne(Plan p,GM_ADDR times,int steps,int cap,float scale) {
    const int m=p->m,n=p->n;
    const int reason=ReadField(p->plan,input_plan::ReasonId);
    const bool sortInitial=(reinterpret_cast<const __gm__ RectangularArgs*>(p->qrInitial)->reserved & kRectangularNativeQrSort)!=0;
    const bool squareCompact=(m==p->k && !p->wantLong && p->probe==input_plan::Adaptive && p->k>=512);
    const bool squareGradedRight=(m==p->k && p->wantLong && p->probe==input_plan::Adaptive && p->k>=1024 && !sortInitial);
    const bool compactRefresh=input_plan::ProjectR(m,p->k,p->probe,reason) ||
                              (squareCompact && reason!=input_plan::Graded);
    const bool useRightRefresh=(m>n && !compactRefresh) ||
                               ((squareCompact || squareGradedRight) && reason==input_plan::Graded);
    const bool qIsT=p->fastQrA!=nullptr && fast_qr::CanUseFastQr(n,n,false,false);
    Address b=p->b0,left=p->l0,acc=nullptr;
    if(cap) Diagonalize<half>(&p->low,b,nullptr,n,cap,times);
    Stamp(times,Seed);
    for(int i=0;i<steps;++i) {
        if(!p->qrSeed) {
            int mode=p->products[i];
            if(mode==3) mode=(i+1==steps)?2:1;
            int at=Step0+i*5;
            Basis(p,(!i && cap)?p->low.vt:b,b,mode,!i,times,at);
            Factor(p,p->qrBasis,true,false,false,0,qIsT);
            Stamp(times,at+3);
            // W^T and then Z are dead before the next projection. B alternates
            // between two compact buffers. For tall A keep its thin QR
            // factor fixed and accumulate only n-by-n transformations.
            auto next=b==p->b0?p->b1:p->b0;
            if(i || useRightRefresh) Product(p,p->q,b,next,n,n,n,!qIsT,true);
            b=next;
            if(m==n && !squareCompact && ((!useRightRefresh && !i) || (i && p->wantLong))) {
                auto dst=left==p->l0?p->l1:p->l0;
                Product(p,left,p->q,dst,n,n,n,false,!qIsT);
                left=dst;
            } else if(m>n && (i || compactRefresh) && p->wantLong) {
                auto dst=acc==p->z0?p->z1:p->z0;
                if(acc) Product(p,p->q,acc,dst,n,n,n,!qIsT,true);
                else {
                    Layout(p->q,dst,n,n,n,n,!qIsT,0);
                    DeviceBarrier();
                }
                acc=dst;
            }
            Stamp(times,at+4);
        }
        if(i==0) {
            if(!useRightRefresh) {
                // A=Q0 R0, B=Q1^T R0 (compactRefresh) or L^T A (full square).
                // On compactRefresh, Q1^T R0 stays in R0 coordinates (localR=true).
                Refresh(p,compactRefresh?p->q:left,compactRefresh?p->b0:p->a,b,n,
                        true,compactRefresh?!qIsT:true,compactRefresh);
            }
            else {
                Factor(p,p->qrRight,true,false,false,0,qIsT);
                Refresh(p,p->a,p->q,p->projected,m,false,false,false,!qIsT);
                Factor(p,p->qrRefresh,false,p->panel);
                if(!p->qrSeed) {
                    if(p->wantLong || p->wantShort) {
                        Product(p,p->triangle,p->q,b,n,n,n,false,qIsT);
                    } else if(steps>1) {
                        // Values-only: R1 = Q1^T A V has the exact same singular values
                        // and Gram R1 R1^T as Q1^T A; copy out of w before next Basis.
                        Layout(p->triangle,b,n,n,n,n,false,0);
                        DeviceBarrier();
                    } else {
                        b=p->triangle;
                    }
                }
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
        Stamp(times,Prepared);
        const float gain=input_vector::Power(input_vector::Exponent(magnitude));
        if(p->probe==input_plan::Adaptive && p->steps<0 && p->cap<0 && !p->high.fixed &&
           ReadField(p->plan,input_plan::ReasonId)==input_plan::Graded) {
            union { int bits; float value; } score;
            score.bits=ReadField(p->plan,input_plan::Score);
            if(score.value>=0.9999f*p->k) {
#ifdef __DAV_C220_VEC__
                RankOne().Run(p,gain,times);
#endif
                DeviceBarrier();
                if(ReadField(p->parts,rankVote)) {
                    Mark(times,OuterProduct,1);
                    Mark(times,Completed,paco::version);
                    Stamp(times,End);
                    DeviceBarrier();
                    continue;
                }
            }
        }
        // Graded inputs using right-refresh overwrite l0 via qrRefresh;
        // skip computing the dead Q0 during qrInitial.
        const bool sortInitial=(reinterpret_cast<const __gm__ RectangularArgs*>(p->qrInitial)->reserved & kRectangularNativeQrSort)!=0;
        const bool skipInitialQ = p->probe == input_plan::Adaptive &&
            ReadField(p->plan,input_plan::ReasonId) == input_plan::Graded &&
            (p->m > p->k || (p->m == p->k && p->wantLong && p->k >= 1024 && !sortInitial));
        Factor(p,p->qrInitial,false,p->panel,skipInitialQ);
        // The gate must depend only on immutable launch fields: the head
        // will update the plan before every AIC has reached the barrier.
        if(input_plan::ProjectR(p->m,p->k,p->probe) ||
           (p->m==p->k && !p->wantLong && p->probe==input_plan::Adaptive && p->k>=512))
            CheckPivots(p);
        Stamp(times,Initial);
        const int cap=p->cap<0?ReadField(p->plan,input_plan::Cap):p->cap;
        int steps=p->steps<0?ReadField(p->plan,input_plan::Steps):p->steps;
        // Every AIC and AIV reads the same plan after PrepareSolve's MIX
        // barrier. This condition is uniform, including the repeat path.
        if(!cap && steps==1 && p->steps<0 && input_plan::DirectAfterQr(
               p->m,p->k,p->steps,p->cap,ReadField(p->plan,input_plan::ReasonId)))
            steps=0;
        SolveOne(p,times,steps,cap,gain);
        DeviceBarrier();
    }
}
