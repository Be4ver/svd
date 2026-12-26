#pragma once
#ifdef __DAV_C220_VEC__
namespace cgesvdj {
template<class T> class ComplexBlockVector {
    static constexpr int d=64,n=d/2,area=d*d,half=area/2;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    Plan p;
    LocalTensor<float> gr,gi,rr,ri,tr,ti,w,cs,sr,si,params;
    LocalTensor<uint32_t> transpose,rowMap,bothMap,alphaIdx,betaIdx,gammaIdx;
    LocalTensor<uint8_t> activeMask,signMask;
    LocalTensor<uint8_t> fullMask,crossMask;
    GlobalTensor<float> scratch;
    GlobalTensor<int64_t> lanes;
    bool cross=false;
    float tolerance;
    __aicore__ inline bool Active() {
        Gather(params,gr,alphaIdx,0,n); Gather(params[n],gr,betaIdx,0,n);
        const float floorSquared=p->floorSquared, toleranceSquared=tolerance*tolerance;
        // Diagonal factors below the accepted numerical floor are excluded
        // by setting their threshold above any valid normalized product.
        CompareScalar(activeMask,params,floorSquared,CMPMODE::GT,uint64_t(64),1,{1,1,8,8});
        Select(params,activeMask,params,1e30f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(d),1,{1,1,1,8,8,8});
        Brcb(tr,params,d/8,{1,8}); Brcb(ti,tr,d,{1,8});
        Gather(tr,ti,transpose,0,area); Mul(w,tr,ti,area); Muls(w,w,toleranceSquared,area);
        Mul(rr,gr,gr,area); Mul(ri,gi,gi,area); Add(rr,rr,ri,area); Sub(rr,rr,w,area);
        Select(rr,cross?crossMask:fullMask,rr,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,area);
        ReduceMax(params[1088],rr,w,area,false);
        PipeBarrier<PIPE_ALL>();
        return params.GetValue(1088)>0.f;
    }
    // Active() leaves |Gij|^2 minus the squared threshold in rr, masked
    // to the cross block. A matching of disjoint pivots needs just one
    // layer of independent complex Givens rotations. Any change invalidates
    // both row versions, so new correlations are checked on later sweeps.
    // Use the existing 64x64 work plane for the bitset before Q is formed.
    __aicore__ inline bool DisjointRotations() {
        auto bits=tr.ReinterpretCast<uint8_t>();
        CompareScalar(bits,rr,0.f,CMPMODE::GT,area);
        PipeBarrier<PIPE_ALL>();
        auto rows=bits.ReinterpretCast<uint64_t>();
        uint64_t used=0;
        int count=0;
        for(int i=0;i<n;++i) {
            const uint64_t a=rows.GetValue(i);
            if(!a) continue;
            if((a&(a-1)) || (used&a) || ++count>12) return false;
            used|=a;
        }
        if(!count) return false;
        Duplicate(rr,0.f,area); Duplicate(ri,0.f,area);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<d;++i) rr.SetValue(i*d+i,1.f);
        for(int i=0;i<n;++i) {
            const uint64_t a=rows.GetValue(i);
            if(!a) continue;
            const int j=63-ScalarCountLeadingZero(a);
            const float re=gr.GetValue(i*d+j), im=gi.GetValue(i*d+j);
            const float aa=gr.GetValue(i*d+i),bb=gr.GetValue(j*d+j);
            const float m=sqrt(re*re+im*im), delta=0.5f*(bb-aa);
            // The squared prefilter can differ at a rounding boundary.
            // Defer the entire tile to Angles() in that case.
            if(aa<=p->floorSquared || bb<=p->floorSquared || !(m>tolerance*sqrt(aa*bb)+1e-30f)) {
                PipeBarrier<PIPE_ALL>();
                return false;
            }
            const float scale=max(1e-30f,max(abs(delta),m));
            const float small=min(abs(delta),m)/scale;
            const float t=(delta<0?-m:m)/(abs(delta)+scale*sqrt(1.f+small*small));
            const float c=1.f/sqrt(1.f+t*t), s=c*t/max(m,1e-30f);
            rr.SetValue(i*d+i,c); rr.SetValue(j*d+j,c);
            rr.SetValue(i*d+j,-s*re); rr.SetValue(j*d+i,s*re);
            ri.SetValue(i*d+j,-s*im); ri.SetValue(j*d+i,-s*im);
        }
        PipeBarrier<PIPE_ALL>();
        return true;
    }
    __aicore__ inline int Next(int i) {
        if(cross) return i<n?i:(i==d-1?n:i+1);
        return i==0?0:(i==1?n:(i==d-1?n-1:(i<n?i-1:i+1)));
    }
    __aicore__ inline void Maps(bool across,bool first=false) {
        cross=across;
        if(p->maps) {
            auto src=Global<uint32_t>(p->maps);
            // Static offsets are identical on every AIV. Only the two
            // permutation tables depend on the current matching mode.
            PipeBarrier<PIPE_ALL>(); // Finish Gather before reusing its UB offsets.
            if(first) DataCopy(transpose,src,area);
            DataCopy(rowMap,src[(across?3:1)*area],2*area);
            PipeBarrier<PIPE_ALL>(); // MTE2 maps are ready for Vector Gather.
            if(!first) return;
        } else {
        for(int i=0;i<d;++i) for(int j=0;j<d;++j) {
            transpose.SetValue(i*d+j,(j*d+i)*4);
            rowMap.SetValue(i*d+j,(Next(i)*d+j)*4);
            bothMap.SetValue(i*d+j,(Next(i)*d+Next(j))*4);
        }
        }
        for(int i=0;i<n;++i) {
            alphaIdx.SetValue(i,(i*d+i)*4);
            betaIdx.SetValue(i,((i+n)*d+i+n)*4);
            gammaIdx.SetValue(i,(i*d+i+n)*4);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Angles() {
        const float floorSquared=p->floorSquared;
        const BinaryRepeatParams binary{1,1,1,8,8,8};
        const UnaryRepeatParams unary{1,1,8,8};
        Gather(params,gr,alphaIdx,0,n); Gather(params[64],gr,betaIdx,0,n);
        Gather(params[128],gr,gammaIdx,0,n); Gather(params[192],gi,gammaIdx,0,n);
        Mul(params[256],params[128],params[128],uint64_t(n),1,binary);
        Mul(params[832],params[192],params[192],uint64_t(n),1,binary);
        Add(params[256],params[256],params[832],uint64_t(n),1,binary); Sqrt(params[256],params[256],uint64_t(n),1,unary);
        Maxs(params[448],params,0.f,uint64_t(n),1,unary); Maxs(params[512],params[64],0.f,uint64_t(n),1,unary);
        Mul(params[448],params[448],params[512],uint64_t(n),1,binary); Sqrt(params[448],params[448],uint64_t(n),1,unary);
        Muls(params[448],params[448],tolerance,uint64_t(n),1,unary); Adds(params[448],params[448],1e-30f,uint64_t(n),1,unary);
        Compare(activeMask,params[256],params[448],CMPMODE::GT,uint64_t(64),1,binary);
        Duplicate(params[896],1.f,uint64_t(n),1,1,8);
        Select(params[960],activeMask,params[896],0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(n),1,binary);
        CompareScalar(activeMask,params,floorSquared,CMPMODE::GT,uint64_t(64),1,unary);
        Select(params[960],activeMask,params[960],0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(n),1,binary);
        CompareScalar(activeMask,params[64],floorSquared,CMPMODE::GT,uint64_t(64),1,unary);
        Select(params[960],activeMask,params[960],0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(n),1,binary);
        Max(params[1024],params[1024],params[960],uint64_t(n),1,binary);
        CompareScalar(activeMask,params[960],0.f,CMPMODE::GT,uint64_t(64),1,unary);
        Sub(params[320],params[64],params,uint64_t(n),1,binary); Muls(params[320],params[320],0.5f,uint64_t(n),1,unary);
        Abs(params[384],params[320],uint64_t(n),1,unary);
        Max(params[448],params[384],params[256],uint64_t(n),1,binary); Maxs(params[448],params[448],1e-30f,uint64_t(n),1,unary);
        Min(params[512],params[384],params[256],uint64_t(n),1,binary); Div(params[512],params[512],params[448],uint64_t(n),1,binary);
        Mul(params[512],params[512],params[512],uint64_t(n),1,binary); Adds(params[512],params[512],1.f,uint64_t(n),1,unary);
        Sqrt(params[512],params[512],uint64_t(n),1,unary); Mul(params[512],params[512],params[448],uint64_t(n),1,binary);
        Add(params[512],params[512],params[384],uint64_t(n),1,binary); Maxs(params[512],params[512],1e-30f,uint64_t(n),1,unary);
        Div(params[576],params[256],params[512],uint64_t(n),1,binary);
        Muls(params[832],params[576],-1.f,uint64_t(n),1,unary);
        CompareScalar(signMask,params[320],0.f,CMPMODE::GE,uint64_t(64),1,unary);
        Select(params[576],signMask,params[576],params[832],SELMODE::VSEL_TENSOR_TENSOR_MODE,uint64_t(n),1,binary);
        Select(params[576],activeMask,params[576],0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(n),1,binary);
        Mul(params[640],params[576],params[576],uint64_t(n),1,binary); Adds(params[640],params[640],1.f,uint64_t(n),1,unary);
        Sqrt(params[640],params[640],uint64_t(n),1,unary); Div(params[640],params[896],params[640],uint64_t(n),1,binary);
        Mul(params[576],params[576],params[640],uint64_t(n),1,binary);
        Maxs(params[256],params[256],1e-30f,uint64_t(n),1,unary); Div(params[576],params[576],params[256],uint64_t(n),1,binary);
        Mul(params[704],params[576],params[128],uint64_t(n),1,binary); Mul(params[768],params[576],params[192],uint64_t(n),1,binary);
        // Correct the actual complex rotation norm after all FP32 divisions.
        Mul(params[320],params[640],params[640],uint64_t(n),1,binary);
        Mul(params[384],params[704],params[704],uint64_t(n),1,binary);
        Add(params[320],params[320],params[384],uint64_t(n),1,binary);
        Mul(params[384],params[768],params[768],uint64_t(n),1,binary);
        Add(params[320],params[320],params[384],uint64_t(n),1,binary);
        Muls(params[320],params[320],-0.5f,uint64_t(n),1,unary);
        Adds(params[320],params[320],1.5f,uint64_t(n),1,unary);
        Mul(params[640],params[640],params[320],uint64_t(n),1,binary);
        Mul(params[704],params[704],params[320],uint64_t(n),1,binary);
        Mul(params[768],params[768],params[320],uint64_t(n),1,binary);
        Brcb(cs,params[640],n/8,{1,8});
        Brcb(sr,params[704],n/8,{1,8}); Brcb(si,params[768],n/8,{1,8});
    }
    __aicore__ inline void Rows(LocalTensor<float> xr,LocalTensor<float> xi) {
        const BinaryRepeatParams br{1,1,0,8,8,1};
        const uint64_t mask=d;
        Mul(tr,xr,cs,mask,n,br);
        Mul(w,xr[half],sr,mask,n,br); Sub(tr,tr,w,half);
        Mul(w,xi[half],si,mask,n,br); Add(tr,tr,w,half);
        Mul(ti,xi,cs,mask,n,br);
        Mul(w,xi[half],sr,mask,n,br); Sub(ti,ti,w,half);
        Mul(w,xr[half],si,mask,n,br); Sub(ti,ti,w,half);
        Mul(tr[half],xr[half],cs,mask,n,br);
        Mul(w,xr,sr,mask,n,br); Add(tr[half],tr[half],w,half);
        Mul(w,xi,si,mask,n,br); Add(tr[half],tr[half],w,half);
        Mul(ti[half],xi[half],cs,mask,n,br);
        Mul(w,xi,sr,mask,n,br); Add(ti[half],ti[half],w,half);
        Mul(w,xr,si,mask,n,br); Sub(ti[half],ti[half],w,half);
    }
public:
    __aicore__ inline ComplexBlockVector(Plan plan,bool across):p(plan) {
        pipe.InitBuffer(buffer,176*1024);
        auto z=buffer.Get<float>();
        gr=z; gi=z[area]; rr=z[2*area]; ri=z[3*area];
        tr=z[4*area]; ti=z[5*area]; w=z[6*area];
        auto idx=z.ReinterpretCast<uint32_t>();
        transpose=idx[7*area]; rowMap=idx[8*area]; bothMap=idx[9*area];
        cs=z[10*area]; sr=cs[512]; si=sr[512]; params=si[512];
        alphaIdx=idx[43904]; betaIdx=alphaIdx[64]; gammaIdx=betaIdx[64];
        activeMask=z[44160].ReinterpretCast<uint8_t>(); signMask=z[44224].ReinterpretCast<uint8_t>();
        fullMask=z[44352].ReinterpretCast<uint8_t>(); crossMask=z[44480].ReinterpretCast<uint8_t>();
        auto fm=fullMask.ReinterpretCast<uint64_t>(),cm=crossMask.ReinterpretCast<uint64_t>();
        for(int i=0;i<d;++i) {
            fm.SetValue(i,~(uint64_t(1)<<i));
            cm.SetValue(i,i<n?uint64_t(0xffffffff00000000):uint64_t(0x00000000ffffffff));
        }
        scratch=Global<float>(p->scratch); lanes=Global<int64_t>(p->lanes);
        tolerance=p->tolerance;
        Maps(across,true);
    }
    __aicore__ inline void SetCoarse(bool coarse) {
        // A 1e-2 cutoff omits many correlations at h=8192. Keep the
        // tentative rotation threshold close to half storage precision.
        if constexpr(sizeof(T)==2) tolerance=1e-3f;
        else tolerance=coarse?max(p->tolerance,p->coarseTolerance):p->tolerance;
    }
    __aicore__ inline int Rotations(int sweep,int matching,bool checkOnly,int only=-1) {
        // The first matching also refines each diagonal block. Later
        // matchings visit the cross block only. The final check visits all.
        const bool across=matching>0 && !checkOnly;
        if(across!=cross) Maps(across);
        int active=0;
        const int count=p->kp/64;
        const int first=only>=0?only:int(GetBlockIdx()),last=only>=0?only+1:count;
        for(int pair=first;pair<last;pair+=2*p->cores) {
            const int offset=pair*6*area;
            const bool separateFlag=!(p->reserved2&kLargePipeline);
            if(separateFlag && Read(lanes,(2*p->cores+pair)*8)<0) continue;
            DataCopy(gr,scratch[offset],area);
            DataCopy(tr,scratch[offset+2*area],area);
            PipeBarrier<PIPE_ALL>();
            Gather(ti,tr,transpose,0,area); Sub(gi,tr,ti,area);
            if(!Active()) {
                if(separateFlag) Write(lanes,(2*p->cores+pair)*8,0);
                continue;
            }
            bool changed=(p->reserved2&kLargePipeline) && cross && !checkOnly && DisjointRotations();
            if(!changed) {
                Duplicate(rr,0.f,area); Duplicate(ri,0.f,area);
                Duplicate(params[1024],0.f,n);
                PipeBarrier<PIPE_ALL>();
                for(int j=0;j<d;++j) rr.SetValue(j*d+j,1.f);
                PipeBarrier<PIPE_ALL>();
                // Each complete local schedule restores row order. Extra passes
                // reuse the same UB Gram and accumulated Q. Shared ownership and
                // the single ROTATION_READY publication are unchanged.
                const int localPasses=checkOnly?1:1+int((p->reserved2>>8)&3u);
                for(int pass=0;pass<localPasses;++pass)
                for(int round=0;round<(cross?n:d-1);++round) {
                    Angles();
                    if((p->reserved2&1u) && sweep==0 && pair==0 && round<8) {
                        PipeBarrier<PIPE_ALL>();
                        DataCopy(Global<float>(p->product)[round*1152],params,1152);
                        PipeBarrier<PIPE_ALL>();
                    }
                    if(!checkOnly) {
                        Rows(rr,ri); Gather(rr,tr,rowMap,0,area); Gather(ri,ti,rowMap,0,area);
                        // Only Q is consumed after the last local rotation.
                        if(round==(cross?n:d-1)-1 && pass+1==localPasses) continue;
                        Rows(gr,gi); Gather(gr,tr,transpose,0,area); Gather(gi,ti,transpose,0,area); Muls(gi,gi,-1.f,area);
                        Rows(gr,gi); Gather(gr,tr,bothMap,0,area); Gather(gi,ti,bothMap,0,area);
                    } else {
                        Gather(tr,gr,bothMap,0,area); Gather(ti,gi,bothMap,0,area);
                        Adds(gr,tr,0.f,area); Adds(gi,ti,0.f,area);
                    }
                }
                WholeReduceMax(params[1088],params[1024],uint64_t(n),1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
                PipeBarrier<PIPE_ALL>();
                changed=params.GetValue(1088)>0;
            }
            active+=changed?1:0;
            if(separateFlag) Write(lanes,(2*p->cores+pair)*8,changed?1:0);
            if(changed && !checkOnly) {
                // Restore each accumulated row norm before Cube applies Q.
                Mul(w,rr,rr,area); Mul(tr,ri,ri,area); Add(w,w,tr,area);
                WholeReduceSum(params,w,d,d,1,1,d/8);
                Adds(params[128],params,0.f,d);
                Sqrt(params,params,d); Duplicate(params[64],1.f,d); Div(params,params[64],params,d);
                Mul(params[192],params,params,d); Mul(params[192],params[192],params[128],d);
                Muls(params[192],params[192],-0.5f,d); Adds(params[192],params[192],1.5f,d);
                Mul(params,params,params[192],d);
                Brcb(tr,params,d/8,{1,8});
                Mul(rr,rr,tr,uint64_t(d),d,{1,1,0,8,8,1});
                Mul(ri,ri,tr,uint64_t(d),d,{1,1,0,8,8,1});
                Muls(ti,ri,-1.f,area);
                if constexpr(sizeof(T)==2) {
                    // The local Gram is dead. Pack all three rotation planes
                    // into its UB storage before MTE3 publishes this pair.
                    auto q=gr.ReinterpretCast<T>();
                    auto neg=gi.ReinterpretCast<T>();
                    Cast(q,rr,RoundMode::CAST_RINT,area);
                    Cast(q[area],ri,RoundMode::CAST_RINT,area);
                    Cast(neg,ti,RoundMode::CAST_RINT,area);
                    PipeBarrier<PIPE_ALL>();
                    auto out=Global<T>(p->scratch)[2*(offset+3*area)];
                    DataCopy(out,q,2*area);
                    DataCopy(out[2*area],neg,area);
                } else {
                    PipeBarrier<PIPE_ALL>();
                    DataCopy(scratch[offset+3*area],rr,area);
                    DataCopy(scratch[offset+4*area],ri,area);
                    DataCopy(scratch[offset+5*area],ti,area);
                }
                PipeBarrier<PIPE_ALL>();
            }
        }
        return active;
    }
};
}
#endif
