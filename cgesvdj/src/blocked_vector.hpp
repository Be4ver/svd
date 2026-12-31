#pragma once
#ifdef __DAV_C220_VEC__
namespace cgesvdj {
template<class T> class ComplexBlockVector {
    static constexpr int d=64,n=d/2,area=d*d,half=area/2,quad=n*n;
    // Normalized complex input has ||A||_F^2 <= 2^27. An exact binary
    // scale leaves ample room for squaring even the largest Gram entry
    // and protects near-floor pivots against FP32 denormal flushing.
    static constexpr float boost=0x1p16f;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    Plan p;
    LocalTensor<float> gr,gi,rr,ri,tr,ti,w,cs,sr,si,params;
    LocalTensor<uint32_t> transpose,crossMap,bothMap,alphaIdx,betaIdx,gammaIdx,diag32Idx;
    LocalTensor<uint8_t> activeMask,signMask;
    LocalTensor<uint8_t> fullMask,crossMask;
    GlobalTensor<float> scratch;
    GlobalTensor<int64_t> lanes;
    bool cross=false;
    float tolerance;
    // The cached diagonal blocks already contain the common power-of-two
    // scale. The row epoch protects them until both operands have been read.
    __aicore__ inline int Diagonal(int row) {
        return (p->kp/d)*6*area+row*(2*quad);
    }
    __aicore__ inline void SaveDiagonals(int pair,int encoded) {
        const auto rows=svd_pairs::Large(pair,encoded,p->kp/n,p->reserved2&kCompactBand);
        const DataCopyParams rect{n,n/8,n/8,0};
        const int a=Diagonal(rows.a),b=Diagonal(rows.b);
        DataCopy(scratch[a],gr,rect); DataCopy(scratch[a+quad],gi,rect);
        DataCopy(scratch[b],gr[half+n],rect); DataCopy(scratch[b+quad],gi[half+n],rect);
        PipeBarrier<PIPE_ALL>();
    }
    // Fast early-exit for cached cross-Gram pairs: load only the 3x32x32 cross
    // block and the two 32x32 real diagonal blocks, test the 32x32 cross block
    // directly, and skip loading gi[a]/gi[b] plus 64x64 scatter/transpose on
    // inactive pairs (the common case on late sweeps).
    __aicore__ inline bool LoadCrossAndCheckActive(int pair,int encoded,int offset) {
        const auto rows=svd_pairs::Large(pair,encoded,p->kp/n,p->reserved2&kCompactBand);
        const int a=Diagonal(rows.a),b=Diagonal(rows.b);
        DataCopy(rr,scratch[offset],3*quad);
        DataCopy(w,scratch[a],quad);
        DataCopy(w[quad],scratch[b],quad);
        PipeBarrier<PIPE_ALL>();
        Sub(ri,rr[quad],rr[2*quad],quad);
        Muls(ri,ri,boost,quad); Muls(rr,rr,boost,quad);
        Gather(params,w,diag32Idx,0,n);
        Gather(params[n],w[quad],diag32Idx,0,n);
        const float floorSquared=p->floorSquared*boost, toleranceSquared=tolerance*tolerance;
        CompareScalar(activeMask,params,floorSquared,CMPMODE::GT,uint64_t(64),1,{1,1,8,8});
        Select(params,activeMask,params,1e30f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(d),1,{1,1,1,8,8,8});
        // Check 32x32 upper-right cross excess: rr^2 + ri^2 - tol^2 * alpha[i] * beta[j].
        Brcb(tr,params,n/8,{1,8});
        Mul(ti,params[n],tr,uint64_t(n),n,{1,1,0,4,0,1});
        Muls(ti,ti,toleranceSquared,quad);
        Mul(tr,rr,rr,quad);
        PipeBarrier<PIPE_V>();
        MulAddDst(tr,ri,ri,quad);
        PipeBarrier<PIPE_V>();
        Sub(tr,tr,ti,quad);
        ReduceMax(params[1088],tr,ti,quad,false);
        PipeBarrier<PIPE_ALL>();
        if(cross && params.GetValue(1088)<=0.f) return false;
        // Active (or full-tile check): finish loading imaginary diagonal blocks and assemble 64x64 G.
        const DataCopyParams rect{n,n/8,0,n/8};
        DataCopy(gi,scratch[a+quad],rect);
        DataCopy(gi[half+n],scratch[b+quad],rect);
        Copy(gr,w,uint64_t(n),n,{1,1,d/8,n/8});
        Copy(gr[half+n],w[quad],uint64_t(n),n,{1,1,d/8,n/8});
        Copy(gr[n],rr,uint64_t(n),n,{1,1,d/8,n/8});
        PipeBarrier<PIPE_V>();
        // Leave 32x32 cross excess in rr[0..quad-1] for DisjointRotations().
        Copy(rr,tr,uint64_t(64),quad/64,{1,1,8,8});
        PipeBarrier<PIPE_ALL>();
        Copy(gi[n],ri,uint64_t(n),n,{1,1,d/8,n/8});
        Gather(tr,gr,transpose[half],0,half);
        Gather(ti,gi,transpose[half],0,half); Muls(ti,ti,-1.f,half);
        Copy(gr[half],tr,uint64_t(n),n,{1,1,d/8,d/8});
        Copy(gi[half],ti,uint64_t(n),n,{1,1,d/8,d/8});
        return cross?true:Active();
    }
    __aicore__ inline bool Active() {
        Gather(params,gr,alphaIdx,0,n); Gather(params[n],gr,betaIdx,0,n);
        const float floorSquared=p->floorSquared*boost, toleranceSquared=tolerance*tolerance;
        // Diagonal factors below the accepted numerical floor are excluded
        // by setting their threshold above any valid normalized product.
        CompareScalar(activeMask,params,floorSquared,CMPMODE::GT,uint64_t(64),1,{1,1,8,8});
        Select(params,activeMask,params,1e30f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(d),1,{1,1,1,8,8,8});
        if(cross) {
            // Hermitian cross block: check only the 32x32 upper-right block (4x less work).
            // Leaves contiguous 32x32 excess in rr[0..quad-1] for DisjointRotations().
            Brcb(tr,params,n/8,{1,8});
            Mul(w,params[n],tr,uint64_t(n),n,{1,1,0,4,0,1});
            Muls(w,w,toleranceSquared,quad);
            Copy(tr,gr[n],uint64_t(n),n,{1,1,n/8,d/8});
            Copy(ti,gi[n],uint64_t(n),n,{1,1,n/8,d/8});
            Mul(rr,tr,tr,quad);
            PipeBarrier<PIPE_V>();
            MulAddDst(rr,ti,ti,quad);
            PipeBarrier<PIPE_V>();
            Sub(rr,rr,w,quad);
            ReduceMax(params[1088],rr,w,quad,false);
            PipeBarrier<PIPE_ALL>();
            return params.GetValue(1088)>0.f;
        }
        // Full 64x64 check: outer product of the two identical diagonal vectors.
        Brcb(tr,params,d/8,{1,8});
        Mul(w,params,tr,uint64_t(d),d,{1,1,0,8,0,1});
        Muls(w,w,toleranceSquared,area);
        Mul(rr,gr,gr,area); Mul(ri,gi,gi,area); Add(rr,rr,ri,area); Sub(rr,rr,w,area);
        Select(rr,fullMask,rr,0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,area);
        ReduceMax(params[1088],rr,w,area,false);
        PipeBarrier<PIPE_ALL>();
        return params.GetValue(1088)>0.f;
    }
    // Active() / LoadCrossAndCheckActive() leave the 32x32 cross-block excess
    // |G_{i,32+j}|^2 - tol^2*a_i*b_j in rr[0..quad-1] when cross==true.
    // A matching of disjoint pivots needs just one layer of complex Givens rotations.
    // Also reports the count of active rows so the caller enables idle-round
    // skipping only on sparse tiles (avoiding PIPE_ALL stalls on dense tiles).
    __aicore__ inline bool DisjointRotations(int& activeRows) {
        auto bits=tr.ReinterpretCast<uint8_t>();
        CompareScalar(bits,rr,0.f,CMPMODE::GT,quad);
        PipeBarrier<PIPE_ALL>();
        auto rows=bits.ReinterpretCast<uint32_t>();
        uint32_t used=0;
        int count=0, nzRows=0;
        bool canDisjoint=true;
        for(int i=0;i<n;++i) {
            const uint32_t a=rows.GetValue(i);
            if(!a) continue;
            ++nzRows;
            if(canDisjoint && ((a&(a-1)) || (used&a) || ++count>12)) canDisjoint=false;
            used|=a;
        }
        activeRows=nzRows;
        if(!canDisjoint || !count) return false;
        Identity();
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<n;++i) {
            const uint32_t a=rows.GetValue(i);
            if(!a) continue;
            const int j=n+(63-ScalarCountLeadingZero(static_cast<uint64_t>(a)));
            const float re=gr.GetValue(i*d+j), im=gi.GetValue(i*d+j);
            const float aa=gr.GetValue(i*d+i),bb=gr.GetValue(j*d+j);
            const float mag2=re*re+im*im, delta=0.5f*(bb-aa);
            // The squared prefilter can differ at a rounding boundary.
            // Defer the entire tile to Angles() in that case.
            if(aa<=p->floorSquared*boost || bb<=p->floorSquared*boost ||
               !(mag2>(tolerance*tolerance)*(aa*bb))) {
                PipeBarrier<PIPE_ALL>();
                return false;
            }
            const float factor=(delta<0?-1.f:1.f)/(abs(delta)+sqrt(delta*delta+mag2));
            const float trv=factor*re,tiv=factor*im;
            const float c=1.f/sqrt(1.f+trv*trv+tiv*tiv), s=c*factor;
            rr.SetValue(i*d+i,c); rr.SetValue(j*d+j,c);
            rr.SetValue(i*d+j,-s*re); rr.SetValue(j*d+i,s*re);
            ri.SetValue(i*d+j,-s*im); ri.SetValue(j*d+i,-s*im);
        }
        PipeBarrier<PIPE_ALL>();
        return true;
    }
    __aicore__ inline int Next(int i) {
        return i==0?0:(i==1?n:(i==d-1?n-1:(i<n?i-1:i+1)));
    }
    __aicore__ inline void Maps(bool across) {
        cross=across;
        if(p->maps) {
            // Keep transpose, dense and full 64x64 cross permutations together.
            auto src=Global<uint32_t>(p->maps);
            DataCopy(transpose,src,area);
            DataCopy(bothMap,src[area],area);
            DataCopy(crossMap,src[2*area],area);
        } else {
            for(int i=0;i<d;++i) {
                const int crow=i<n?i:(i==d-1?n:i+1);
                for(int j=0;j<d;++j) {
                    const int ix=i*d+j;
                    transpose.SetValue(ix,(j*d+i)*4);
                    bothMap.SetValue(ix,(Next(i)*d+Next(j))*4);
                    const int ccol=j<n?j:(n+(j-n+1)%n);
                    crossMap.SetValue(ix,(crow*d+ccol)*4);
                }
            }
        }
        for(int i=0;i<n;++i) {
            alphaIdx.SetValue(i,(i*d+i)*4);
            betaIdx.SetValue(i,((i+n)*d+i+n)*4);
            gammaIdx.SetValue(i,(i*d+i+n)*4);
            diag32Idx.SetValue(i,(i*n+i)*4);
        }
        PipeBarrier<PIPE_ALL>();
    }
    // When checkIdle==true, returns false if every pair in this local round is
    // below threshold so the caller skips trig, Q, and G updates completely.
    __aicore__ inline bool Angles(bool checkIdle=false) {
        const float floorSquared=p->floorSquared*boost;
        const BinaryRepeatParams binary{1,1,1,8,8,8};
        const UnaryRepeatParams unary{1,1,8,8};
        Gather(params,gr,alphaIdx,0,n); Gather(params[64],gr,betaIdx,0,n);
        Gather(params[128],gr,gammaIdx,0,n); Gather(params[192],gi,gammaIdx,0,n);
        Mul(params[256],params[128],params[128],uint64_t(n),1,binary);
        Mul(params[832],params[192],params[192],uint64_t(n),1,binary);
        Add(params[256],params[256],params[832],uint64_t(n),1,binary);
        // Same squared test as Active(). Both diagonals are independently
        // masked against the numerical floor below.
        Mul(params[448],params,params[64],uint64_t(n),1,binary);
        Muls(params[448],params[448],tolerance*tolerance,uint64_t(n),1,unary);
        Compare(activeMask,params[256],params[448],CMPMODE::GT,uint64_t(64),1,binary);
        Duplicate(params[896],1.f,uint64_t(n),1,1,8);
        Select(params[960],activeMask,params[896],0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(n),1,binary);
        CompareScalar(activeMask,params,floorSquared,CMPMODE::GT,uint64_t(64),1,unary);
        Select(params[960],activeMask,params[960],0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(n),1,binary);
        CompareScalar(activeMask,params[64],floorSquared,CMPMODE::GT,uint64_t(64),1,unary);
        Select(params[960],activeMask,params[960],0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(n),1,binary);
        Max(params[1024],params[1024],params[960],uint64_t(n),1,binary);
        if(checkIdle) {
            WholeReduceMax(params[1120],params[960],uint64_t(n),1,1,1,8,ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_ALL>();
            if(params.GetValue(1120)==0.f) return false;
        }
        CompareScalar(activeMask,params[960],0.f,CMPMODE::GT,uint64_t(64),1,unary);
        Sub(params[320],params[64],params,uint64_t(n),1,binary); Muls(params[320],params[320],0.5f,uint64_t(n),1,unary);
        Abs(params[384],params[320],uint64_t(n),1,unary);
        // Form the complex tangent directly. Keep exact FP32 Div here because
        // |delta| + hypot spans many orders of magnitude after boost scaling.
        Mul(params[512],params[320],params[320],uint64_t(n),1,binary);
        Add(params[512],params[512],params[256],uint64_t(n),1,binary);
        Sqrt(params[512],params[512],uint64_t(n),1,unary);
        Add(params[512],params[512],params[384],uint64_t(n),1,binary); Maxs(params[512],params[512],1e-30f,uint64_t(n),1,unary);
        Div(params[576],params[896],params[512],uint64_t(n),1,binary);
        Muls(params[832],params[576],-1.f,uint64_t(n),1,unary);
        CompareScalar(signMask,params[320],0.f,CMPMODE::GE,uint64_t(64),1,unary);
        Select(params[576],signMask,params[576],params[832],SELMODE::VSEL_TENSOR_TENSOR_MODE,uint64_t(n),1,binary);
        Select(params[576],activeMask,params[576],0.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,uint64_t(n),1,binary);
        Mul(params[704],params[576],params[128],uint64_t(n),1,binary); Mul(params[768],params[576],params[192],uint64_t(n),1,binary);
        Mul(params[640],params[704],params[704],uint64_t(n),1,binary);
        Mul(params[832],params[768],params[768],uint64_t(n),1,binary);
        Add(params[640],params[640],params[832],uint64_t(n),1,binary);
        Adds(params[640],params[640],1.f,uint64_t(n),1,unary);
        if constexpr(sizeof(T)==2) {
            Rsqrt(params[640],params[640],uint64_t(n),1,unary);
        } else {
            Sqrt(params[640],params[640],uint64_t(n),1,unary);
            Div(params[640],params[896],params[640],uint64_t(n),1,binary);
        }
        Mul(params[704],params[704],params[640],uint64_t(n),1,binary);
        Mul(params[768],params[768],params[640],uint64_t(n),1,binary);
        // Correct the actual complex rotation norm to full FP32 precision.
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
        // Duplicate c into params[640..703] for full-width mask=64 cosine Muls in Columns().
        Copy(params[640+n],params[640],uint64_t(n),1,{1,1,8,8});
        Brcb(cs,params[640],n/8,{1,8});
        Brcb(sr,params[704],n/8,{1,8}); Brcb(si,params[768],n/8,{1,8});
        // Each 512-word coefficient buffer has room for the positive
        // and negative broadcasts. Reuse them in both row updates.
        Muls(params[384],params[704],-1.f,uint64_t(n),1,unary);
        Muls(params[448],params[768],-1.f,uint64_t(n),1,unary);
        Brcb(sr[8*n],params[384],n/8,{1,8}); Brcb(si[8*n],params[448],n/8,{1,8});
        return true;
    }
    __aicore__ inline void Rows(LocalTensor<float> xr,LocalTensor<float> xi) {
        const BinaryRepeatParams br{1,1,0,8,8,1};
        const uint64_t mask=d;
        Mul(tr,xr,cs,mask,n,br);
        Mul(ti,xi,cs,mask,n,br);
        Mul(tr[half],xr[half],cs,mask,n,br);
        Mul(ti[half],xi[half],cs,mask,n,br);
        MulAddDst(tr,xr[half],sr[8*n],mask,n,br);
        MulAddDst(ti,xi[half],sr[8*n],mask,n,br);
        MulAddDst(tr[half],xr,sr,mask,n,br);
        MulAddDst(ti[half],xi,sr,mask,n,br);
        MulAddDst(tr,xi[half],si,mask,n,br);
        MulAddDst(ti,xr[half],si[8*n],mask,n,br);
        MulAddDst(tr[half],xi,si,mask,n,br);
        MulAddDst(ti[half],xr,si[8*n],mask,n,br);
    }
    // Apply cross round s directly to Q in canonical row order (row i pairs
    // with row 32 + (i+s)%32). Interleaving all 64 rows across the 3 phases
    // maintains >= 66-cycle RAW distance with zero PIPE_V barriers, and pointer
    // swapping rr<->tr, ri<->ti eliminates both 64-row copies completely.
    __aicore__ inline void ApplyCrossQ(int s) {
        const BinaryRepeatParams br{1,1,0,8,8,1};
        const uint64_t mask=d;
        const int lenA=n-s, b0=(n+s)*d, a1=lenA*d, c1=lenA*8;
        // Phase 1: cosine terms for all 64 rows (upper half contiguous, lower half split).
        Mul(tr,rr,cs,mask,n,br);
        Mul(ti,ri,cs,mask,n,br);
        Mul(tr[b0],rr[b0],cs,mask,lenA,br);
        Mul(ti[b0],ri[b0],cs,mask,lenA,br);
        if(s>0) {
            Mul(tr[half],rr[half],cs[c1],mask,s,br);
            Mul(ti[half],ri[half],cs[c1],mask,s,br);
        }
        // Phase 2: real-sine terms for all 64 rows.
        MulAddDst(tr,rr[b0],sr[8*n],mask,lenA,br);
        MulAddDst(ti,ri[b0],sr[8*n],mask,lenA,br);
        MulAddDst(tr[b0],rr,sr,mask,lenA,br);
        MulAddDst(ti[b0],ri,sr,mask,lenA,br);
        if(s>0) {
            MulAddDst(tr[a1],rr[half],sr[8*n+c1],mask,s,br);
            MulAddDst(ti[a1],ri[half],sr[8*n+c1],mask,s,br);
            MulAddDst(tr[half],rr[a1],sr[c1],mask,s,br);
            MulAddDst(ti[half],ri[a1],sr[c1],mask,s,br);
        }
        // Phase 3: imag-sine terms for all 64 rows.
        MulAddDst(tr,ri[b0],si,mask,lenA,br);
        MulAddDst(ti,rr[b0],si[8*n],mask,lenA,br);
        MulAddDst(tr[b0],ri,si,mask,lenA,br);
        MulAddDst(ti[b0],rr,si[8*n],mask,lenA,br);
        if(s>0) {
            MulAddDst(tr[a1],ri[half],si[c1],mask,s,br);
            MulAddDst(ti[a1],rr[half],si[8*n+c1],mask,s,br);
            MulAddDst(tr[half],ri[a1],si[c1],mask,s,br);
            MulAddDst(ti[half],rr[a1],si[8*n+c1],mask,s,br);
        }
        auto rtmp=rr, itmp=ri;
        rr=tr; ri=ti; tr=rtmp; ti=itmp;
    }
    // The same off-diagonal mask used by Active sets every diagonal
    // in one instruction. No 64 scalar stores or scalar/vector handoff.
    __aicore__ inline void Identity() {
        Duplicate(ri,0.f,area);
        Select(rr,fullMask,ri,1.f,SELMODE::VSEL_TENSOR_SCALAR_MODE,area);
    }
    // Used only for full (cross==false) local sweeps.
    __aicore__ inline void Advance(LocalTensor<float> dst,LocalTensor<float> src) {
        Copy(dst,src,uint64_t(d),1,{1,1,8,8});
        Copy(dst[d],src[half],uint64_t(d),1,{1,1,8,8});
        Copy(dst[2*d],src[d],uint64_t(d),n-2,{1,1,8,8});
        Copy(dst[half],src[half+d],uint64_t(d),n-1,{1,1,8,8});
        Copy(dst[area-d],src[half-d],uint64_t(d),1,{1,1,8,8});
    }
    // Single-instruction full 64x64 Gram permutation for both cross and dense modes.
    __aicore__ inline void AdvanceGram(LocalTensor<float> dst,LocalTensor<float> src) {
        Gather(dst,src,cross?crossMap:bothMap,0,area);
    }
    // T=Q G is in tr/ti. Multiply on the right by Q^H directly, using
    // the unbroadcast coefficients and swapping the two imaginary signs.
    // Full-width mask=64 cosine Muls halve the first two instructions.
    __aicore__ inline void Columns() {
        const BinaryRepeatParams col{1,1,1,8,8,0};
        const uint64_t mask=n;
        auto c=params[640],r=params[704],i=params[768],nr=params[384],ni=params[448];
        Mul(gr,tr,c,uint64_t(d),d,col);
        Mul(gi,ti,c,uint64_t(d),d,col);
        MulAddDst(gr,tr[n],nr,mask,d,col);
        MulAddDst(gi,ti[n],nr,mask,d,col);
        MulAddDst(gr[n],tr,r,mask,d,col);
        MulAddDst(gi[n],ti,r,mask,d,col);
        MulAddDst(gr,ti[n],ni,mask,d,col);
        MulAddDst(gi,tr[n],i,mask,d,col);
        MulAddDst(gr[n],ti,ni,mask,d,col);
        MulAddDst(gi[n],tr,i,mask,d,col);
        AdvanceGram(tr,gr); AdvanceGram(ti,gi);
        auto rtmp=gr,itmp=gi;
        gr=tr; gi=ti; tr=rtmp; ti=itmp;
    }
public:
    __aicore__ inline ComplexBlockVector(Plan plan,bool across):p(plan) {
        pipe.InitBuffer(buffer,176*1024);
        auto z=buffer.Get<float>();
        gr=z; gi=z[area]; rr=z[2*area]; ri=z[3*area];
        tr=z[4*area]; ti=z[5*area]; w=z[6*area];
        auto idx=z.ReinterpretCast<uint32_t>();
        transpose=idx[7*area]; crossMap=idx[8*area]; bothMap=idx[9*area];
        cs=z[10*area]; sr=cs[512]; si=sr[512]; params=si[512];
        alphaIdx=idx[43904]; betaIdx=alphaIdx[64]; gammaIdx=betaIdx[64]; diag32Idx=gammaIdx[64];
        activeMask=z[44160].ReinterpretCast<uint8_t>(); signMask=z[44224].ReinterpretCast<uint8_t>();
        fullMask=z[44352].ReinterpretCast<uint8_t>(); crossMask=z[44480].ReinterpretCast<uint8_t>();
        auto fm=fullMask.ReinterpretCast<uint64_t>(),cm=crossMask.ReinterpretCast<uint64_t>();
        for(int i=0;i<d;++i) {
            fm.SetValue(i,~(uint64_t(1)<<i));
            cm.SetValue(i,i<n?uint64_t(0xffffffff00000000):uint64_t(0x00000000ffffffff));
        }
        scratch=Global<float>(p->scratch); lanes=Global<int64_t>(p->lanes);
        tolerance=p->tolerance;
        Maps(across);
    }
    __aicore__ inline void SetCoarse(bool coarse) {
        // A 1e-2 cutoff omits many correlations at h=8192. Keep the
        // tentative rotation threshold close to half storage precision.
        if constexpr(sizeof(T)==2) tolerance=1e-3f;
        else tolerance=coarse?max(p->tolerance,p->coarseTolerance):p->tolerance;
    }
    __aicore__ inline int Rotations(int sweep,int matching,bool checkOnly,int only=-1,int request=0,int encoded=0) {
        // The first matching also refines each diagonal block. Later
        // matchings visit the cross block only. The final check visits all.
        const bool across=matching>0 && !checkOnly;
        cross=across;
        int active=0;
        const int count=p->kp/64;
        const int first=only>=0?only:int(GetBlockIdx()),last=only>=0?only+1:count;
        for(int pair=first;pair<last;pair+=2*p->cores) {
            const int offset=pair*6*area;
            const bool separateFlag=!(p->reserved2&kLargePipeline);
            if(separateFlag && Read(lanes,(2*p->cores+pair)*8)<0) continue;
            bool isActive=false;
            if(request==kCrossGram) {
                isActive=LoadCrossAndCheckActive(pair,encoded,offset);
            } else {
                DataCopy(gr,scratch[offset],area);
                DataCopy(tr,scratch[offset+2*area],area);
                PipeBarrier<PIPE_ALL>();
                Gather(ti,tr,transpose,0,area); Sub(gi,tr,ti,area);
                Muls(gr,gr,boost,area); Muls(gi,gi,boost,area);
                isActive=Active();
            }
            if(!isActive) {
                if(request==kSaveDiagonal) SaveDiagonals(pair,encoded);
                if(request) return kCached;
                if(separateFlag) Write(lanes,(2*p->cores+pair)*8,0);
                continue;
            }
            // In a read-only pass Active has tested every off-diagonal
            // against exactly the same squared threshold as Angles.
            int activeRows=n;
            bool changed=checkOnly;
            if(!changed && sizeof(T)==4 && cross) changed=DisjointRotations(activeRows);
            if(!changed) {
                Identity();
                Duplicate(params[1024],0.f,n);
                // Each complete local schedule restores row order. Extra passes
                // reuse the same UB Gram and accumulated Q. Shared ownership and
                // the single ROTATION_READY publication are unchanged.
                const int localPasses=1+int((p->reserved2>>8)&3u);
                const int rounds=cross?n:d-1;
                const bool dumpDebug=(p->reserved2&1u)!=0 && sweep==0 && pair==0;
                // Only check for idle rounds on sparse FP32 cross tiles; dense
                // tiles and FP16 seed avoid 32 PIPE_ALL stalls per tile.
                const bool checkIdle=(sizeof(T)==4) && cross && activeRows<18;
                for(int pass=0;pass<localPasses;++pass)
                for(int round=0;round<rounds;++round) {
                    const bool force=dumpDebug && round<8;
                    const bool hasActive=Angles(checkIdle && !force);
                    if(force) {
                        PipeBarrier<PIPE_ALL>();
                        DataCopy(Global<float>(p->product)[round*1152],params,1152);
                        PipeBarrier<PIPE_ALL>();
                    }
                    const bool lastRound=(round==rounds-1 && pass+1==localPasses);
                    if(cross) {
                        if(hasActive) ApplyCrossQ(round);
                        if(lastRound) continue;
                        if(hasActive) {
                            Rows(gr,gi); Columns();
                        } else {
                            AdvanceGram(tr,gr); AdvanceGram(ti,gi);
                            auto rtmp=gr,itmp=gi;
                            gr=tr; gi=ti; tr=rtmp; ti=itmp;
                        }
                    } else {
                        Rows(rr,ri); Advance(rr,tr); Advance(ri,ti);
                        if(lastRound) continue;
                        Rows(gr,gi); Columns();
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
                if constexpr(sizeof(T)==2) {
                    Rsqrt(params,params,d);
                } else {
                    Adds(params[128],params,0.f,d);
                    Sqrt(params,params,d); Duplicate(params[64],1.f,d); Div(params,params[64],params,d);
                    Mul(params[192],params,params,d); Mul(params[192],params[192],params[128],d);
                    Muls(params[192],params[192],-0.5f,d); Adds(params[192],params[192],1.5f,d);
                    Mul(params,params,params[192],d);
                }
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
