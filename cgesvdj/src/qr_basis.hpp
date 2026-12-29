#pragma once
#include "qr_reference/factor.hpp"

namespace cgesvdj {
// product holds column-major [H I], each complex plane has 2*kp*kp
// values. QR overwrites the second half with Q^H. AIV transposes this
// half to row-major Q^H in vout, and Cube applies it to B and V.
// All 20 AIC and 40 AIV endpoints join each named MixedBarrier phase.
__aicore__ inline void BasisGram(Plan p,int part,bool seeded,bool structured,bool original) {
#ifdef __DAV_C220_CUBE__
    TPipe pipe;
    const int k=p->kp,h=p->hp;
    // X is the original row view, Y its approximately diagonalized copy.
    // QR reads a column-major W=X Y^H. Store W^T=conj(Y) X^T.
    // Only the unseeded Hermitian case can reuse a transposed cross term.
    const int lp=part==1 || part==2,rp=part==1 || part==3;
    const uint64_t input=original?p->acube:p->b;
    const uint64_t left=seeded?p->product+int64_t(2)*h*k*4:input;
    const uint64_t out=part<2?p->uout+int64_t(part)*h*k*4:p->vout;
    auto x=reinterpret_cast<GM_ADDR>(left+int64_t(lp)*h*k*4);
    auto y=reinterpret_cast<GM_ADDR>(input+int64_t(rp)*h*k*4);
    auto w=reinterpret_cast<GM_ADDR>(out+(part==3?int64_t(k)*k*4:0));
    // The complex solver starts with a dense row view, so no contraction
    // panels can be elided. Only the two real self-products are symmetric.
    const bool upper=structured && !seeded && part<2;
    if(structured && k%128==0 && h%128==0) CubeProduct<128,true>().Run(pipe,x,y,w,k,k,h,upper);
    else CubeProduct<64,true>().Run(pipe,x,y,w,k,k,h,upper);
#endif
}
#ifdef __DAV_C220_VEC__
class BasisVector {
    static constexpr int d=64,area=d*d;
    TPipe pipe; TBuf<TPosition::VECCALC> work;
    LocalTensor<float> x,y,z,t; LocalTensor<uint32_t> transpose;
    Plan p;
public:
    __aicore__ inline BasisVector(Plan plan):p(plan) {
        pipe.InitBuffer(work,5*area*4);
        x=work.Get<float>(); y=x[area]; z=y[area]; t=z[area];
        transpose=t[area].ReinterpretCast<uint32_t>();
        for(int i=0;i<d;++i) for(int j=0;j<d;++j) transpose.SetValue(i*d+j,(j*d+i)*4);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Transpose(int part,bool identity,bool final) {
        const int k=p->kp,tc=k/d,kk=k*k;
        auto src=Global<float>(p->product)[(1+2*part)*kk];
        auto dst=Global<float>(p->vout)[part*kk],v=Global<float>(p->v)[part*kk];
        const DataCopyParams store{d,d/8,0,uint16_t((k-d)/8)};
        for(int id=GetBlockIdx();id<tc*tc;id+=2*p->cores) {
            const int r=id/tc*d,c=id%tc*d,to=c*k+r;
            DataCopy(x,src[r*k+c],{d,d/8,uint16_t((k-d)/8),0});
            PipeBarrier<PIPE_ALL>();
            Gather(y,x,transpose,0,area);
            PipeBarrier<PIPE_ALL>();
            // A later B transform still needs the complete Q^H.
            if(!identity || !final) DataCopy(dst[to],y,store);
            if(identity) {
                // Q^H diag(I_k,0) is Q^H with the padding columns zero.
                // On a partial tile clear the contiguous rows before Gather.
                const int keep=min(d,max(0,int(p->k)-r));
                if(keep<d) {
                    PipeBarrier<PIPE_ALL>();
                    Duplicate(x[keep*d],0.f,(d-keep)*d);
                    Gather(y,x,transpose,0,area);
                    PipeBarrier<PIPE_ALL>();
                }
                DataCopy(v[to],y,store);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void Augment(bool seeded,bool structured) {
        const int k=p->kp,kk=k*k,hk=p->hp*k;
        auto real=Global<float>(p->uout),cross=Global<float>(p->vout),out=Global<float>(p->product);
        const int tc=k/d;
        for(int id=GetBlockIdx();id<tc*tc;id+=2*p->cores) {
            const int r=id/tc*d,c=id%tc*d,off=r*k+c;
            const bool mirror=structured && !seeded && r>c;
            const int from=mirror?c*k+r:off;
            DataCopy(x,real[from],{d,d/8,uint16_t((k-d)/8),0});
            DataCopy(y,real[hk+from],{d,d/8,uint16_t((k-d)/8),0});
            PipeBarrier<PIPE_ALL>(); Add(z,x,y,area); PipeBarrier<PIPE_ALL>();
            if(mirror) {
                Gather(t,z,transpose,0,area);
                PipeBarrier<PIPE_ALL>();
                DataCopy(out[off],t,{d,d/8,0,uint16_t((k-d)/8)});
            } else DataCopy(out[off],z,{d,d/8,0,uint16_t((k-d)/8)});
            DataCopy(x,cross[off],{d,d/8,uint16_t((k-d)/8),0});
            DataCopy(y,cross[seeded?kk+off:c*k+r],{d,d/8,uint16_t((k-d)/8),0});
            PipeBarrier<PIPE_ALL>();
            if(seeded) Sub(z,y,x,area);
            else { Gather(t,y,transpose,0,area); Sub(z,t,x,area); }
            PipeBarrier<PIPE_ALL>();
            DataCopy(out[2*kk+off],z,{d,d/8,0,uint16_t((k-d)/8)});
            Duplicate(x,0.f,area); PipeBarrier<PIPE_ALL>();
            DataCopy(out[3*kk+off],x,{d,d/8,0,uint16_t((k-d)/8)});
            if(r==c) {
                PipeBarrier<PIPE_ALL>(); // MTE3 must finish reading zeros before the real diagonal is set.
                for(int j=0;j<d;++j) x.SetValue(j*d+j,1.f);
                PipeBarrier<PIPE_ALL>();
            }
            DataCopy(out[kk+off],x,{d,d/8,0,uint16_t((k-d)/8)}); PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void OrthogonalInput(int first) {
        const int k=p->kp,kk=k*k,h=p->hp,tc=k/d;
        auto src=Global<float>(p->uout),out=Global<float>(p->product);
        // The rectangular and square QR layouts place their work
        // planes at different offsets. An unused triangular or panel
        // entry must never inherit data from the taller factorization.
        if((p->reserved2&kRectQr) && h!=k) {
            auto work=Global<float>(p->qrWork);
            const int count=QrWords(k);
            Duplicate(z,0.f,area);
            PipeBarrier<PIPE_ALL>();
            for(int start=GetBlockIdx()*area;start<count;start+=2*p->cores*area)
                DataCopy(work[start],z,min(area,count-start));
            PipeBarrier<PIPE_ALL>();
        }
        // Restrict the strong columns to the first kp rows, including
        // existing zero padding if h_logical < kp. If X=Q1 R, then
        // [Q2;0]^H U_strong = Q2^H X = 0, even for rank-deficient X.
        // [X,0,I] fits the existing product buffer for every hp >= kp.
        for(int id=GetBlockIdx();id<tc*tc;id+=2*p->cores) {
            const int col=id/tc*d,row=id%tc*d;
            const int from=col*h+row,off=col*k+row;
            const int keep=min(d,max(0,first-col));
            if(keep) {
                const DataCopyParams load{uint16_t(keep),d/8,uint16_t((h-d)/8),0};
                DataCopy(x,src[from],load);
                DataCopy(y,src[h*k+from],load);
            }
            if(keep<d) {
                Duplicate(x[keep*d],0.f,area-keep*d);
                Duplicate(y[keep*d],0.f,area-keep*d);
            }
            Duplicate(z,0.f,area); Duplicate(t,0.f,area);
            PipeBarrier<PIPE_ALL>(); // Private MTE2 loads and V clears precede S writes.
            if(row==col) for(int j=0;j<d;++j) z.SetValue(j*(d+1),1.f);
            PipeBarrier<PIPE_ALL>(); // The tile owner has completed both planes of [X,0,I].
            const DataCopyParams store{d,d/8,0,uint16_t((k-d)/8)};
            DataCopy(out[off],x,store); DataCopy(out[2*kk+off],y,store);
            DataCopy(out[kk+off],z,store); DataCopy(out[3*kk+off],t,store);
            PipeBarrier<PIPE_ALL>(); // Drain this AIV's four stores before UB reuse.
        }
    }
    __aicore__ inline void OrthogonalOutput(int first) {
        const int k=p->kp,kk=k*k,h=p->hp,tc=k/d;
        auto qr=Global<float>(p->product),dst=Global<float>(p->uout);
        // QR stores Q^H. Restore only columns [first,k_logical) of Q.
        // Columns before first must retain their original complex phases.
        for(int id=GetBlockIdx();id<(h/d)*tc;id+=2*p->cores) {
            const int r=id/tc*d,c=id%tc*d;
            const int begin=max(0,first-c),end=min(d,int(p->k)-c);
            if(begin>=end) continue;
            const int to=(c+begin)*h+r;
            if(r<k) {
                const int from=r*k+c;
                DataCopy(x,qr[kk+from],{d,d/8,uint16_t((k-d)/8),0});
                DataCopy(y,qr[3*kk+from],{d,d/8,uint16_t((k-d)/8),0});
                PipeBarrier<PIPE_ALL>(); // Both local Q^H tiles are ready for Gather.
                Gather(z,x,transpose,0,area);
                Gather(t,y,transpose,0,area);
                Muls(t,t,-1.f,area);
            } else {
                Duplicate(z,0.f,area); Duplicate(t,0.f,area);
            }
            PipeBarrier<PIPE_ALL>(); // Publish the conjugate transpose or zero extension.
            const DataCopyParams store{uint16_t(end-begin),d/8,0,uint16_t((h-d)/8)};
            DataCopy(dst[to],z[begin*d],store);
            DataCopy(dst[h*k+to],t[begin*d],store);
            PipeBarrier<PIPE_ALL>(); // Finish both stores before this AIV reuses its tile.
        }
    }
    __aicore__ inline void Merge(int which) {
        const int size=p->kp*(which?p->kp:p->hp);
        auto src=Global<float>(p->product),dst=Global<float>(which?p->v:p->b);
        for(int off=GetBlockIdx()*area;off<size;off+=2*p->cores*area) {
            const int n=min(area,size-off);
            DataCopy(x,src[off],n); DataCopy(y,src[size+off],n);
            DataCopy(z,src[2*size+off],n); DataCopy(t,src[3*size+off],n);
            PipeBarrier<PIPE_ALL>(); Sub(x,x,y,n); Add(z,z,t,n); PipeBarrier<PIPE_ALL>();
            DataCopy(dst[off],x,n); DataCopy(dst[size+off],z,n); PipeBarrier<PIPE_ALL>();
        }
    }
};
#endif
// The same Householder implementation factors either [W I] or the
// rectangular input itself. Both use all 20 AIC and 40 AIV endpoints.
__aicore__ inline void AugmentedQr(Plan p,bool rectangular=false,int limit=0) {
    const int k=rectangular?p->hp:p->kp, cols=rectangular?p->kp:2*k;
    auto ar=Global<float>(rectangular?p->a:p->product),ai=ar[cols*k];
    auto tr=Global<float>(p->qrWork),ti=tr[32768],tn=ti[32768],wr=tn[32768];
    auto wi=wr[2*k*128+2112],yr=wi[2*k*128+2112],yi=yr[2*k*128],yn=yi[2*k*128],tau=yn[2*k*128];
    TPipe pipe;
#ifdef __DAV_C220_VEC__
    TBufPool<TPosition::VECCALC,16> pool; pipe.InitBufPool(pool,192*1024);
    HouseholderQR_VEC op; op.Init(&pool);
    op.SetMatrix(ar,ai,tau,tr,ti,tn,wr,wi,yr,yi,yn,k,cols,k,cols);
    op.Process(2*p->cores,GetBlockIdx(),limit); pool.Reset();
    CrossCoreWaitFlag(2);
    CrossCoreSetFlag<0,PIPE_MTE3>(0); CrossCoreWaitFlag(0);
#else
    SetHF32Mode(false);
    CMatmulCustom<float> mm; mm.Init(&pipe); HouseholderQR_CUBE op;
    op.Init(&mm,ar,ai,tr,ti,tn,wr[2112],wi[2112],yr,yi,yn,Global<float>(p->qrEye),k,k,cols,p->cores);
    op.Process(GetBlockIdx(),limit);
#endif
}
__aicore__ inline void CompleteByQr(Plan p,int first) {
#ifdef __DAV_C220_VEC__
    { BasisVector op(p); op.OrthogonalInput(first); }
#endif
    MixedBarrier(); // ORTHOGONAL_INPUT_READY publishes [U_strong 0 I].
    // Columns [first, kp) of [U_strong, 0, I] are identically zero; stop
    // Householder reduction once all strong columns have been factored.
    const int active=min(int(p->kp),align_to(first,32));
    AugmentedQr(p,false,active);
    MixedBarrier(); // ORTHOGONAL_QR_DONE releases QR scratch.
#ifdef __DAV_C220_VEC__
    { BasisVector op(p); op.OrthogonalOutput(first); }
#endif
    MixedBarrier(); // ORTHOGONAL_BASIS_READY publishes the completed U.
}
__aicore__ inline void BasisApply(Plan p,int which,int part,bool structured,bool original) {
#ifdef __DAV_C220_CUBE__
    TPipe pipe; const int k=p->kp,width=which?k:p->hp;
    const int lp=part==1 || part==3, rp=part==1 || part==2;
    ProjectRows(pipe,reinterpret_cast<GM_ADDR>(p->vout+int64_t(lp)*k*k*4),
           reinterpret_cast<GM_ADDR>((which?p->v:(original?p->acube:p->b))+int64_t(rp)*k*width*4),
           reinterpret_cast<GM_ADDR>(p->product+int64_t(part)*k*width*4),k,width,k,structured);
#endif
}
__aicore__ inline void QrBasis(Plan p,bool identity,bool final,bool seeded,bool structured) {
    for(int part=0;part<(seeded?4:3);++part) BasisGram(p,part,seeded,structured,identity);
    MixedBarrier(); // BASIS_GRAM_READY publishes all real products and releases Y before augmenting.
#ifdef __DAV_C220_VEC__
    { BasisVector op(p); op.Augment(seeded,structured); }
#endif
    MixedBarrier(); // QR_INPUT_READY publishes [H I] to the reference QR.
    AugmentedQr(p);
    MixedBarrier(); // QR_DONE releases all reference flag epochs and planes.
#ifdef __DAV_C220_VEC__
    { BasisVector op(p); op.Transpose(0,identity,final); op.Transpose(1,identity,final); }
#endif
    MixedBarrier(); // BASIS_READY publishes Q^H and, for the first step, V.
    // The last B transform is overwritten by the mandatory refresh.
    for(int which=final?1:0;which<2;++which) {
        if(identity && which==1) continue;
        // The input planes are read-only until all four products have drained.
        for(int part=0;part<4;++part) BasisApply(p,which,part,structured,identity);
        MixedBarrier(); // BASIS_PRODUCT_READY publishes four output planes.
#ifdef __DAV_C220_VEC__
        { BasisVector op(p); op.Merge(which); }
#endif
        MixedBarrier(); // BASIS_APPLY_DONE publishes B or V before reuse.
    }
}
}
