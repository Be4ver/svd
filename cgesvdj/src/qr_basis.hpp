#pragma once
#include "qr_reference/factor.hpp"

namespace cgesvdj {
// product holds column-major [H I], each complex plane has 2*kp*kp
// values. QR overwrites the second half with Q^H. AIV transposes this
// half to row-major Q^H in vout, and Cube applies it to B and V.
// All 20 AIC and 40 AIV endpoints join each named MixedBarrier phase.
__aicore__ inline void BasisGram(Plan p,int part,bool seeded,bool structured) {
#ifdef __DAV_C220_CUBE__
    TPipe pipe;
    const int k=p->kp,h=p->hp;
    // X is the original row view, Y its approximately diagonalized copy.
    // QR reads a column-major W=X Y^H. Store W^T=conj(Y) X^T.
    // Only the unseeded Hermitian case can reuse a transposed cross term.
    const int lp=part==1 || part==2,rp=part==1 || part==3;
    const uint64_t left=seeded?p->product+int64_t(2)*h*k*4:p->b;
    const uint64_t out=part<2?p->uout+int64_t(part)*h*k*4:p->vout;
    auto x=reinterpret_cast<GM_ADDR>(left+int64_t(lp)*h*k*4);
    auto y=reinterpret_cast<GM_ADDR>(p->b+int64_t(rp)*h*k*4);
    auto w=reinterpret_cast<GM_ADDR>(out+(part==3?int64_t(k)*k*4:0));
    // The complex solver starts with a dense row view, so no contraction
    // panels can be elided. Only the two real self-products are symmetric.
    const int shape=structured && !seeded && part<2?1:0;
    if(structured && k%128==0 && h%128==0) RowProduct<float,128>().Run(pipe,x,y,w,k,128,shape,0,h);
    else RowProduct<float,64>().Run(pipe,x,y,w,k,64,shape,0,h);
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
    __aicore__ inline void Transpose(GlobalTensor<float> src,GlobalTensor<float> dst,int rows,int cols) {
        const int tc=cols/d;
        for(int id=GetBlockIdx();id<rows/d*tc;id+=2*p->cores) {
            const int r=id/tc*d,c=id%tc*d;
            DataCopy(x,src[r*cols+c],{d,d/8,uint16_t((cols-d)/8),0});
            PipeBarrier<PIPE_ALL>(); Gather(y,x,transpose,0,area); PipeBarrier<PIPE_ALL>();
            DataCopy(dst[c*rows+r],y,{d,d/8,0,uint16_t((rows-d)/8)}); PipeBarrier<PIPE_ALL>();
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
    __aicore__ inline void Extract() {
        const int k=p->kp,kk=k*k; auto qr=Global<float>(p->product),q=Global<float>(p->vout);
        Transpose(qr[kk],q,k,k); Transpose(qr[3*kk],q[kk],k,k);
    }
    __aicore__ inline void OrthogonalInput() {
        const int k=p->kp,kk=k*k; auto src=Global<float>(p->v),out=Global<float>(p->product);
        for(int off=GetBlockIdx()*area;off<kk;off+=2*p->cores*area) {
            const int count=min(area,kk-off);
            DataCopy(x,src[off],count); DataCopy(y,src[kk+off],count);
            PipeBarrier<PIPE_ALL>();
            DataCopy(out[off],x,count); DataCopy(out[2*kk+off],y,count); PipeBarrier<PIPE_ALL>();
            Duplicate(x,0.f,count); PipeBarrier<PIPE_ALL>();
            DataCopy(out[3*kk+off],x,count);
            for(int pos=((off+k)/(k+1))*(k+1)-off;pos<count;pos+=k+1) x.SetValue(pos,1.f);
            PipeBarrier<PIPE_ALL>(); DataCopy(out[kk+off],x,count); PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void OrthogonalOutput() {
        const int k=p->kp,kk=k*k; auto qr=Global<float>(p->product),dst=Global<float>(p->v);
        Transpose(qr[kk],dst,k,k); Transpose(qr[3*kk],dst[kk],k,k);
        VectorBarrier(); // All transposed imaginary tiles precede conjugation.
        for(int off=GetBlockIdx()*area;off<kk;off+=2*p->cores*area) {
            const int count=min(area,kk-off);
            DataCopy(x,dst[kk+off],count); PipeBarrier<PIPE_ALL>(); Muls(x,x,-1.f,count);
            PipeBarrier<PIPE_ALL>(); DataCopy(dst[kk+off],x,count); PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void CopyInitialBasis() {
        // V is still identity, so Q^H V is the extracted row-major Q^H.
        // Each AIV owns disjoint chunks of both planes until publication.
        const int size=2*p->kp*p->kp;
        auto src=Global<float>(p->vout),dst=Global<float>(p->v);
        for(int off=GetBlockIdx()*area;off<size;off+=2*p->cores*area) {
            const int count=min(area,size-off);
            DataCopy(x,src[off],count); PipeBarrier<PIPE_ALL>();
            DataCopy(dst[off],x,count); PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void Pack(int which) {
        const int width=which?p->kp:p->hp,k=p->kp;
        auto src=Global<float>(which?p->v:p->b),dst=Global<float>(p->uout);
        Transpose(src,dst,k,width); Transpose(src[k*width],dst[k*width],k,width);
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
__aicore__ inline void AugmentedQr(Plan p,bool rectangular=false) {
    const int k=rectangular?p->hp:p->kp, cols=rectangular?p->kp:2*k;
    auto ar=Global<float>(rectangular?p->a:p->product),ai=ar[cols*k];
    auto tr=Global<float>(p->qrWork),ti=tr[32768],tn=ti[32768],wr=tn[32768];
    auto wi=wr[2*k*128+2112],yr=wi[2*k*128+2112],yi=yr[2*k*128],yn=yi[2*k*128],tau=yn[2*k*128];
    TPipe pipe;
#ifdef __DAV_C220_VEC__
    TBufPool<TPosition::VECCALC,16> pool; pipe.InitBufPool(pool,192*1024);
    HouseholderQR_VEC op; op.Init(&pool);
    op.SetMatrix(ar,ai,tau,tr,ti,tn,wr,wi,yr,yi,yn,k,cols,k,cols);
    op.InitGather(Global<uint32_t>(p->qrGather));
    op.Process(2*p->cores,GetBlockIdx()); op.FreeGather(); pool.Reset();
    CrossCoreWaitFlag(2);
    CrossCoreSetFlag<0,PIPE_MTE3>(0); CrossCoreWaitFlag(0);
#else
    SetHF32Mode(false);
    CMatmulCustom<float> mm; mm.Init(&pipe); HouseholderQR_CUBE op;
    op.Init(&mm,ar,ai,tr,ti,tn,wr[2112],wi[2112],yr,yi,yn,Global<float>(p->qrEye),k,k,cols,p->cores);
    op.Process(GetBlockIdx());
#endif
}
__aicore__ inline void OrthogonalizeBasis(Plan p) {
#ifdef __DAV_C220_VEC__
    { BasisVector op(p); op.OrthogonalInput(); }
#endif
    MixedBarrier(); // ORTHOGONAL_INPUT_READY publishes [V I].
    AugmentedQr(p);
    MixedBarrier(); // ORTHOGONAL_QR_DONE releases QR scratch.
#ifdef __DAV_C220_VEC__
    { BasisVector op(p); op.OrthogonalOutput(); }
#endif
    MixedBarrier(); // ORTHOGONAL_BASIS_READY publishes unitary V.
}
__aicore__ inline void BasisApply(Plan p,int which,int part,bool structured) {
#ifdef __DAV_C220_CUBE__
    TPipe pipe; const int k=p->kp,width=which?k:p->hp;
    const int lp=part==1 || part==3, rp=part==1 || part==2;
    ProjectRows(pipe,reinterpret_cast<GM_ADDR>(p->vout+int64_t(lp)*k*k*4),
           reinterpret_cast<GM_ADDR>(p->uout+int64_t(rp)*k*width*4),
           reinterpret_cast<GM_ADDR>(p->product+int64_t(part)*k*width*4),k,width,k,structured);
#endif
}
__aicore__ inline void QrBasis(Plan p,bool identity,bool final,bool seeded,bool structured) {
    for(int part=0;part<(seeded?4:3);++part) BasisGram(p,part,seeded,structured);
    MixedBarrier(); // BASIS_GRAM_READY publishes all real products and releases Y before augmenting.
#ifdef __DAV_C220_VEC__
    { BasisVector op(p); op.Augment(seeded,structured); }
#endif
    MixedBarrier(); // QR_INPUT_READY publishes [H I] to the reference QR.
    AugmentedQr(p);
    MixedBarrier(); // QR_DONE releases all reference flag epochs and planes.
#ifdef __DAV_C220_VEC__
    { BasisVector op(p); op.Extract(); }
#endif
    MixedBarrier(); // BASIS_READY publishes row-major Q^H in vout.
    // The last B transform is overwritten by the mandatory refresh.
    for(int which=final?1:0;which<2;++which) {
        if(identity && which==1) {
#ifdef __DAV_C220_VEC__
            { BasisVector op(p); op.CopyInitialBasis(); }
#endif
            MixedBarrier(); // IDENTITY_BASIS_READY publishes both V planes.
            continue;
        }
#ifdef __DAV_C220_VEC__
        { BasisVector op(p); op.Pack(which); }
#endif
        MixedBarrier(); // BASIS_PACK_READY publishes the transposed source.
        for(int part=0;part<4;++part) BasisApply(p,which,part,structured);
        MixedBarrier(); // BASIS_PRODUCT_READY publishes four output planes.
#ifdef __DAV_C220_VEC__
        { BasisVector op(p); op.Merge(which); }
#endif
        MixedBarrier(); // BASIS_APPLY_DONE publishes B or V before reuse.
    }
}
}
