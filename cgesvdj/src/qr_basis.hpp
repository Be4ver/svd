#pragma once
#include "qr_reference/factor.hpp"

namespace cgesvdj {
// product holds column-major [H I], each complex plane has 2*kp*kp
// values. QR overwrites the second half with Q^H. AIV transposes this
// half to row-major Q^H in vout (and -Q^H_i in product[0..kk-1]), and
// Cube applies it to B and V in a single fused complex projection pass.
// All 20 AIC and 40 AIV endpoints join each named MixedBarrier phase.
CGESVDJ_AIC_NOINLINE void BasisGram(Plan p,int part,bool seeded,bool structured,bool original) {
#ifdef __DAV_C220_CUBE__
    TPipe pipe;
    const int k=p->kp,h=p->hp;
    const int64_t hk=int64_t(h)*k;
    // X is the original row view, Y its approximately diagonalized copy.
    // QR reads a column-major W=X Y^H. Store W^T=conj(Y) X^T.
    // Part 0 fuses Wr = Xr Yr^T + Xi Yi^T directly into uout[0..kk-1].
    // Part 1 computes Xi Yr^T -> vout[0..kk-1]; Part 2 (seeded only) Xr Yi^T -> vout[kk..2*kk-1].
    // W only feeds Householder QR to construct a unitary preconditioner Q,
    // so HF32 preserves full unitarity of Q and full FP32 accuracy after refresh.
    const uint64_t input=original?p->acube:p->b;
    const uint64_t left=seeded?p->product+int64_t(2)*hk*4:input;
    const bool wide=structured && k%128==0 && h%128==0;
    const bool hf32=false;
    if(part==0) {
        auto x=reinterpret_cast<GM_ADDR>(left);
        auto y=reinterpret_cast<GM_ADDR>(input);
        auto w=reinterpret_cast<GM_ADDR>(p->uout);
        const bool upper=structured && !seeded;
        if(wide) CubeProduct<128,true>().Run(pipe,x,y,w,k,k,h,upper,hf32,2,hk,hk);
        else CubeProduct<64,true>().Run(pipe,x,y,w,k,k,h,upper,hf32,2,hk,hk);
    } else {
        const int lp=part==1?1:0, rp=part==1?0:1;
        auto x=reinterpret_cast<GM_ADDR>(left+int64_t(lp)*hk*4);
        auto y=reinterpret_cast<GM_ADDR>(input+int64_t(rp)*hk*4);
        auto w=reinterpret_cast<GM_ADDR>(p->vout+(part==2?int64_t(k)*k*4:0));
        if(wide) CubeProduct<128,true>().Run(pipe,x,y,w,k,k,h,false,hf32);
        else CubeProduct<64,true>().Run(pipe,x,y,w,k,k,h,false,hf32);
    }
#endif
}
#ifdef __DAV_C220_VEC__
class BasisVector {
    static constexpr int d=64,area=d*d;
    TPipe pipe; TBuf<TPosition::VECCALC> work;
    LocalTensor<float> x,y,z,t,w,u0,u1; LocalTensor<uint32_t> transpose;
    Plan p;
public:
    __aicore__ inline BasisVector(Plan plan):p(plan) {
        pipe.InitBuffer(work,8*area*4);
        x=work.Get<float>(); y=x[area]; z=y[area]; t=z[area];
        w=t[area]; u0=w[area]; u1=u0[area];
        transpose=u1[area].ReinterpretCast<uint32_t>();
        if(p->maps) DataCopy(transpose,Global<uint32_t>(p->maps),area);
        else for(int i=0;i<d;++i) for(int j=0;j<d;++j) transpose.SetValue(i*d+j,(j*d+i)*4);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void Transpose(int part,bool identity,bool final) {
        const int k=p->kp,tc=k/d,kk=k*k;
        auto src=Global<float>(p->product)[(1+2*part)*kk];
        auto dst=Global<float>(p->vout)[part*kk],v=Global<float>(p->v)[part*kk];
        // product[0..kk-1] is dead during Transpose and disjoint from BasisApply
        // outputs in product[2*hk..4*hk-1]; publish -Q^H_i here for ComplexProjectCube.
        auto negDst=Global<float>(p->product);
        const bool needQH=!identity || !final;
        const bool emitNeg=part==1 && needQH;
        const DataCopyParams load{d,d/8,uint16_t((k-d)/8),0};
        const DataCopyParams store{d,d/8,0,uint16_t((k-d)/8)};
        const int total=tc*tc, lane=GetBlockIdx(), stride=2*p->cores;
        for(int id=lane;id<total;id+=stride) {
            const int r=id/tc*d,c=id%tc*d,to=c*k+r;
            DataCopy(x,src[r*k+c],load);
            PipeBarrier<PIPE_ALL>();
            Gather(y,x,transpose,0,area);
            if(emitNeg) Muls(u0,y,-1.f,area);
            PipeBarrier<PIPE_ALL>();
            if(needQH) DataCopy(dst[to],y,store);
            if(emitNeg) DataCopy(negDst[to],u0,store);
            if(identity) {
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
        const int k=p->kp,kk=k*k;
        auto real=Global<float>(p->uout),cross=Global<float>(p->vout),out=Global<float>(p->product);
        const int tc=k/d;
        const DataCopyParams load{d,d/8,uint16_t((k-d)/8),0};
        const DataCopyParams store{d,d/8,0,uint16_t((k-d)/8)};
        // Keep a clean zero tile and identity tile resident in u0 and u1.
        Duplicate(u0,0.f,area); Duplicate(u1,0.f,area);
        PipeBarrier<PIPE_ALL>();
        for(int j=0;j<d;++j) u1.SetValue(j*d+j,1.f);
        PipeBarrier<PIPE_ALL>();
        for(int id=GetBlockIdx();id<tc*tc;id+=2*p->cores) {
            const int r=id/tc*d,c=id%tc*d,off=r*k+c;
            const bool mirror=structured && !seeded && r>c;
            const int from=mirror?c*k+r:off;
            // uout already holds fused Wr = Xr Yr^T + Xi Yi^T.
            DataCopy(x,real[from],load);
            DataCopy(y,cross[off],load);
            DataCopy(z,cross[seeded?kk+off:c*k+r],load);
            PipeBarrier<PIPE_ALL>();
            if(mirror) Gather(t,x,transpose,0,area);
            if(seeded) Sub(z,z,y,area);
            else { Gather(w,z,transpose,0,area); Sub(z,w,y,area); }
            PipeBarrier<PIPE_ALL>();
            DataCopy(out[off],mirror?t:x,store);
            DataCopy(out[2*kk+off],z,store);
            DataCopy(out[3*kk+off],u0,store);
            DataCopy(out[kk+off],r==c?u1:u0,store);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void OrthogonalInput(int first) {
        const int k=p->kp,kk=k*k,h=p->hp,tc=k/d;
        auto src=Global<float>(p->uout),out=Global<float>(p->product);
        if((p->reserved2&kRectQr) && h!=k) {
            auto work=Global<float>(p->qrWork);
            const int count=QrWords(k);
            Duplicate(z,0.f,area);
            PipeBarrier<PIPE_ALL>();
            for(int start=GetBlockIdx()*area;start<count;start+=2*p->cores*area)
                DataCopy(work[start],z,min(area,count-start));
            PipeBarrier<PIPE_ALL>();
        }
        Duplicate(u0,0.f,area); Duplicate(u1,0.f,area);
        PipeBarrier<PIPE_ALL>();
        for(int j=0;j<d;++j) u1.SetValue(j*(d+1),1.f);
        PipeBarrier<PIPE_ALL>();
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
            PipeBarrier<PIPE_ALL>();
            const DataCopyParams store{d,d/8,0,uint16_t((k-d)/8)};
            DataCopy(out[off],x,store); DataCopy(out[2*kk+off],y,store);
            DataCopy(out[kk+off],row==col?u1:u0,store); DataCopy(out[3*kk+off],u0,store);
            PipeBarrier<PIPE_ALL>();
        }
    }
    __aicore__ inline void OrthogonalOutput(int first) {
        const int k=p->kp,kk=k*k,h=p->hp,tc=k/d;
        auto qr=Global<float>(p->product),dst=Global<float>(p->uout);
        for(int id=GetBlockIdx();id<(h/d)*tc;id+=2*p->cores) {
            const int r=id/tc*d,c=id%tc*d;
            const int begin=max(0,first-c),end=min(d,int(p->k)-c);
            if(begin>=end) continue;
            const int to=(c+begin)*h+r;
            if(r<k) {
                const int from=r*k+c;
                DataCopy(x,qr[kk+from],{d,d/8,uint16_t((k-d)/8),0});
                DataCopy(y,qr[3*kk+from],{d,d/8,uint16_t((k-d)/8),0});
                PipeBarrier<PIPE_ALL>();
                Gather(z,x,transpose,0,area);
                Gather(t,y,transpose,0,area);
                Muls(t,t,-1.f,area);
            } else {
                Duplicate(z,0.f,area); Duplicate(t,0.f,area);
            }
            PipeBarrier<PIPE_ALL>();
            const DataCopyParams store{uint16_t(end-begin),d/8,0,uint16_t((h-d)/8)};
            DataCopy(dst[to],z[begin*d],store);
            DataCopy(dst[h*k+to],t[begin*d],store);
            PipeBarrier<PIPE_ALL>();
        }
    }
    // TQue double-buffered 2-plane copy from product[2*hk..] into B or V.
    __aicore__ inline void CopyApplied(int which) {
        const int64_t hk=int64_t(p->hp)*p->kp;
        const int size=p->kp*(which?p->kp:p->hp);
        auto src=Global<float>(p->product)[2*hk];
        auto dst=Global<float>(which?p->v:p->b);
        constexpr int chunk=16384;
        const int total=2*size;
        for(int off=GetBlockIdx()*chunk;off<total;off+=2*p->cores*chunk) {
            const int n=min(chunk,total-off);
            DataCopy(x,src[off],n);
            PipeBarrier<PIPE_ALL>();
            DataCopy(dst[off],x,n);
            PipeBarrier<PIPE_ALL>();
        }
    }
};
#endif
// The same Householder implementation factors either [W I] or the
// rectangular input itself. Both use all 20 AIC and 40 AIV endpoints.
CGESVDJ_AIC_NOINLINE void AugmentedQr(Plan p,bool rectangular=false,int limit=0) {
    const int k=rectangular?p->hp:p->kp, cols=rectangular?p->kp:2*k;
    auto ar=Global<float>(rectangular?p->a:p->product),ai=ar[cols*k];
    auto tr=Global<float>(p->qrWork),ti=tr[32768],tn=ti[32768],wr=tn[32768];
    auto wi=wr[2*k*128+2112],yr=wi[2*k*128+2112],yi=yr[2*k*128],yn=yi[2*k*128],tau=yn[2*k*128];
    TPipe pipe;
#ifdef __DAV_C220_VEC__
    TBufPool<TPosition::VECCALC,16> pool; pipe.InitBufPool(pool,192*1024);
    HouseholderQR_VEC op; op.Init(&pool);
    op.SetMatrix(ar,ai,tau,tr,ti,tn,wr,wi,yr,yi,yn,k,cols,k,cols);
    op.Process(2*p->cores,GetBlockIdx(),limit,rectangular); pool.Reset();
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
CGESVDJ_AIC_NOINLINE void BasisApplyComplex(Plan p,int which,bool original) {
#ifdef __DAV_C220_CUBE__
    TPipe pipe;
    const int k=p->kp, width=which?k:p->hp;
    const int64_t kk=int64_t(k)*k, plane=int64_t(k)*width, hk=int64_t(p->hp)*k;
    const uint64_t src=which?p->v:(original?p->acube:p->b);
    const bool directOut=(which==0 && original);
    const uint64_t dst=directOut?p->b:(p->product+2*hk*4);
    ProjectRowsComplex(pipe,
        reinterpret_cast<GM_ADDR>(p->vout),
        reinterpret_cast<GM_ADDR>(p->vout+kk*4),
        reinterpret_cast<GM_ADDR>(p->product),
        reinterpret_cast<GM_ADDR>(src),
        reinterpret_cast<GM_ADDR>(src+plane*4),
        reinterpret_cast<GM_ADDR>(dst),
        reinterpret_cast<GM_ADDR>(dst+plane*4),
        k,width,k);
#endif
}
CGESVDJ_AIC_NOINLINE void QrBasis(Plan p,bool identity,bool final,bool seeded,bool structured) {
    for(int part=0;part<(seeded?3:2);++part) BasisGram(p,part,seeded,structured,identity);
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
    MixedBarrier(); // BASIS_READY publishes Q^H, -Q^H_i and, for the first step, V.
    // The last B transform is overwritten by the mandatory refresh.
    for(int which=final?1:0;which<2;++which) {
        if(identity && which==1) continue;
        BasisApplyComplex(p,which,identity);
        MixedBarrier(); // BASIS_PRODUCT_READY publishes both output planes.
        if(!(which==0 && identity)) {
#ifdef __DAV_C220_VEC__
            { BasisVector op(p); op.CopyApplied(which); }
#endif
            MixedBarrier(); // BASIS_APPLY_DONE publishes B or V before reuse.
        }
    }
}
}
