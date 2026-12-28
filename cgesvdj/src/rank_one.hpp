#pragma once

// Device-only fast path for proportional columns. ProbePlan is a filter,
// never the rank test. Each AIV checks whole columns in both FP32 planes.
#ifdef __DAV_C220_VEC__
namespace cgesvdj {
class ProportionalColumns {
    static constexpr int limit=8192,chunk=1024,lanes=40,pitch=224;
    static_assert(pitch*lanes>=limit);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    LocalTensor<float> xr,xi,ar,ai,t,r,s,e,yr,yi;
    GlobalTensor<float> a,work;
    int lane,h,k,hp,kp;

    // Check A[:,j]*pivot == x*A[i,j], with no reciprocal. Taking the
    // differences after computing each product also treats opposite
    // phases and pure imaginary input symmetrically.
    __aicore__ inline void Check(float pr,float pi,float cr,float ci) {
        for(int off=0;off<hp;off+=chunk) {
            const int count=min(chunk,hp-off);
            Muls(t,ar[off],pr,count); Muls(r,ai[off],pi,count);
            Sub(t,t,r,count);
            Muls(r,xr[off],cr,count); Muls(s,xi[off],ci,count);
            Sub(r,r,s,count);
            Sub(t,t,r,count); Abs(t,t,count); Max(e,e,t,count);
            Muls(t,ar[off],pi,count); Muls(r,ai[off],pr,count);
            Add(t,t,r,count);
            Muls(r,xr[off],ci,count); Muls(s,xi[off],cr,count);
            Add(r,r,s,count);
            Sub(t,t,r,count); Abs(t,t,count); Max(e,e,t,count);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline float Norm(int n) {
        Mul(ar,xr,xr,n); MulAddDst(ar,xi,xi,n);
        ReduceSum(t,ar,ai,n);
        PipeBarrier<PIPE_ALL>();
        return sqrt(t.GetValue(0));
    }

    // z = v + phase(v0)e0 gives the stable unitary reflector
    // I - z z^H / (1+|v0|). Its last columns are orthogonal to v.
    // Write the first column v separately to keep its original phase.
    __aicore__ inline void Basis(uint64_t address,int height) {
        auto dst=Global<float>(address);
        const int area=height*kp;
        const float x0=xr.GetValue(0),y0=xi.GetValue(0);
        const float mag=sqrt(x0*x0+y0*y0);
        const float fr=mag>0?x0/mag:1.f,fi=mag>0?y0/mag:0.f;
        const float scale=-1.f/(1.f+mag);
        for(int j=lane;j<k;j+=lanes) {
            if(!j) {
                DataCopy(dst,xr,height); DataCopy(dst[area],xi,height);
            } else {
                const float re=xr.GetValue(j)*scale,im=-xi.GetValue(j)*scale;
                Muls(ar,xr,re,height); Axpy(ar,xi,-im,height);
                Muls(ai,xi,re,height); Axpy(ai,xr,im,height);
                PipeBarrier<PIPE_ALL>();
                ar.SetValue(0,(x0+fr)*re-(y0+fi)*im);
                ai.SetValue(0,(x0+fr)*im+(y0+fi)*re);
                ar.SetValue(j,ar.GetValue(j)+1.f);
                PipeBarrier<PIPE_ALL>();
                DataCopy(dst[j*height],ar,height);
                DataCopy(dst[area+j*height],ai,height);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

public:
    __aicore__ inline bool Run(Plan p) {
        lane=GetBlockIdx(); h=p->h; k=p->k; hp=p->hp; kp=p->kp;
        pipe.InitBuffer(buf,(4*limit+4*chunk+2*pitch)*sizeof(float));
        xr=buf.Get<float>(); xi=xr[limit]; ar=xi[limit]; ai=ar[limit];
        t=ai[limit]; r=t[chunk]; s=r[chunk]; e=s[chunk]; yr=e[chunk]; yi=yr[pitch];
        a=Global<float>(p->a); work=Global<float>(p->product);
        const int area=hp*kp,col=k/(2*adaptive::samples)*hp;
        DataCopy(xr,a[col],hp); DataCopy(xi,a[area+col],hp);
        PipeBarrier<PIPE_ALL>();
        int at=0;
        float peak=0.f;
        for(int i=0;i<h;++i) {
            const float re=xr.GetValue(i),im=xi.GetValue(i);
            const float mag=re*re+im*im;
            if(mag>peak) { peak=mag; at=i; }
        }
        const float pr=xr.GetValue(at),pi=xi.GetValue(at);
        const int span=(kp+lanes*16-1)/(lanes*16)*16;
        const int begin=lane*span,count=max(0,min(k-begin,span));
        Duplicate(e,0.f,chunk); Duplicate(yr,0.f,2*pitch);
        PipeBarrier<PIPE_ALL>();
        for(int j=0;j<count;++j) {
            const int offset=(begin+j)*hp;
            DataCopy(ar,a[offset],hp); DataCopy(ai,a[area+offset],hp);
            PipeBarrier<PIPE_ALL>();
            const float cr=ar.GetValue(at),ci=ai.GetValue(at);
            yr.SetValue(j,cr); yi.SetValue(j,ci);
            Check(pr,pi,cr,ci);
        }
        // The staged row, per-AIV votes and the eventual decision never
        // share a cache line. The product workspace is dead after the probe.
        DataCopy(work[begin],yr,span);
        DataCopy(work[lanes*pitch+begin],yi,span);
        ReduceMax(t,e,r,chunk,false);
        PipeBarrier<PIPE_ALL>();
        constexpr int votes=2*lanes*pitch;
        const bool ok=peak>=0x1p-24f && t.GetValue(0)==0.f;
        t.SetValue(0,ok?1.f:0.f);
        PipeBarrier<PIPE_ALL>();
        DataCopy(work[votes+lane*16],t,16);
        VectorBarrier();
        DataCopy(t,work[votes],lanes*16);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<lanes;++i) if(t.GetValue(i*16)!=1.f) return false;

        const float nx=Norm(hp);
        if(!(p->reserved2&kNoLong)) {
            Muls(xr,xr,1.f/nx,hp); Muls(xi,xi,1.f/nx,hp);
            PipeBarrier<PIPE_ALL>();
            Basis(p->uout,hp);
        }
        DataCopy(xr,work,kp); DataCopy(xi,work[lanes*pitch],kp);
        PipeBarrier<PIPE_ALL>();
        const float ny=Norm(kp),absPivot=sqrt(peak);
        if(!lane) {
            Duplicate(ar,0.f,kp);
            PipeBarrier<PIPE_ALL>();
            ar.SetValue(0,(nx/absPivot)*ny);
            PipeBarrier<PIPE_ALL>();
            DataCopy(Global<float>(p->sigma),ar,kp);
            PipeBarrier<PIPE_ALL>();
        }
        if(!(p->reserved2&kNoShort)) {
            // v = conj(y) * pivot/(|pivot| ||y||), A = x y^T / pivot.
            const float re=(pr/absPivot)/ny,im=(pi/absPivot)/ny;
            Muls(ar,xr,re,kp); Axpy(ar,xi,im,kp);
            Muls(ai,xr,im,kp); Axpy(ai,xi,-re,kp);
            Muls(xr,ar,1.f,kp); Muls(xi,ai,1.f,kp);
            PipeBarrier<PIPE_ALL>();
            Basis(p->vout,kp);
        }
        return true;
    }
};
} // namespace cgesvdj
#endif
