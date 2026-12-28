#pragma once
#include "svd_vector.hpp"

namespace svd_narrow {
using namespace AscendC;

// One AIV owns a 2..32 row, real or split-complex matrix for the whole solve.
// B is A for wide inputs and A^H otherwise. Append H=I only if the short
// factor is requested. No other worker reads or writes this UB or status.
template<bool Complex>
class Jacobi {
    static constexpr int capacity=33*1024, span=8192;
    static constexpr int words=capacity+span+2048+64;
    static_assert(words*4<=184*1024);
    TBuf<TPosition::VECCALC> buf;
    using Vec=LocalTensor<float>;
    Vec data,tmp,work,result;
    int width,stride,plane;
    float diag[32];

    __aicore__ inline void Dot(int i,int j,int index) {
        Mul(tmp,data[i],data[j],width);
        if constexpr(Complex) MulAddDst(tmp,data[plane+i],data[plane+j],width);
        PipeBarrier<PIPE_V>(); // Product must be complete before reduction.
        ReduceSum(result[8*index],tmp,work,width);
        PipeBarrier<PIPE_V>(); // Release the common product and reduction workspaces.
    }

    __aicore__ inline void Rotate(int i,int j,float c,float sr,float si) {
        constexpr int tile=Complex?span/2:span;
        for(int off=0;off<stride;off+=tile) {
            const int count=stride-off<tile?stride-off:tile;
            auto x=data[i+off],y=data[j+off];
            Muls(tmp,x,c,count);
            PipeBarrier<PIPE_V>();
            Axpy(tmp,y,-sr,count);
            if constexpr(Complex) {
                auto xi=data[plane+i+off],yi=data[plane+j+off],t=tmp[tile];
                Muls(t,xi,c,count);
                Axpy(t,yi,-sr,count);
                Axpy(tmp,yi,si,count);
                Axpy(t,y,-si,count);
                PipeBarrier<PIPE_V>(); // Last read of the original second row.
                Muls(y,y,c,count);
                Muls(yi,yi,c,count);
                PipeBarrier<PIPE_V>();
                Axpy(y,x,sr,count);
                Axpy(yi,xi,sr,count);
                Axpy(y,xi,si,count);
                Axpy(yi,x,-si,count);
                Muls(xi,t,1.f,count);
            } else {
                Muls(y,y,c,count);
                PipeBarrier<PIPE_V>();
                Axpy(y,x,sr,count);
            }
            PipeBarrier<PIPE_V>(); // Release the source row before overwriting it.
            Muls(x,tmp,1.f,count);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline float Norm2(int row) {
        Dot(row*stride,row*stride,0);
        PipeBarrier<PIPE_ALL>(); // Reduction must precede the scalar load.
        const float v=result.GetValue(0);
        PipeBarrier<PIPE_ALL>(); // No writer may overtake the scalar load.
        return v;
    }

    __aicore__ inline bool Pair(int x,int y,float tol,bool check) {
        const int i=x*stride,j=y*stride;
        Dot(i,j,2);
        if constexpr(Complex) {
            // Im(x y^H) has the opposite sign to Im(x^H y).
            Mul(tmp,data[i],data[plane+j],width);
            PipeBarrier<PIPE_V>();
            Muls(tmp,tmp,-1.f,width);
            MulAddDst(tmp,data[plane+i],data[j],width);
            PipeBarrier<PIPE_V>(); // Last imaginary product precedes reduction.
            ReduceSum(result[24],tmp,work,width);
        }
        PipeBarrier<PIPE_ALL>(); // V dot products are now visible to the sole scalar owner.
        const float a=diag[x],b=diag[y];
        const float r=result.GetValue(16),v=Complex?result.GetValue(24):0.f;
        const float g2=r*r+v*v;
        // The largest normalized component lies in [1,2). Weak directions
        // below this floor are orthogonalized separately during unpacking.
        if(a<=1.e-14f || b<=1.e-14f || !(g2>tol*tol*(a*b))) return false;
        if(check) return true;
        const float d=(b-a)*.5f;
        const float radius=sqrt(d*d+g2);
        const float f=d<0?-1.f/(radius-d):1.f/(radius+d);
        const float tr=r*f,ti=v*f,c=1.f/sqrt(1.f+tr*tr+ti*ti);
        PipeBarrier<PIPE_ALL>(); // Release the scalar Gram reads before scratch reuse.
        Rotate(i,j,c,tr*c,ti*c);
        PipeBarrier<PIPE_V>(); // Release both updated rows before another dot.
        // The local Jacobi eigenvalues are a - delta and b + delta.
        // Redot after cancellation, and reset both norms every sweep.
        const float delta=tr*r+ti*v;
        diag[x]=(a-delta<a*.125f)?Norm2(x):a-delta;
        diag[y]=(b+delta<b*.125f)?Norm2(y):b+delta;
        return true;
    }
public:
    __aicore__ inline void Run(TPipe& pipe,GM_ADDR input,GM_ADDR sigma,GM_ADDR output,
                               GM_ADDR status,int order,int cols,int length,int limit,float tol,
                               bool normalize) {
        const int64_t start=GetSystemCycle();
        pipe.InitBuffer(buf,words*4);
        data=buf.Get<float>(); tmp=data[capacity]; work=tmp[span]; result=work[2048];
        width=cols; stride=length; plane=order*length;
        const int count=(Complex?2:1)*plane;
        GlobalTensor<float> src,sv;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
        DataCopy(data,src,count);
        PipeBarrier<PIPE_ALL>(); // MTE2 input, including any identity, precedes all pivots.
        const int64_t loaded=GetSystemCycle();
        int sweeps=0,active=0;
        for(;;) {
            active=0;
            const bool check=sweeps==limit;
            for(int i=0;i<order;++i) diag[i]=Norm2(i);
            for(int i=0;i<order-1;++i)
                for(int j=i+1;j<order;++j)
                    active+=Pair(i,j,tol,check);
            if(check || !active) break;
            ++sweeps;
        }
        PipeBarrier<PIPE_ALL>(); // End of local Jacobi checks.
        const int64_t solved=GetSystemCycle();
        auto norms=result[32];
        const int padded=(order+7)/8*8;
        Duplicate(norms,0.f,padded);
        PipeBarrier<PIPE_ALL>(); // Zero the tail before storing scalar norms.
        for(int i=0;i<order;++i) {
            const int off=i*stride;
            // The final sweep was read-only and began with exact norms.
            const float norm=sqrt(diag[i]);
            norms.SetValue(i,norm);
            PipeBarrier<PIPE_ALL>(); // Preserve the scalar read across the next reduction.
            if(normalize && norm>0.f) {
                const float inv=1.f/norm;
                Muls(data[off],data[off],inv,width);
                if constexpr(Complex) Muls(data[plane+off],data[plane+off],inv,width);
            }
        }
        PipeBarrier<PIPE_ALL>(); // Normalized B and the scalar norms precede MTE3.
        const int64_t normalized=GetSystemCycle();
        DataCopy(sv,norms,padded);
        if(output) {
            GlobalTensor<float> out;
            out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
            DataCopy(out,data,count);
        }
        PipeBarrier<PIPE_ALL>(); // Publish task completion only after all factor writes.
        svd_vector::Publish<Complex>(result,status,order,sweeps,active,0,start,loaded,solved,normalized);
    }
};
} // namespace svd_narrow
