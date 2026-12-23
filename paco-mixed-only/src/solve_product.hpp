#pragma once
#include "solve_contract.hpp"
#include "input_vector.hpp"
#include "mp_basis_mm_device.hpp"
#include "mp_basis_encode_device.hpp"
#include "mp_basis_mirror_device.hpp"
#include "mp_projection_device.hpp"

namespace paco {
using blocked_jacobi::DeviceBarrier;
using Plan=const __gm__ Solve*;
// Keep the device phases inline. The CANN 8.2 auto-sync pass must see
// the full control flow, including QR and the Jacobi UB accesses.
#define PACO_PHASE __aicore__ inline

// AIV 0 owns the timeline. No other endpoint reads it during the solve.
__aicore__ inline void Mark(GM_ADDR times,int index,int64_t value) {
#ifdef __DAV_C220_VEC__
    if(GetBlockIdx()==0) reinterpret_cast<__gm__ int64_t*>(times)[index]=value;
#endif
}
__aicore__ inline void Stamp(GM_ADDR times,int index) {
    Mark(times,index,GetSystemCycle());
}
__aicore__ inline int Pad(int n) { return (n+63)/64*64; }

// A tile always contains at least one live element. Stores can either
// preserve the 64-aligned extent or crop it to a compact logical matrix.
PACO_PHASE void Layout(GM_ADDR src,GM_ADDR dst,int rows,int cols,int ld,int pitch,
                       bool transpose,bool extend) {
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,3*4096*4);
    auto x=buf.Get<float>(),y=x[4096];
    auto offsets=y[4096].ReinterpretCast<uint32_t>();
    GlobalTensor<float> input,output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
    const int blocks=(cols+63)/64,total=blocks*((rows+63)/64);
    if(transpose && GetBlockIdx()<total) {
        for(int j=0;j<64;++j) offsets.SetValue(j,256*j);
        PipeBarrier<PIPE_ALL>();
        auto idx=offsets.ReinterpretCast<int32_t>();
        for(int i=1;i<64;++i) Adds(idx[64*i],idx,i*4,64);
    }
    for(int id=GetBlockIdx();id<total;id+=40) {
        int r=id/blocks*64,c=id%blocks*64;
        int h=min(64,rows-r),w=min(64,cols-c);
        if(transpose) input_vector::Load(x,input[c*ld+r],w,h,ld,64,64);
        else input_vector::Load(x,input[r*ld+c],h,w,ld,64,64);
        PipeBarrier<PIPE_ALL>();
        if(transpose) {
            Gather(y,x,offsets,0,4096);
            PipeBarrier<PIPE_ALL>();
        }
        input_vector::Store(output[r*pitch+c],transpose?y:x,extend?64:h,extend?64:w,pitch,64);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

__aicore__ inline GM_ADDR PackRows(GM_ADDR src,GM_ADDR scratch,int m,int k,bool transpose) {
    if(!transpose && (m|k)%64==0) return src;
    Layout(src,scratch,m,k,transpose?m:k,Pad(k),transpose,true);
    return scratch;
}

// Both operands are rows of length K. Defer cropping until FIX has
// finished all complete tiles, including the last partial row/column.
PACO_PHASE void Product(Plan p,GM_ADDR left,GM_ADDR right,GM_ADDR dest,
                        int m,int n,int k,bool tx=false,bool ty=false) {
    Address x=PackRows(left,p->x,m,k,tx),y=PackRows(right,p->y,n,k,ty);
    int rows=Pad(m),cols=Pad(n),depth=Pad(k);
    GM_ADDR out=(m==rows && n==cols)?dest:p->z;
    DeviceBarrier();
#ifdef __DAV_C220_CUBE__
    {
        TPipe pipe;
        if((rows|cols|depth)%128==0)
            RowProduct<float>().Run(pipe,x,y,out,cols,0,0,rows,depth);
        else RowProduct<float,64>().Run(pipe,x,y,out,cols,0,0,rows,depth);
    }
#endif
    DeviceBarrier();
    if(out!=dest) {
        Layout(out,dest,m,n,cols,n,false,false);
        DeviceBarrier();
    }
}

PACO_PHASE void Basis(Plan p,GM_ADDR left,GM_ADDR right,int mode,bool first,GM_ADDR times,int at) {
    const int n=p->n;
    const bool gram=left==right;
    const int shape=gram?(first?4:1):2;
    const int group=mode==1?p->group:0;
    if(group) {
#ifdef __DAV_C220_VEC__
        { TPipe pipe; EncodeRows().Run(pipe,left,left,p->digitsX,n,group); }
        if(!gram) { TPipe pipe; EncodeRows().Run(pipe,right,right,p->digitsY,n,group); }
#endif
        DeviceBarrier();
        left=p->digitsX;
        right=gram?left:p->digitsY;
    }
    Stamp(times,at);
    if(!mode) Product(p,left,right,p->w,n,n,n);
    else {
#ifdef __DAV_C220_CUBE__
        TPipe pipe;
        if(group) RowProduct<half>().Run(pipe,left,right,p->w,n,group,shape);
        else RowProduct<float>().Run(pipe,left,right,p->w,n,0,shape);
#endif
        DeviceBarrier();
    }
    Stamp(times,at+1);
    if(mode && gram) {
#ifdef __DAV_C220_VEC__
        TPipe pipe;
        MirrorGram().Run(pipe,p->w,n);
#endif
        DeviceBarrier();
    }
    Stamp(times,at+2);
}

// L^T A for a square update, A V for a right refresh. Each anti-diagonal
// is one exact INT32 accumulation. For narrow packed products dispatch
// all seven planes together, then merge once on the vector cores.
PACO_PHASE void Refresh(Plan p,GM_ADDR left,GM_ADDR right,GM_ADDR dest) {
    const int m=p->m,n=p->n,rows=Pad(m),cols=Pad(n);
    const int count=rows*cols;
    auto x=PackRows(left,p->x,m,n,m==n);
    auto y=PackRows(right,p->y,n,n,true);
    DeviceBarrier();
    constexpr int digits=projection_contract::kDigits;
    constexpr float initial=projection_contract::kInitialScale;
    static_assert(projection_contract::kFinalExponent==-52 && digits==7);
    constexpr float finalScale=0x1p-52f;
#ifdef __DAV_C220_VEC__
    mp_projection(x,p->digitsX,p->mergeDone,count,0,0,digits,initial);
    mp_projection(y,p->digitsY,p->mergeDone+40*64,cols*cols,0,0,digits,initial);
#endif
    DeviceBarrier();
    auto result=(m==rows && n==cols)?dest:p->z;
    const int planes=p->packed?digits:1;
    for(int t=0;t<digits;t+=planes) {
#ifdef __DAV_C220_CUBE__
        {
            TPipe pipe;
            if((rows|cols)%128==0)
                RowProduct<int8_t,128,int32_t>().Run(pipe,p->digitsX,p->digitsY,p->partial,
                                                    cols,0,0,rows,cols,t,planes);
            else RowProduct<int8_t,64,int32_t>().Run(pipe,p->digitsX,p->digitsY,p->partial,
                                                    cols,0,0,rows,cols,t,planes);
        }
#endif
        DeviceBarrier();
#ifdef __DAV_C220_VEC__
        mp_projection(p->partial,result,p->mergeDone+(t+2)*40*64,count,
                      p->packed?projection_contract::kMergePlanes:2,p->packed?count:t,digits,finalScale);
#endif
        DeviceBarrier();
    }
    if(result!=dest) {
        Layout(result,dest,m,n,cols,n,false,false);
        DeviceBarrier();
    }
}
} // namespace paco
