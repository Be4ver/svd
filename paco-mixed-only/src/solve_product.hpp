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
#ifdef __DAV_C220_VEC__
__aicore__ inline void LoadLayoutTileT(LocalTensor<float> x0,LocalTensor<float> x1,
        GlobalTensor<float> input,int s,int id,int blocks,int rows,int cols,int ld,
        TEventID (&v2m2)[2],TEventID (&m2v)[2]) {
    const int r=id/blocks*64, c=id%blocks*64;
    if(r>=rows || c>=cols) return;
    auto x=s?x1:x0;
    const int h=min(64,rows-r), w=min(64,cols-c);
    const int padded=(h+7)/8*8;
    WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
    if(w<64 || padded<64) {
        Duplicate(x,0.f,4096);
        SetFlag<HardEvent::V_MTE2>(v2m2[s]); WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
    }
    DataCopyExtParams cp{uint16_t(w),uint32_t(h*4),uint32_t((ld-h)*4),uint32_t((64-padded)/8),0};
    DataCopyPad(x,input[static_cast<int64_t>(c)*ld+r],cp,
                DataCopyPadExtParams<float>{true,0,uint8_t(padded-h),0.f});
    SetFlag<HardEvent::MTE2_V>(m2v[s]);
}

__aicore__ inline void LoadLayoutTileN(LocalTensor<float> x0,LocalTensor<float> x1,
        GlobalTensor<float> input,int s,int id,int blocks,int rows,int cols,int ld,
        TEventID (&m3m2)[2],TEventID (&m3v)[2],TEventID (&v2m2)[2],TEventID (&m2m3)[2]) {
    const int r=id/blocks*64, c=id%blocks*64;
    if(r>=rows || c>=cols) return;
    auto x=s?x1:x0;
    const int h=min(64,rows-r), w=min(64,cols-c);
    const int padded=(w+7)/8*8;
    WaitFlag<HardEvent::MTE3_MTE2>(m3m2[s]);
    WaitFlag<HardEvent::MTE3_V>(m3v[s]);
    if(h<64 || padded<64) {
        Duplicate(x,0.f,4096);
        SetFlag<HardEvent::V_MTE2>(v2m2[s]); WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
    }
    DataCopyExtParams cp{uint16_t(h),uint32_t(w*4),uint32_t((ld-w)*4),uint32_t((64-padded)/8),0};
    DataCopyPad(x,input[static_cast<int64_t>(r)*ld+c],cp,
                DataCopyPadExtParams<float>{true,0,uint8_t(padded-w),0.f});
    SetFlag<HardEvent::MTE2_MTE3>(m2m3[s]);
}
#endif

// All logical and padding tiles have exactly one AIV owner. A padded
// product can have a wholly empty final 64-row or 64-column tile. Never
// form a source address for such a tile. Cropping uses only live tiles.
PACO_PHASE void Layout(GM_ADDR src,GM_ADDR dst,int rows,int cols,int ld,int pitch,
                       bool transpose,int paddedRows) {
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    // Double-buffered 64x64 tiles + immutable zero tile + optional transpose map (96 KiB UB).
    pipe.InitBuffer(buf,6*4096*4);
    auto base=buf.Get<float>();
    auto x0=base, x1=base[4096], y0=base[8192], y1=base[12288], zeroTile=base[16384];
    auto offsets=base[20480].ReinterpretCast<uint32_t>();
    GlobalTensor<float> input,output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(src));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dst));
    const bool extend=paddedRows!=0;
    const int blocks=extend?pitch/64:(cols+63)/64;
    const int total=blocks*(extend?paddedRows/64:(rows+63)/64);
    const int first=GetBlockIdx();
    if(first<total) {
        Duplicate(zeroTile,0.f,4096);
        if(transpose) {
            for(int j=0;j<64;++j) offsets.SetValue(j,256*j);
            PipeBarrier<PIPE_ALL>();
            auto idx=offsets.ReinterpretCast<int32_t>();
            for(int i=1;i<64;++i) Adds(idx[64*i],idx,i*4,64);
        }
        PipeBarrier<PIPE_ALL>();
    }
    if(transpose) {
        TEventID m2v[2],v2m2[2],v2m3[2],m3v[2];
        for(int s=0;s<2;++s) {
            m2v[s]=pipe.AllocEventID<HardEvent::MTE2_V>();
            v2m2[s]=pipe.AllocEventID<HardEvent::V_MTE2>();
            v2m3[s]=pipe.AllocEventID<HardEvent::V_MTE3>();
            m3v[s]=pipe.AllocEventID<HardEvent::MTE3_V>();
            SetFlag<HardEvent::V_MTE2>(v2m2[s]);
            SetFlag<HardEvent::MTE3_V>(m3v[s]);
        }
        if(first<total) LoadLayoutTileT(x0,x1,input,0,first,blocks,rows,cols,ld,v2m2,m2v);
        int slot=0;
        for(int id=first;id<total;id+=40,slot^=1) {
            if(id+40<total) LoadLayoutTileT(x0,x1,input,slot^1,id+40,blocks,rows,cols,ld,v2m2,m2v);
            const int r=id/blocks*64, c=id%blocks*64;
            if(r>=rows || c>=cols) {
                input_vector::Store(output[static_cast<int64_t>(r)*pitch+c],zeroTile,64,64,pitch,64);
                continue;
            }
            const int h=min(64,rows-r), w=min(64,cols-c);
            auto x=slot?x1:x0, y=slot?y1:y0;
            WaitFlag<HardEvent::MTE2_V>(m2v[slot]);
            WaitFlag<HardEvent::MTE3_V>(m3v[slot]);
            Gather(y,x,offsets,0,4096);
            SetFlag<HardEvent::V_MTE2>(v2m2[slot]);
            SetFlag<HardEvent::V_MTE3>(v2m3[slot]); WaitFlag<HardEvent::V_MTE3>(v2m3[slot]);
            input_vector::Store(output[static_cast<int64_t>(r)*pitch+c],y,extend?64:h,extend?64:w,pitch,64);
            SetFlag<HardEvent::MTE3_V>(m3v[slot]);
        }
        for(int s=0;s<2;++s) {
            WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
            WaitFlag<HardEvent::MTE3_V>(m3v[s]);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(m2v[s]);
            pipe.ReleaseEventID<HardEvent::V_MTE2>(v2m2[s]);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(v2m3[s]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(m3v[s]);
        }
    } else {
        TEventID v2m2[2],m2m3[2],m3m2[2],m3v[2];
        for(int s=0;s<2;++s) {
            v2m2[s]=pipe.AllocEventID<HardEvent::V_MTE2>();
            m2m3[s]=pipe.AllocEventID<HardEvent::MTE2_MTE3>();
            m3m2[s]=pipe.AllocEventID<HardEvent::MTE3_MTE2>();
            m3v[s]=pipe.AllocEventID<HardEvent::MTE3_V>();
            SetFlag<HardEvent::MTE3_MTE2>(m3m2[s]);
            SetFlag<HardEvent::MTE3_V>(m3v[s]);
        }
        if(first<total) LoadLayoutTileN(x0,x1,input,0,first,blocks,rows,cols,ld,m3m2,m3v,v2m2,m2m3);
        int slot=0;
        for(int id=first;id<total;id+=40,slot^=1) {
            if(id+40<total) LoadLayoutTileN(x0,x1,input,slot^1,id+40,blocks,rows,cols,ld,m3m2,m3v,v2m2,m2m3);
            const int r=id/blocks*64, c=id%blocks*64;
            if(r>=rows || c>=cols) {
                input_vector::Store(output[static_cast<int64_t>(r)*pitch+c],zeroTile,64,64,pitch,64);
                continue;
            }
            const int h=min(64,rows-r), w=min(64,cols-c);
            auto x=slot?x1:x0;
            WaitFlag<HardEvent::MTE2_MTE3>(m2m3[slot]);
            input_vector::Store(output[static_cast<int64_t>(r)*pitch+c],x,extend?64:h,extend?64:w,pitch,64);
            SetFlag<HardEvent::MTE3_MTE2>(m3m2[slot]);
            SetFlag<HardEvent::MTE3_V>(m3v[slot]);
        }
        for(int s=0;s<2;++s) {
            WaitFlag<HardEvent::MTE3_MTE2>(m3m2[s]);
            WaitFlag<HardEvent::MTE3_V>(m3v[s]);
            pipe.ReleaseEventID<HardEvent::V_MTE2>(v2m2[s]);
            pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(m2m3[s]);
            pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(m3m2[s]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(m3v[s]);
        }
    }
    PipeBarrier<PIPE_MTE3>();
#endif
}

__aicore__ inline GM_ADDR PackRows(GM_ADDR src,GM_ADDR scratch,int m,int k,int rows,int depth,bool transpose) {
    if(!transpose && m==rows && k==depth) return src;
    Layout(src,scratch,m,k,transpose?m:k,depth,transpose,rows);
    return scratch;
}

// Both operands are rows of length K. Defer cropping until FIX has
// finished all complete tiles, including the last partial row/column.
PACO_PHASE void Product(Plan p,GM_ADDR left,GM_ADDR right,GM_ADDR dest,
                        int m,int n,int k,bool tx=false,bool ty=false) {
    const int rows=ProductExtent(m,p->n),cols=ProductExtent(n,p->n),depth=ProductExtent(k,p->n);
    Address x=PackRows(left,p->x,m,k,rows,depth,tx),y=PackRows(right,p->y,n,k,cols,depth,ty);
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
        Layout(out,dest,m,n,cols,n,false,0);
        DeviceBarrier();
    }
}

PACO_PHASE void Basis(Plan p,GM_ADDR left,GM_ADDR right,int mode,bool first,GM_ADDR times,int at) {
    const int n=p->n;
    const bool gram=left==right;
    const int shape=gram?(first?4:1):2;
    const int group=mode==1?p->group:0;
    const int width=mode==2?ProductExtent(n,n):n;
    Address result=width==n?p->w:p->z;
    if(width!=n) {
        left=PackRows(left,p->x,n,n,width,width,false);
        right=gram?left:PackRows(right,p->y,n,n,width,width,false);
        DeviceBarrier();
    } else if(group) {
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
        // When seeding from FP16 V_hat (shape==2, !gram, first step), V_hat is already
        // FP16 precision; HF32 gives 1.54x faster Cube GEMM for the subspace product W=B*V_hat.
        const bool useHf32 = !group && !gram && first && width >= 1024;
        if(group) RowProduct<half>().Run(pipe,left,right,p->w,n,group,shape);
        else RowProduct<float>().Run(pipe,left,right,result,width,0,shape,0,0,0,1,useHf32);
#endif
        DeviceBarrier();
    }
    Stamp(times,at+1);
    if(mode && gram) {
#ifdef __DAV_C220_VEC__
        TPipe pipe;
        MirrorGram().Run(pipe,result,width);
#endif
        DeviceBarrier();
    }
    if(width!=n) {
        // Only the logical Gram is passed to QR. Both the mirrored lower
        // triangle and the diagonal tiles are complete before cropping.
        Layout(result,p->w,n,n,width,n,false,0);
        DeviceBarrier();
    }
    Stamp(times,at+2);
}

// L^T A or Q1^T R0 for a left-orthogonal update, A V for a right refresh. Each
// anti-diagonal is one exact INT32 accumulation. For narrow packed products
// dispatch all six planes together, then merge once on the vector cores.
PACO_PHASE void Refresh(Plan p,GM_ADDR left,GM_ADDR right,GM_ADDR dest,int m,
                        bool leftIsOrthogonal,bool transposeLeft,
                        bool localR=false,bool transposeRight=true) {
    const int n=p->n,rows=ProductExtent(m,n),cols=ProductExtent(n,n);
    const int count=rows*cols;
    auto x=PackRows(left,p->x,m,n,rows,cols,transposeLeft);
    auto y=PackRows(right,p->y,n,n,cols,cols,transposeRight);
    DeviceBarrier();
    constexpr int digits=projection_contract::kDigits;
    constexpr float initial=projection_contract::kInitialScale;
    static_assert(projection_contract::kFinalExponent==-51 && digits==6 &&
                  projection_contract::kLocalExponent==-45 &&
                  projection_contract::kRadix==256 && initial==64.f);
    // The orthogonal factor is bounded by one, A by two. At most a
    // single carry enters their leading digits. R may reach 2 sqrt(h),
    // so give it a scale of 1/2. The last 5 planes contribute 40 bits.
    const float finalScale=localR?0x1p-45f:0x1p-51f;
#ifdef __DAV_C220_VEC__
    mp_projection(x,p->digitsX,p->mergeDone,count,0,0,digits,leftIsOrthogonal?initial:initial/2);
    mp_projection(y,p->digitsY,p->mergeDone+40*64,cols*cols,0,0,digits,
                  localR?.5f:leftIsOrthogonal?initial/2:initial);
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
        Layout(result,dest,m,n,cols,n,false,0);
        DeviceBarrier();
    }
}
} // namespace paco
