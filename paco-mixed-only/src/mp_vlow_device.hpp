#pragma once
#include <kernel_operator.h>
#include "input_vector.hpp"
#include "jacobi_floor.hpp"
#include "rectangular_row_schedule.hpp"
#include "rectangular_vector.hpp"
using namespace AscendC;

namespace {
__aicore__ inline void PublishMpVlowLane(GM_ADDR completion,int lane,int tag,int count,int weak=0)
{
    GlobalTensor<int32_t> done;
    done.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(completion));
    done.SetValue(lane*16,tag);
    done.SetValue(lane*16+1,lane);
    done.SetValue(lane*16+2,count);
    done.SetValue(lane*16+3,weak);
    DataSyncBarrier<MemDsbT::DDR>();
    DataCacheCleanAndInvalid<int32_t,CacheLine::SINGLE_CACHE_LINE,
        DcciDst::CACHELINE_OUT>(done[lane*16]);
    DataSyncBarrier<MemDsbT::DDR>();
}

}

// The last eight normalized singular values are independent after Jacobi.
// The supplied row is in [logical K-8, logical K). Each task reads
// only its own W^T and J^T rows, plus the common unmodified triangle.
__aicore__ inline int RefineRightRow(GM_ADDR triangle,GM_ADDR wt,GM_ADDR jt,
                                     GM_ADDR sigma,GM_ADDR microDone,int row) {
#ifdef __DAV_C220_VEC__
    constexpr int n=64, nn=n*n;
    GlobalTensor<float> matrix,rows,basis,norms;
    GlobalTensor<int32_t> record;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triangle));
    rows.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(wt));
    basis.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(jt));
    norms.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
    record.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(microDone));
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,20*1024);
    auto r=buf.Get<float>(),both=r[nn],trial=both[n],j=trial[n];
    auto prod=j[n],partial=prod[2*n],sums=partial[16],values=sums[8];
    auto state=values[n].ReinterpretCast<int32_t>();
    static_assert(nn+6*n+16+8+8<=20*256);
    const int m2s=pipe.FetchEventID(HardEvent::MTE2_S);
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2s=pipe.FetchEventID(HardEvent::V_S);
    const int s2v=pipe.FetchEventID(HardEvent::S_V);
    DataCopy(values,norms,n);
    DataCopy(state,record,8);
    SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
    const float top=values.GetValue(0),s=values.GetValue(row);
    if(state.GetValue(3)!=1 || !(s>0.f && 1024.f*s<top)) return 0;
    DataCopy(r,matrix,nn);
    DataCopy(both,rows[row*n],n);
    DataCopy(j,basis[row*n],n);
    SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    Copy(trial,both,uint64_t(n),1,{1,1,8,8});
    float before=0.f,after=0.f,change=0.f;
    for(int i=n-1;i>=0;--i) {
        // Use the same grouping as MicroJacobi<64>::RowSums. This
        // correction may touch coordinate i only after all larger ones.
        Mul(prod,both,r[i*n],uint64_t(n),2,{1,1,1,8,8,0});
        BlockReduceSum(partial,prod,2,64,1,1,8);
        BlockReduceSum(sums,partial,1,16,1,1,8);
        SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
        const float d=r.GetValue(i*n+i);
        const float mag=d<0.f?-d:d;
        const float target=s*j.GetValue(i);
        const float base=target-sums.GetValue(0);
        float err=target-sums.GetValue(1);
        if(mag>32.f*s && mag>1e-25f) {
            const float old=trial.GetValue(i);
            const float next=old+err/d,delta=next-old;
            if(!(delta>=-1e-5f && delta<=1e-5f)) return 0;
            change+=delta*delta;
            if(!(change<1e-10f)) return 0;
            trial.SetValue(i,next);
            err-=d*delta;
        }
        before+=base*base;
        after+=err*err;
        SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
    }
    if(after<0.25f*before) {
        const int s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
        const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
        SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopy(rows[row*n],trial,n);
        const int m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
        return 1;
    }
#endif
    return 0;
}

// Lane 0 (or lane 8 for the parallel tail) owns the complete spectrum.
// The lower bound search covers only the original K coordinates. Publish
// the size of the weak tail in the same completion line as the scaling.
__aicore__ inline int RestoreSpectrum(GM_ADDR sigma,GM_ADDR output,int n,int k,float scale) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,8192*4);
    auto values=buf.Get<float>();
    GlobalTensor<float> norms,dest;
    norms.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    DataCopyExtParams cp{1,uint32_t(n*4),0,0,0};
    DataCopyPad(values,norms,cp,DataCopyPadExtParams<float>{false,0,0,0.f});
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    Muls(values,values,scale,n);
    const int v2s=pipe.FetchEventID(HardEvent::V_S);
    SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
    const float bound=2.f*sqrt(n>64?blocked_jacobi::kBlockGramFloor:blocked_jacobi::kMinGramDiagonal)*values.GetValue(0);
    int first=k;
    if(values.GetValue(k-1)<=bound) {
        int lo=0;
        while(lo<first) {
            int mid=(lo+first)/2;
            if(values.GetValue(mid)>bound) lo=mid+1;
            else first=mid;
        }
    }
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
    DataCopyPad(dest,values,cp);
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    return k-first;
}

// Only invoked for a weak tail. Assign each direction to a single AIV,
// including all writes to its row (tall) or column (wide). Pack the
// transposed QR input, then align the Q columns with the original signs.
template<bool align>
__aicore__ inline void NullRows(GM_ADDR vectors,GM_ADDR basis,GM_ADDR sigma,
                               int k,int stride,bool wide,int first) {
    constexpr int block=1024;
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,160*1024);
    GlobalTensor<float> v,q,s;
    v.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vectors));
    q.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(basis));
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
    auto x=storage.Get<float>(),y=x[8192],scratch=y[8192],tmp=scratch[8192],result=tmp[8192];
    auto offsets=result[256].ReinterpretCast<uint32_t>();
    const int lane=GetBlockIdx();
    if(lane+(align?first:0)>=k) return;
    for(int i=0;i<min(k,block);++i) offsets.SetValue(i,32*i);
    const int s2v=pipe.FetchEventID(HardEvent::S_V);
    SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
    if constexpr(!align) {
        input_vector::Load(y,s,1,k,k,1,(k+7)/8*8);
        const int m2s=pipe.FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
    }
    const int pitch=(k+7)/8*8;
    for(int i=lane+(align?first:0);i<k;i+=40) {
        const bool zero=!align && y.GetValue(i)==0.f;
        if(zero) Duplicate(x,0.f,pitch);
        else if(!wide) input_vector::Load(x,v[i*stride],1,k,k,1,pitch);
        for(int j=0;j<k && (align || (wide && !zero));j+=block) {
            const int len=min(k-j,block);
            if(wide) {
                DataCopyExtParams cp{uint16_t(len),4,uint32_t((stride-1)*4),0,0};
                DataCopyPad(scratch,v[j*stride+i],cp,DataCopyPadExtParams<float>{false,0,0,0.f});
                PipeBarrier<PIPE_ALL>(); // strided MTE2 load -> gather
                Gather(x[j],scratch,offsets,0,len);
                PipeBarrier<PIPE_ALL>(); // release the strided scratch
            }
            if constexpr(align) {
                DataCopyExtParams cp{uint16_t(len),4,uint32_t((k-1)*4),0,0};
                DataCopyPad(scratch,q[j*k+i],cp,DataCopyPadExtParams<float>{false,0,0,0.f});
                PipeBarrier<PIPE_ALL>();
                Gather(y[j],scratch,offsets,0,len);
                PipeBarrier<PIPE_ALL>();
            }
        }
        PipeBarrier<PIPE_ALL>(); // row is ready for the dot product or the QR input store
        if constexpr(!align) {
            input_vector::Store(q[i*k],x,1,k,k,pitch);
        } else {
            Mul(tmp,x,y,k);
            PipeBarrier<PIPE_V>();
            ReduceSum(result,tmp,scratch,k);
            const int v2s=pipe.FetchEventID(HardEvent::V_S);
            SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
            if(result.GetValue(0)<0.f) Muls(y,y,-1.f,k);
            PipeBarrier<PIPE_ALL>();
            if(!wide) input_vector::Store(v[i*stride],y,1,k,k,pitch);
            else for(int j=0;j<k;j+=block) {
                const int len=min(k-j,block);
                Brcb(scratch,y[j],(len+7)/8,{1,8});
                PipeBarrier<PIPE_ALL>(); // one scalar per 32-byte source block
                DataCopyExtParams cp{uint16_t(len),4,0,uint32_t((stride-1)*4),0};
                DataCopyPad(v[j*stride+i],scratch,cp);
                PipeBarrier<PIPE_ALL>();
            }
        }
        PipeBarrier<PIPE_ALL>(); // release the row after MTE3
    }
}

// The final right product after polishing is X * Y^T, with X and Y both
// row-orthogonal. Rounding a 64-term dot in one pass can lose the entire
// correction in the weakest directions. Split 2048*x into an integer and
// a residual in [-1/2,1/2]. The integer row norm is <= 2048*||x|| + 4,
// so the dominant dot, even summed in absolute value, fits in 24 bits
// for the near-unit rows of both factors. Round the three small terms
// separately, combine them, and add the integer dot only once.
__aicore__ inline void MpVlowRight64(
    GM_ADDR x,GM_ADDR y,GM_ADDR output,GM_ADDR completion,int k)
{
#ifdef __DAV_C220_VEC__
    constexpr int n=64, nn=n*n, panel=nn+2*n;
    const int lane=GetBlockIdx();
    // 24 lanes own two consecutive rows, the other 16 own one.
    const int rows=lane<24?2:1;
    const int first=lane+(lane<24?lane:24);
    const int valid=min(rows,max(0,k-first));
    if(!valid) {
        PublishMpVlowLane(completion,lane,0x564c5236,0);
        return;
    }
    GlobalTensor<float> left,right,dst;
    left.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
    right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,112*1024);
    auto lo=storage.Get<float>(), hi=lo[panel], prod=hi[panel];
    auto partial=prod[4*nn], sums=partial[4*nn/8], result=sums[4*n];
    static_assert(2*panel+4*nn+4*nn/8+6*n<=112*256);
    // Integer conversion scratch dies when both split planes are ready.
    auto nearest=prod.ReinterpretCast<int32_t>();
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    DataCopy(lo,right,nn);
    DataCopy(lo[nn],left[first*n],rows*n);
    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    const int count=nn+rows*n;
    Muls(lo,lo,2048.f,count);
    Cast(nearest,lo,RoundMode::CAST_RINT,count);
    Cast(hi,nearest,RoundMode::CAST_NONE,count);
    Sub(lo,lo,hi,count);
    const BinaryRepeatParams dot{1,1,1,8,0,8};
    for(int i=0;i<rows;++i) {
        const int pos=nn+i*n;
        Mul(prod,hi[pos],hi,uint64_t(n),n,dot);
        Mul(prod[nn],hi[pos],lo,uint64_t(n),n,dot);
        Mul(prod[2*nn],lo[pos],hi,uint64_t(n),n,dot);
        Mul(prod[3*nn],lo[pos],lo,uint64_t(n),n,dot);
        BlockReduceSum(partial,prod,128,64,1,1,8);
        BlockReduceSum(partial[2*nn/8],prod[2*nn],128,64,1,1,8);
        BlockReduceSum(sums,partial,32,64,1,1,8);
        Add(sums[n],sums[n],sums[2*n],n);
        Add(sums[n],sums[n],sums[3*n],n);
        Add(sums,sums,sums[n],n);
        Muls(result[i*n],sums,0x1p-22f,n);
    }
    SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
    // Drop artificial rows and columns before DMA. Use a compact GM
    // destination even when the final row ends in a partial block.
    input_vector::Store(dst[first*k],result,valid,k,k,n);
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    PublishMpVlowLane(completion,lane,0x564c5236,valid);
#endif
}
