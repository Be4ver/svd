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
    DataCacheCleanAndInvalid<int32_t,CacheLine::SINGLE_CACHE_LINE,
        DcciDst::CACHELINE_OUT>(done[lane*16]);
}

__aicore__ inline void CopyRowsFloat(
    GlobalTensor<float> input,GlobalTensor<float> output,
    LocalTensor<float> row,int inputOffset,int outputOffset,int elements,
    int m2v,int v2m3,int m3v,int m3m2)
{
    SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
    DataCopy(row,input[inputOffset],elements);
    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
    DataCopy(output[outputOffset],row,elements);
    SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
}
}

__aicore__ inline void MpVlowRowNorms(
    GM_ADDR a1,GM_ADDR rowNorms,GM_ADDR completion,int m,int n,int np)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<half> input; input.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a1));
    GlobalTensor<float> output; output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rowNorms));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,180*1024);
    LocalTensor<float> row=storage.Get<float>();
    LocalTensor<float> square=row[8192];
    LocalTensor<float> reduction=row[16384];
    LocalTensor<float> norms=row[24576];
    LocalTensor<half> halfRow=row.ReinterpretCast<half>()[65536];
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2s=pipe.FetchEventID(HardEvent::V_S);
    const int s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    const int rangeStart=blocked_jacobi::RectRowPartition(m,lane,lanes).begin;
    const int rangeEnd=blocked_jacobi::RectRowPartition(m,lane,lanes).end;
    int localCount=0;
    for(int r=rangeStart;r<rangeEnd;++r) {
        DataCopy(halfRow,input[static_cast<int64_t>(r)*np],np);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        Cast(row,halfRow,RoundMode::CAST_NONE,np);
        Mul(square,row,row,np);
        ReduceSum(reduction,square,row,np);
        SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
        norms.SetValue(localCount++,sqrt(reduction.GetValue(0)));
    }
    if(localCount>0) {
        SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
        DataCopyExtParams cp{1,static_cast<uint32_t>(localCount*4),0,0,0};
        DataCopyPad(output[rangeStart],norms,cp);
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    }
    DataSyncBarrier<MemDsbT::DDR>();
    PublishMpVlowLane(completion,lane,0x564c4e52,localCount);
#endif
}

__aicore__ inline void MpVlowSortOrder(
    GM_ADDR rowNorms,GM_ADDR sortWorkspace,GM_ADDR rowOrder,
    GM_ADDR inverseRowOrder,GM_ADDR completion,int m,int n)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx();
    GlobalTensor<float> norms; norms.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rowNorms));
    GlobalTensor<float> scratch; scratch.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sortWorkspace));
    GlobalTensor<uint32_t> order; order.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rowOrder));
    GlobalTensor<uint32_t> inverse; inverse.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(inverseRowOrder));
    RectVector op; op.Init(max(m,n));
    // SortRows assigns independent matrices to AIVs. Batch one has a single
    // sort owner; row-norm generation and the following gather are parallel.
    op.SortRows(norms,order,inverse,scratch,m,1,(m+63)/64*64,(n+31)/32*32);
    PublishMpVlowLane(completion,lane,0x564c534f,lane==0?m:0);
#endif
}

__aicore__ inline void MpVlowReorderInputs(
    GM_ADDR a1,GM_ADDR a2,GM_ADDR a1Sorted,GM_ADDR a2Sorted,
    GM_ADDR rowOrder,GM_ADDR completion,int m,int n,int np)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<half> x1,x1s;
    GlobalTensor<float> x2,x2s;
    GlobalTensor<uint32_t> order;
    x1.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a1));
    x1s.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(a1Sorted));
    x2.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2));
    x2s.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a2Sorted));
    order.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rowOrder));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,64*1024);
    LocalTensor<float> row=storage.Get<float>();
    LocalTensor<half> halfRow=row.ReinterpretCast<half>()[16384];
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V);
    const int m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    int owned=0;
    for(int r=lane;r<m;r+=lanes) {
        const int source=static_cast<int>(order.GetValue(r));
        CopyRowsFloat(x2,x2s,row,source*np,r*np,np,m2v,v2m3,m3v,m3m2);
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopy(halfRow,x1[source*np],np);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopy(x1s[r*np],halfRow,np);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
        ++owned;
    }
    DataSyncBarrier<MemDsbT::DDR>();
    PublishMpVlowLane(completion,lane,0x564c524f,owned);
#endif
}

__aicore__ inline void MpVlowCastF32ToF16(
    GM_ADDR input,GM_ADDR output,GM_ADDR completion,int64_t count)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<float> src; src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    GlobalTensor<half> dst; dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(output));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,64*1024);
    LocalTensor<float> f=storage.Get<float>(); LocalTensor<half> h=f.ReinterpretCast<half>()[8192];
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V),v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V),m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    for(int64_t base=static_cast<int64_t>(lane)*4096;base<count;base+=static_cast<int64_t>(lanes)*4096) {
        const int64_t remaining=count-base;
        const int len=static_cast<int>(remaining<4096?remaining:4096);
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopyPadExtParams<float> pad{false,0,0,0};
        DataCopyExtParams cp{1,static_cast<uint32_t>(len*4),0,0,0};
        DataCopyPad(f,src[base],cp,pad);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        Cast(h,f,RoundMode::CAST_RINT,len);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyExtParams out{1,static_cast<uint32_t>(len*2),0,0,0};
        DataCopyPad(dst[base],h,out);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    PublishMpVlowLane(completion,lane,0x564c4332,0);
#endif
}

__aicore__ inline void MpVlowCastF16ToF32(
    GM_ADDR input,GM_ADDR output,GM_ADDR completion,int64_t count)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<half> src; src.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(input));
    GlobalTensor<float> dst; dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,64*1024);
    LocalTensor<float> f=storage.Get<float>(); LocalTensor<half> h=f.ReinterpretCast<half>()[8192];
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V),v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V),m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    for(int64_t base=static_cast<int64_t>(lane)*4096;base<count;base+=static_cast<int64_t>(lanes)*4096) {
        const int64_t remaining=count-base;
        const int len=static_cast<int>(remaining<4096?remaining:4096);
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopyExtParams cp{1,static_cast<uint32_t>(len*2),0,0,0};
        DataCopyPad(h,src[base],cp,DataCopyPadExtParams<half>{false,0,0,0});
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        Cast(f,h,RoundMode::CAST_NONE,len);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyExtParams out{1,static_cast<uint32_t>(len*4),0,0,0};
        DataCopyPad(dst[base],f,out);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    PublishMpVlowLane(completion,lane,0x564c4633,0);
#endif
}


__aicore__ inline void MpVlowZeroFactors(
    GM_ADDR vt,GM_ADDR outputU,GM_ADDR completion,int m,int n,bool computeU)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<float> right;
    if (vt) right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vt));
    GlobalTensor<float> left;
    if(computeU) left.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outputU));
    int owned=0;
    // The zero matrix has no preferred singular vectors.  Return a valid thin
    // SVD using the actual row strides of thin U and V^T.
    const int rank=m<n?m:n;
    for(int i=lane;i<rank;i+=lanes) {
        if (vt) right.SetValue(static_cast<int64_t>(i)*n+i,1.0f);
        if(computeU) left.SetValue(static_cast<int64_t>(i)*rank+i,1.0f);
        ++owned;
    }
    DataSyncBarrier<MemDsbT::DDR>();
    PublishMpVlowLane(completion,lane,0x564c5a46,owned);
#endif
}

__aicore__ inline void MpVlowUnpermuteU(
    GM_ADDR sortedU,GM_ADDR inverseRowOrder,GM_ADDR outputU,
    GM_ADDR completion,int m,int n)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<float> src,dst;
    GlobalTensor<uint32_t> inverse;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sortedU));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outputU));
    inverse.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(inverseRowOrder));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,64*1024);
    LocalTensor<float> row=storage.Get<float>();
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V),v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V),m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    for(int original=lane;original<m;original+=lanes) {
        const int sorted=static_cast<int>(inverse.GetValue(original));
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopyExtParams cp{1,static_cast<uint32_t>(n*4),0,0,0};
        DataCopyPad(row,src[static_cast<int64_t>(sorted)*n],cp,
                    DataCopyPadExtParams<float>{false,0,0,0});
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyPad(dst[static_cast<int64_t>(original)*n],row,cp);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    PublishMpVlowLane(completion,lane,0x564c5550,0);
#endif
}

__aicore__ inline void MpVlowUColumnNorms(
    GM_ADDR u,GM_ADDR inverseNorms,GM_ADDR completion,int m,int n)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<float> matrix; matrix.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u));
    GlobalTensor<float> out; out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inverseNorms));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,64*1024);
    LocalTensor<float> norms=storage.Get<float>();
    const auto range=blocked_jacobi::RectRowPartition(n,lane,lanes);
    int columns=0;
    for(int col=range.begin;col<range.end;++col) {
        float norm2=0.0f;
        for(int row=0;row<m;++row) {
            const float value=matrix.GetValue(static_cast<int64_t>(row)*n+col);
            norm2+=value*value;
        }
        norms.SetValue(columns++,norm2>0.0f?1.0f/sqrt(norm2):1.0f);
    }
    if(columns>0) {
        const int s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
        const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
        SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
        DataCopyExtParams cp{1,static_cast<uint32_t>(columns*4),0,0,0};
        DataCopyPad(out[range.begin],norms,cp);
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    }
    PublishMpVlowLane(completion,lane,0x564c4e55,columns);
#endif
}

__aicore__ inline void MpVlowApplyUColumnNorms(
    GM_ADDR u,GM_ADDR inverseNorms,GM_ADDR completion,int m,int n)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<float> matrix,normInput;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(u));
    normInput.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inverseNorms));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,96*1024);
    LocalTensor<float> row=storage.Get<float>();
    LocalTensor<float> norms=row[8192];
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V);
    const int m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
    DataCopyExtParams normCopy{1,static_cast<uint32_t>(n*4),0,0,0};
    DataCopyPad(norms,normInput,normCopy,DataCopyPadExtParams<float>{false,0,0,0});
    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    const auto range=blocked_jacobi::RectRowPartition(m,lane,lanes);
    const int64_t bytes=static_cast<int64_t>(n)*4;
    for(int r=range.begin;r<range.end;++r) {
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopyExtParams rowCopy{1,static_cast<uint32_t>(bytes),0,0,0};
        DataCopyPad(row,matrix[static_cast<int64_t>(r)*n],rowCopy,
                    DataCopyPadExtParams<float>{false,0,0,0});
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        Mul(row,row,norms,n);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyPad(matrix[static_cast<int64_t>(r)*n],row,rowCopy);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    PublishMpVlowLane(completion,lane,0x564c4155,range.end-range.begin);
#endif
}

__aicore__ inline void MpVlowScaleVtRows(
    GM_ADDR sigma,GM_ADDR inputVt,GM_ADDR outputSigmaVt,
    GM_ADDR completion,int m,int n)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<float> s,src,dst;
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(inputVt));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outputSigmaVt));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,48*1024);
    LocalTensor<float> row=storage.Get<float>();
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V);
    const int m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    int count=0;
    for(int r=lane;r<m;r+=lanes) {
        const int64_t offset=static_cast<int64_t>(r)*n;
        const DataCopyExtParams cp{1,static_cast<uint32_t>(n*4),0,0,0};
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopyPadExtParams<float> pad{false,0,0,0};
        DataCopyPad(row,src[offset],cp,pad);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        Muls(row,row,s.GetValue(r),n);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyPad(dst[offset],row,cp);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
        ++count;
    }
    PublishMpVlowLane(completion,lane,0x564c5356,count);
#endif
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
    const float bound=2.f*sqrt(blocked_jacobi::kMinGramDiagonal)*values.GetValue(0);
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
    for(int i=lane+(align?first:0);i<k;i+=GetBlockNum()) {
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

#if SVD_TILED_SQUARE
#include "square_tile_vector.hpp"
#endif

// CANN 8.2.RC1 exports one Ascend C entry per library. Keep the small phase
// implementations inlined behind one mode-dispatched AIV entry point.
extern "C" __global__ __aicore__ void mp_vlow(
    GM_ADDR a1,GM_ADDR a2,GM_ADDR a1Sorted,GM_ADDR a2Sorted,
    GM_ADDR rowNorms,GM_ADDR sortWorkspace,GM_ADDR rowOrder,
    GM_ADDR inverseRowOrder,GM_ADDR completion,GM_ADDR input,GM_ADDR output,
    GM_ADDR sigma,GM_ADDR bout,GM_ADDR sortedU,GM_ADDR outputU,
    GM_ADDR inverseNorms,int mode,int m,int n,int np,int64_t count,float scale)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#if SVD_TILED_SQUARE
    if(mode>=13 && mode<=15) {
        MpSquareTile(input,output,completion,mode,m,n,np);
        return;
    }
#endif
    if(mode==0) MpVlowRowNorms(a1,rowNorms,completion,m,n,np);
    else if(mode==1) MpVlowSortOrder(rowNorms,sortWorkspace,rowOrder,
        inverseRowOrder,completion,m,n);
    else if(mode==2) MpVlowReorderInputs(a1,a2,a1Sorted,a2Sorted,
        rowOrder,completion,m,n,np);
    else if(mode==3) MpVlowCastF32ToF16(input,output,completion,count);
    else if(mode==4) MpVlowCastF16ToF32(input,output,completion,count);

    else if(mode==6) MpVlowUnpermuteU(sortedU,inverseRowOrder,outputU,
        completion,m,n);
    else if(mode==7) MpVlowUColumnNorms(outputU,inverseNorms,completion,m,n);
    else if(mode==8) MpVlowApplyUColumnNorms(outputU,inverseNorms,
        completion,m,n);
    else if(mode==9) MpVlowScaleVtRows(sigma,input,output,completion,m,n);
    else if(mode==10) MpVlowZeroFactors(input,output,completion,m,n,count!=0);
    else if(mode==11 && m==64 && n==64 && GetBlockNum()==40)
        MpVlowRight64(a1,a2,output,completion,np);
#ifdef __DAV_C220_VEC__
    else if(mode==5) {
        const int lane=GetBlockIdx();
        const int weak=lane==0?RestoreSpectrum(sigma,sigma,n,n,scale):0;
        PublishMpVlowLane(completion,lane,0x564c5343,0,weak);
    }
    else if(mode==16) NullRows<false>(input,output,sigma,m,n,np!=0,count);
    else if(mode==17) NullRows<true>(input,output,sigma,m,n,np!=0,count);
    else if(mode==12 && m==64 && n==64 && np>=8 && np<=64 && GetBlockNum()==40) {
        // Mode 12 uses np for the logical short dimension. A padded
        // solve corrects the last eight REAL rows, then submits its product
        // separately. Only a full tall panel can combine both operations.
        // Only lanes 32..39 read those rows, exactly one each. R and
        // the product destination are disjoint. Wide: the entire W^T
        // is used by every lane, so defer V W until the next stream task.
        const int lane=GetBlockIdx();
        const bool fused=count && np==64;
        const int i=fused?lane-32:lane;
        if(i>=0 && i<8) {
            const int kept=RefineRightRow(input,a1,a1Sorted,sigma,a2Sorted,np-8+i);
            PublishMpVlowLane(completion,i,0x564c5436,kept);
        } else if(lane==8) {
            const int weak=RestoreSpectrum(sigma,output,64,np,scale);
            PublishMpVlowLane(completion,lane,0x564c5436,64,weak);
        }
        if(fused) MpVlowRight64(a1,a2,bout,rowNorms,64);
    }
#endif
}
