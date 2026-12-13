#include <kernel_operator.h>
#include "rectangular_row_schedule.hpp"
#include "rectangular_vector.hpp"
using namespace AscendC;

namespace {
__aicore__ inline void PublishMpVlowLane(GM_ADDR completion,int lane,int tag,int count)
{
    GlobalTensor<int32_t> done;
    done.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(completion));
    done.SetValue(lane*16,tag);
    done.SetValue(lane*16+1,lane);
    done.SetValue(lane*16+2,count);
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

__aicore__ inline void MpVlowScaleResults(
    GM_ADDR sigma,GM_ADDR bout,GM_ADDR completion,int m,int n,float scale)
{
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<float> s,b;
    s.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
    b.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bout));
    TPipe pipe; TBuf<TPosition::VECCALC> storage; pipe.InitBuffer(storage,32*1024);
    LocalTensor<float> x=storage.Get<float>();
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V),v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V),m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    for(int64_t base=static_cast<int64_t>(lane)*2048;base<n;base+=static_cast<int64_t>(lanes)*2048) {
        const int64_t remaining=static_cast<int64_t>(n)-base;
        const int len=static_cast<int>(remaining<2048?remaining:2048);
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopyExtParams cp{1,static_cast<uint32_t>(len*4),0,0,0};
        DataCopyPad(x,s[base],cp,DataCopyPadExtParams<float>{false,0,0,0});
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        Muls(x,x,scale,len);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyPad(s[base],x,cp);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    const int64_t matrixCount=static_cast<int64_t>(m)*n;
    for(int64_t base=static_cast<int64_t>(lane)*2048;base<matrixCount;base+=static_cast<int64_t>(lanes)*2048) {
        const int64_t remaining=matrixCount-base;
        const int len=static_cast<int>(remaining<2048?remaining:2048);
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopyExtParams cp{1,static_cast<uint32_t>(len*4),0,0,0};
        DataCopyPad(x,b[base],cp,DataCopyPadExtParams<float>{false,0,0,0});
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        Muls(x,x,scale,len);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyPad(b[base],x,cp);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    PublishMpVlowLane(completion,lane,0x564c5343,0);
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
    // SVD by completing the zeroed outputs with the first n identity columns.
    for(int i=lane;i<n;i+=lanes) {
        const int64_t diagonal=static_cast<int64_t>(i)*n+i;
        if (vt) right.SetValue(diagonal,1.0f);
        if(computeU) left.SetValue(diagonal,1.0f);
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
    GM_ADDR completion,int n)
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
    for(int r=lane;r<n;r+=lanes) {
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
    if(mode==0) MpVlowRowNorms(a1,rowNorms,completion,m,n,np);
    else if(mode==1) MpVlowSortOrder(rowNorms,sortWorkspace,rowOrder,
        inverseRowOrder,completion,m,n);
    else if(mode==2) MpVlowReorderInputs(a1,a2,a1Sorted,a2Sorted,
        rowOrder,completion,m,n,np);
    else if(mode==3) MpVlowCastF32ToF16(input,output,completion,count);
    else if(mode==4) MpVlowCastF16ToF32(input,output,completion,count);
    else if(mode==5) MpVlowScaleResults(sigma,bout,completion,m,n,scale);
    else if(mode==6) MpVlowUnpermuteU(sortedU,inverseRowOrder,outputU,
        completion,m,n);
    else if(mode==7) MpVlowUColumnNorms(outputU,inverseNorms,completion,m,n);
    else if(mode==8) MpVlowApplyUColumnNorms(outputU,inverseNorms,
        completion,m,n);
    else if(mode==9) MpVlowScaleVtRows(sigma,input,output,completion,n);
    else if(mode==10) MpVlowZeroFactors(input,output,completion,m,n,count!=0);
}
