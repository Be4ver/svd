#include <kernel_operator.h>
using namespace AscendC;
// One entry per library works around CANN 8.2.RC1's second-entry metadata bug.
// Disjoint row owners; stream dependency publishes the complete permutation.
extern "C" __global__ __aicore__ void mp_q_reorder(GM_ADDR input,GM_ADDR output,GM_ADDR order,int32_t m,int32_t width,int32_t rank,GM_ADDR completion,int32_t normalizeRows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe; TBuf<TPosition::VECCALC> buf;
#if SVD_TILED_SQUARE
    // At width 16384 the square and input consume 128 KiB. Only
    // ceil(width/64) partial sums and their reductions need scratch.
    const int span=width>8192?16384:8192;
    const int cells=normalizeRows?2*span+8192:span;
#else
    constexpr int span=8192;
    const int cells=normalizeRows?3*span:span;
#endif
    pipe.InitBuffer(buf,cells*4+32);
    auto row=buf.Get<float>(),record=row[cells];
    GlobalTensor<float> src,dst,done; GlobalTensor<int32_t> perm;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    done.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(completion));
    perm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(order));
    const int ready=pipe.FetchEventID(HardEvent::MTE2_MTE3),free=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    const int scalar=pipe.FetchEventID(HardEvent::S_MTE3);
    const int v2m2=pipe.FetchEventID(HardEvent::V_MTE2),m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2s=pipe.FetchEventID(HardEvent::V_S),s2v=pipe.FetchEventID(HardEvent::S_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V);
    const int paddedWidth=(width+31)/32*32;
    float maximumDefect=0.0f;
    int normalizedCount=0,invalidCount=0;
    for(int i=GetBlockIdx();i<m;i+=GetBlockNum()) {
        const int from=i<rank?perm.GetValue(i):i;
        const bool normalize=normalizeRows && i<rank;
        if(normalize) {
            Duplicate(row,0.0f,paddedWidth);
            SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
        }
        DataCopyPad(row,src[static_cast<int64_t>(from)*width],DataCopyExtParams{1,static_cast<uint32_t>(width*4),0,0,0},
                    DataCopyPadExtParams<float>{normalize,0,static_cast<uint8_t>(normalize?(8-width%8)%8:0),0});
        if(normalize) {
            SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
            Mul(row[span],row,row,paddedWidth);
            ReduceSum(record,row[span],row[2*span],paddedWidth);
            SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
            const float sum=record.GetValue(0);
            const bool valid=sum>0.0f && sum<3.402823466e38f;
            if(!valid) ++invalidCount;
            const float defect=sum>1.0f?sum-1.0f:1.0f-sum;
            if(defect>maximumDefect) maximumDefect=defect;
            const float factor=valid?1.0f/sqrt(sum):1.0f;
            SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
            Muls(row,row,factor,paddedWidth);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            ++normalizedCount;
        } else {
            SetFlag<HardEvent::MTE2_MTE3>(ready); WaitFlag<HardEvent::MTE2_MTE3>(ready);
        }
        DataCopyPad(dst[static_cast<int64_t>(i)*width],row,DataCopyExtParams{1,static_cast<uint32_t>(width*4),0,0,0});
        if(normalizeRows) {
            SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
        }
        SetFlag<HardEvent::MTE3_MTE2>(free); WaitFlag<HardEvent::MTE3_MTE2>(free);
    }
    record.SetValue(0,16384.0f); record.SetValue(1,static_cast<float>(GetBlockIdx()));
    record.SetValue(2,maximumDefect); record.SetValue(3,static_cast<float>(normalizedCount));
    record.SetValue(4,static_cast<float>(invalidCount));
    SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
    DataCopy(done[GetBlockIdx()*8],record,8);
}
