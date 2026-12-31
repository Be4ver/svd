#pragma once
#include <kernel_operator.h>
using namespace AscendC;
// AIV row owners consume the permutation after the Jacobi barrier.
#ifdef __DAV_C220_VEC__
__aicore__ inline void FetchReorderRow(LocalTensor<float> base,GlobalTensor<float> src,
        LocalTensor<int32_t> perm,int s,int i,int span,int width,int paddedWidth,
        int rank,int32_t normalizeRows,TEventID (&freeSlot)[2],TEventID (&m3v)[2],TEventID (&v2m2)[2],
        TEventID (&m2v)[2],TEventID (&ready)[2]) {
    const int from=i<rank?perm.GetValue(i):i;
    const bool normalize=normalizeRows && i<rank;
    auto row=base[s*span];
    WaitFlag<HardEvent::MTE3_MTE2>(freeSlot[s]);
    if(normalize) {
        WaitFlag<HardEvent::MTE3_V>(m3v[s]);
        if(width<paddedWidth) {
            Duplicate(row,0.0f,paddedWidth);
            SetFlag<HardEvent::V_MTE2>(v2m2[s]); WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
        }
    }
    DataCopyPad(row,src[static_cast<int64_t>(from)*width],DataCopyExtParams{1,static_cast<uint32_t>(width*4),0,0,0},
                DataCopyPadExtParams<float>{normalize,0,static_cast<uint8_t>(normalize?(8-width%8)%8:0),0});
    if(normalize) SetFlag<HardEvent::MTE2_V>(m2v[s]);
    else SetFlag<HardEvent::MTE2_MTE3>(ready[s]);
}

__aicore__ inline void mp_q_reorder(GM_ADDR input,GM_ADDR output,GM_ADDR order,int32_t m,int32_t width,int32_t rank,GM_ADDR completion,int32_t normalizeRows) {
    TPipe pipe; TBuf<TPosition::VECCALC> buf;
    const bool doubleBuf = width <= 8192;
#if SVD_TILED_SQUARE
    // At width 16384 the square and input consume 128 KiB. Only
    // ceil(width/64) partial sums and their reductions need scratch.
    const int span=width>8192?16384:8192;
    const int cells=doubleBuf?(normalizeRows?4*span:2*span):(normalizeRows?2*span+8192:span);
#else
    constexpr int span=8192;
    const int cells=normalizeRows?4*span:2*span;
#endif
    // Load the rank permutation into UB via MTE2 instead of scalar GM reads so
    // repeated launches never observe stale scalar D-cache lines after MTE3 writes.
    const int permPad=rank>0?((rank+7)/8*8):8;
    const bool cachePerm=doubleBuf && rank<=8192;
    pipe.InitBuffer(buf,(cells+(cachePerm?permPad:0))*4+32);
    auto base=buf.Get<float>(),record=base[cells];
    GlobalTensor<float> src,dst,done; GlobalTensor<int32_t> permGm;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    done.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(completion));
    permGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(order));
    const int scalar=pipe.FetchEventID(HardEvent::S_MTE3);
    const int v2s=pipe.FetchEventID(HardEvent::V_S),s2v=pipe.FetchEventID(HardEvent::S_V);
    const int paddedWidth=(width+31)/32*32;
    float maximumDefect=0.0f;
    int normalizedCount=0,invalidCount=0;
    const int first=GetBlockIdx();
    if(cachePerm) {
        auto permLocal=base[cells+8].ReinterpretCast<int32_t>();
        if(rank>0) {
            const int m2s=pipe.FetchEventID(HardEvent::MTE2_S);
            DataCopyPad(permLocal,permGm,DataCopyExtParams{1,static_cast<uint32_t>(rank*4),0,0,0},
                        DataCopyPadExtParams<int32_t>{false,0,0,0});
            SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
        }
        TEventID m2v[2],v2m2[2],v2m3[2],m3v[2],ready[2],freeSlot[2];
        for(int s=0;s<2;++s) {
            m2v[s]=pipe.AllocEventID<HardEvent::MTE2_V>();
            v2m2[s]=pipe.AllocEventID<HardEvent::V_MTE2>();
            v2m3[s]=pipe.AllocEventID<HardEvent::V_MTE3>();
            m3v[s]=pipe.AllocEventID<HardEvent::MTE3_V>();
            ready[s]=pipe.AllocEventID<HardEvent::MTE2_MTE3>();
            freeSlot[s]=pipe.AllocEventID<HardEvent::MTE3_MTE2>();
            SetFlag<HardEvent::MTE3_V>(m3v[s]);
            SetFlag<HardEvent::MTE3_MTE2>(freeSlot[s]);
        }
        auto sq=base[2*span], tmp=base[3*span];
        if(first<m) FetchReorderRow(base,src,permLocal,0,first,span,width,paddedWidth,rank,normalizeRows,freeSlot,m3v,v2m2,m2v,ready);
        int slot=0;
        for(int i=first;i<m;i+=40,slot^=1) {
            if(i+40<m) FetchReorderRow(base,src,permLocal,slot^1,i+40,span,width,paddedWidth,rank,normalizeRows,freeSlot,m3v,v2m2,m2v,ready);
            const bool normalize=normalizeRows && i<rank;
            auto row=base[slot*span];
            if(normalize) {
                WaitFlag<HardEvent::MTE2_V>(m2v[slot]);
                Mul(sq,row,row,paddedWidth);
                ReduceSum(record,sq,tmp,paddedWidth);
                SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
                const float sum=record.GetValue(0);
                const bool valid=sum>0.0f && sum<3.402823466e38f;
                if(!valid) ++invalidCount;
                const float defect=sum>1.0f?sum-1.0f:1.0f-sum;
                if(defect>maximumDefect) maximumDefect=defect;
                const float factor=valid?1.0f/sqrt(sum):1.0f;
                SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
                Muls(row,row,factor,paddedWidth);
                SetFlag<HardEvent::V_MTE3>(v2m3[slot]); WaitFlag<HardEvent::V_MTE3>(v2m3[slot]);
                ++normalizedCount;
            } else {
                WaitFlag<HardEvent::MTE2_MTE3>(ready[slot]);
            }
            DataCopyPad(dst[static_cast<int64_t>(i)*width],row,DataCopyExtParams{1,static_cast<uint32_t>(width*4),0,0,0});
            if(normalize) SetFlag<HardEvent::MTE3_V>(m3v[slot]);
            SetFlag<HardEvent::MTE3_MTE2>(freeSlot[slot]);
        }
        for(int s=0;s<2;++s) {
            WaitFlag<HardEvent::MTE3_V>(m3v[s]);
            WaitFlag<HardEvent::MTE3_MTE2>(freeSlot[s]);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(m2v[s]);
            pipe.ReleaseEventID<HardEvent::V_MTE2>(v2m2[s]);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(v2m3[s]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(m3v[s]);
            pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(ready[s]);
            pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(freeSlot[s]);
        }
    } else {
        auto row=base;
        const int ready=pipe.FetchEventID(HardEvent::MTE2_MTE3),free=pipe.FetchEventID(HardEvent::MTE3_MTE2);
        const int v2m2=pipe.FetchEventID(HardEvent::V_MTE2),m2v=pipe.FetchEventID(HardEvent::MTE2_V);
        const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3),m3v=pipe.FetchEventID(HardEvent::MTE3_V);
        const int m2s=pipe.FetchEventID(HardEvent::MTE2_S);
        for(int i=first;i<m;i+=40) {
            int from=i;
            if(i<rank) {
                auto idxBuf=record.ReinterpretCast<int32_t>();
                DataCopyPad(idxBuf,permGm[i],DataCopyExtParams{1,4,0,0,0},DataCopyPadExtParams<int32_t>{false,0,0,0});
                SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
                from=idxBuf.GetValue(0);
            }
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
    }
    record.SetValue(0,16384.0f); record.SetValue(1,static_cast<float>(GetBlockIdx()));
    record.SetValue(2,maximumDefect); record.SetValue(3,static_cast<float>(normalizedCount));
    record.SetValue(4,static_cast<float>(invalidCount));
    SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
    DataCopy(done[GetBlockIdx()*8],record,8);
}
#endif
