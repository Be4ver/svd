#include "kernel_operator.h"
#include "projection_contract.hpp"
using namespace AscendC;
using namespace projection_contract;

namespace {

// A lane owns every kLanes-th contiguous tile. The single-use publication
// line for (phase,lane) is read on host only after ACL stream completion.
__aicore__ inline void Publish(GM_ADDR completion, int phase, int processed) {
    GlobalTensor<int32_t> status;
    status.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(completion));
    const int offset=GetBlockIdx()*(kLineBytes/sizeof(int32_t));
    status.SetValue(offset, kComplete+phase);
    status.SetValue(offset+1, GetBlockIdx());
    status.SetValue(offset+2, processed);
    DataCacheCleanAndInvalid<int32_t,CacheLine::SINGLE_CACHE_LINE,
        DcciDst::CACHELINE_OUT>(status[offset]);
}
} // namespace

// Modes 0/1 expand A (forward) or L (reverse) into signed digits.
// Mode 2 consumes one complete anti-diagonal dot and accumulates in FP32.
// All three modes are AIV-only and use the caller's single ordered stream.
extern "C" __global__ __aicore__ void mp_projection(
    GM_ADDR input, GM_ADDR output, GM_ADDR completion, int32_t count,
    int32_t mode, int32_t layer, int32_t digits, float factor)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    pipe.InitBuffer(scratch, kTile*16);
    // 64 KiB UB, disjoint intervals in bytes. x/y/nearest occupy 16 KiB
    // each, the exact intermediate half digits 8 KiB and packed bytes 4 KiB.
    auto x=scratch.Get<float>();
    auto y=x[kTile];
    auto nearest=x[2*kTile].ReinterpretCast<int32_t>();
    auto asHalf=x[3*kTile].ReinterpretCast<half>();
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
#if defined(SVD_FLOAT_PROJECTION)
    auto packed=y;
    GlobalTensor<float> slices;
    slices.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
#else
    auto packed=x[3*kTile+kTile/2].ReinterpretCast<int8_t>();
    GlobalTensor<int8_t> slices;
    GlobalTensor<int32_t> products;
    slices.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output));
    products.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(input));
#endif
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V);
    const int m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    int processed=0;
    for(int start=GetBlockIdx()*kTile; start<count; start+=kLanes*kTile) {
        const int len=count-start<kTile ? count-start : kTile;
        const DataCopyExtParams cp{1,static_cast<uint32_t>(len*4),0,0,0};
        const DataCopyPadExtParams<float> pad{false,0,0,0};
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
#if !defined(SVD_FLOAT_PROJECTION)
        if (mode==2)
            DataCopyPad(nearest,products[start],cp,DataCopyPadExtParams<int32_t>{false,0,0,0});
        else
#endif
            DataCopyPad(x,src[start],cp,pad);
        if (mode==2 && layer) DataCopyPad(y,dst[start],cp,pad);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        if (mode<2) {
            Muls(x,x,factor,len);
            for (int j=0; j<digits; ++j) {
                // Round directly to integer before narrowing. A preliminary
                // half conversion would lose the low bits of the residual.
                Cast(nearest,x,RoundMode::CAST_RINT,len);
                Cast(y,nearest,RoundMode::CAST_NONE,len);
#if !defined(SVD_FLOAT_PROJECTION)
                Cast(asHalf,y,RoundMode::CAST_RINT,len);
                Cast(packed,asHalf,RoundMode::CAST_RINT,len);
#endif
                Sub(x,x,y,len);
                Muls(x,x,static_cast<float>(kRadix),len);
                const int plane=mode ? digits-1-j : j;
                const int64_t offset=static_cast<int64_t>(plane)*count+start;
                SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
                DataCopyPad(slices[offset],packed,
                            DataCopyExtParams{1,static_cast<uint32_t>(len*kDigitBytes),0,0,0});
                SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
            }
        } else {
#if !defined(SVD_FLOAT_PROJECTION)
            Cast(x,nearest,RoundMode::CAST_RINT,len);
#endif
            if (layer) {
                Muls(y,y,static_cast<float>(kRadix),len);
                Add(x,x,y,len);
            }
            if (layer+1==digits) Muls(x,x,factor,len);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            DataCopyPad(dst[start],x,cp);
        }
        processed+=len;
    }
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    Publish(completion, mode<2 ? mode : layer+2, processed);
#endif
}
