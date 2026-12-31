#pragma once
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

#ifdef __DAV_C220_VEC__
// Round in FP32, then propagate carries from the least significant
// digit. +128 cannot be narrowed directly. Replacing it by -128 adds
// one unit to its predecessor, which may itself need a carry.
__aicore__ inline void Expand256(LocalTensor<float> x,LocalTensor<float> scratch,
                                 LocalTensor<int32_t> nearest,LocalTensor<float> digitsBase,int len) {
    for(int j=0;j<kDigits;++j) {
        auto digit=digitsBase[j*kTile];
        Cast(nearest,x,RoundMode::CAST_RINT,len);
        Cast(digit,nearest,RoundMode::CAST_NONE,len);
        if(j+1<kDigits) {
            Sub(x,x,digit,len);
            Muls(x,x,256.f,len);
        }
    }
    for(int j=kDigits-1;j>0;--j) {
        auto digit=digitsBase[j*kTile],prior=digitsBase[(j-1)*kTile];
        Adds(scratch,digit,-127.f,len);
        Maxs(scratch,scratch,0.f,len);
        Add(prior,prior,scratch,len);
        Muls(scratch,scratch,256.f,len);
        Sub(digit,digit,scratch,len);
    }
}

__aicore__ inline void FetchMergeTile(LocalTensor<float> base,GlobalTensor<int32_t> src,
        int s,int start,int count,int stride,TEventID (&v2m2)[2],TEventID (&m2v)[2]) {
    constexpr int slotFloats=(kDigits+2)*kMergeTile;
    const int len=count-start<kMergeTile ? count-start : kMergeTile;
    const uint32_t bytes=len*sizeof(int32_t);
    const DataCopyExtParams read{kDigits,bytes,static_cast<uint32_t>((stride-len)*4),0,0};
    auto rows=base[s*slotFloats+2*kMergeTile].ReinterpretCast<int32_t>();
    WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
    DataCopyPad(rows,src[start],read,DataCopyPadExtParams<int32_t>{false,0,0,0});
    SetFlag<HardEvent::MTE2_V>(m2v[s]);
}

__aicore__ inline void FetchHornerTile(LocalTensor<float> base,GlobalTensor<int32_t> products,
        GlobalTensor<float> dst,int s,int start,int count,int layer,
        TEventID (&v2m2)[2],TEventID (&m3m2)[2],TEventID (&m2v)[2]) {
    const int len=count-start<kTile ? count-start : kTile;
    const DataCopyExtParams cp{1,static_cast<uint32_t>(len*4),0,0,0};
    auto slotBase=base[s*3*kTile];
    auto y=slotBase[kTile];
    auto nearest=slotBase[2*kTile].ReinterpretCast<int32_t>();
    WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
    WaitFlag<HardEvent::MTE3_MTE2>(m3m2[s]);
    DataCopyPad(nearest,products[start],cp,DataCopyPadExtParams<int32_t>{false,0,0,0});
    if(layer) DataCopyPad(y,dst[start],cp,DataCopyPadExtParams<float>{false,0,0,0});
    SetFlag<HardEvent::MTE2_V>(m2v[s]);
}

__aicore__ inline void FetchEncodeTile(LocalTensor<float> base,GlobalTensor<float> src,
        int s,int start,int count,TEventID (&v2m2)[2],TEventID (&m2v)[2]) {
    const int len=count-start<kTile ? count-start : kTile;
    const DataCopyExtParams cp{1,static_cast<uint32_t>(len*4),0,0,0};
    WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
    DataCopyPad(base[s*kTile],src[start],cp,DataCopyPadExtParams<float>{false,0,0,0});
    SetFlag<HardEvent::MTE2_V>(m2v[s]);
}

// Load one tile from each completed product. The GM stride is in bytes.
// DataCopyPad advances each UB row to the next 32-byte boundary.
// Double-buffered across MTE2 / V / MTE3 (64 KiB total UB).
__aicore__ inline void MergePlanes(TPipe& pipe,LocalTensor<float> base,GM_ADDR input,
        GM_ADDR output,GM_ADDR completion,int count,int stride,float factor) {
    using Partial=int32_t;
    GlobalTensor<Partial> src;
    GlobalTensor<float> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ Partial*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    constexpr int slotFloats=(kDigits+2)*kMergeTile;
    TEventID m2v[2],v2m2[2],v2m3[2],m3v[2];
    for(int s=0;s<2;++s) {
        m2v[s]=pipe.AllocEventID<HardEvent::MTE2_V>();
        v2m2[s]=pipe.AllocEventID<HardEvent::V_MTE2>();
        v2m3[s]=pipe.AllocEventID<HardEvent::V_MTE3>();
        m3v[s]=pipe.AllocEventID<HardEvent::MTE3_V>();
        SetFlag<HardEvent::V_MTE2>(v2m2[s]);
        SetFlag<HardEvent::MTE3_V>(m3v[s]);
    }
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    const int step=kLanes*kMergeTile;
    const int firstStart=GetBlockIdx()*kMergeTile;
    int processed=0;
    if(firstStart<count) FetchMergeTile(base,src,0,firstStart,count,stride,v2m2,m2v);
    int slot=0;
    for(int start=firstStart;start<count;start+=step,slot^=1) {
        if(start+step<count) FetchMergeTile(base,src,slot^1,start+step,count,stride,v2m2,m2v);
        const int len=count-start<kMergeTile ? count-start : kMergeTile;
        const int pitch=(len+7)/8*8;
        const uint32_t bytes=len*sizeof(Partial);
        auto x=base[slot*slotFloats];
        auto current=x[kMergeTile];
        auto rows=x[2*kMergeTile].ReinterpretCast<Partial>();
        WaitFlag<HardEvent::MTE2_V>(m2v[slot]);
        WaitFlag<HardEvent::MTE3_V>(m3v[slot]);
        for(int j=0;j<kDigits;++j) {
            if(!j) Cast(x,rows,RoundMode::CAST_RINT,len);
            else {
                Cast(current,rows[j*pitch],RoundMode::CAST_RINT,len);
                Muls(x,x,static_cast<float>(kRadix),len);
                Add(x,current,x,len);
            }
        }
        SetFlag<HardEvent::V_MTE2>(v2m2[slot]);
        Muls(x,x,factor,len);
        SetFlag<HardEvent::V_MTE3>(v2m3[slot]);
        WaitFlag<HardEvent::V_MTE3>(v2m3[slot]);
        DataCopyPad(dst[start],x,DataCopyExtParams{1,bytes,0,0,0});
        SetFlag<HardEvent::MTE3_V>(m3v[slot]);
        processed+=len;
    }
    for(int s=0;s<2;++s) {
        WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
        WaitFlag<HardEvent::MTE3_V>(m3v[s]);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(m2v[s]);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(v2m2[s]);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(v2m3[s]);
        pipe.ReleaseEventID<HardEvent::MTE3_V>(m3v[s]);
    }
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    Publish(completion,2,processed);
}
#endif

}

__aicore__ inline void mp_projection(
    GM_ADDR input, GM_ADDR output, GM_ADDR completion, int32_t count,
    int32_t mode, int32_t layer, int32_t digits, float factor)
{
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratchBuf;
    // 184 KiB usable UB on C220:
    //   mode < 2: 2 input slots (32 KiB) + scratch/asHalf (16 KiB) + nearest (16 KiB)
    //             + 6 FP32 digits (96 KiB) + 6 packed int8 slices (24 KiB) = 184 KiB.
    //   mode == 2: 2 slots of (x, y, nearest) = 96 KiB.
    //   mode == kMergePlanes: 2 slots of (kDigits+2)*kMergeTile = 64 KiB.
    constexpr int ubFloats=(4+kDigits)*kTile+kDigits*(kTile/4);
    static_assert(ubFloats*sizeof(float)<=184*1024);
    pipe.InitBuffer(scratchBuf,ubFloats*sizeof(float));
    auto base=scratchBuf.Get<float>();
    if(mode==kMergePlanes) {
        MergePlanes(pipe,base,input,output,completion,count,layer,factor);
        return;
    }

    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    GlobalTensor<int8_t> slices;
    GlobalTensor<int32_t> products;
    slices.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output));
    products.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(input));
    const int step=kLanes*kTile;
    const int firstStart=GetBlockIdx()*kTile;
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    int processed=0;

    if(mode==2) {
        // Double-buffered Horner merge: overlap MTE2 loads, V Horner step, and MTE3 stores.
        TEventID m2v[2],v2m2[2],v2m3[2],m3v[2],m3m2[2];
        for(int s=0;s<2;++s) {
            m2v[s]=pipe.AllocEventID<HardEvent::MTE2_V>();
            v2m2[s]=pipe.AllocEventID<HardEvent::V_MTE2>();
            v2m3[s]=pipe.AllocEventID<HardEvent::V_MTE3>();
            m3v[s]=pipe.AllocEventID<HardEvent::MTE3_V>();
            m3m2[s]=pipe.AllocEventID<HardEvent::MTE3_MTE2>();
            SetFlag<HardEvent::V_MTE2>(v2m2[s]);
            SetFlag<HardEvent::MTE3_V>(m3v[s]);
            SetFlag<HardEvent::MTE3_MTE2>(m3m2[s]);
        }
        if(firstStart<count) FetchHornerTile(base,products,dst,0,firstStart,count,layer,v2m2,m3m2,m2v);
        int slot=0;
        for(int start=firstStart;start<count;start+=step,slot^=1) {
            if(start+step<count) FetchHornerTile(base,products,dst,slot^1,start+step,count,layer,v2m2,m3m2,m2v);
            const int len=count-start<kTile ? count-start : kTile;
            const DataCopyExtParams cp{1,static_cast<uint32_t>(len*4),0,0,0};
            auto x=base[slot*3*kTile];
            auto y=x[kTile];
            auto nearest=x[2*kTile].ReinterpretCast<int32_t>();
            WaitFlag<HardEvent::MTE2_V>(m2v[slot]);
            WaitFlag<HardEvent::MTE3_V>(m3v[slot]);
            Cast(x,nearest,RoundMode::CAST_RINT,len);
            if(layer) {
                Muls(y,y,static_cast<float>(kRadix),len);
                Add(x,x,y,len);
            }
            SetFlag<HardEvent::V_MTE2>(v2m2[slot]);
            if(layer+1==digits) Muls(x,x,factor,len);
            SetFlag<HardEvent::V_MTE3>(v2m3[slot]);
            WaitFlag<HardEvent::V_MTE3>(v2m3[slot]);
            DataCopyPad(dst[start],x,cp);
            SetFlag<HardEvent::MTE3_V>(m3v[slot]);
            SetFlag<HardEvent::MTE3_MTE2>(m3m2[slot]);
            processed+=len;
        }
        for(int s=0;s<2;++s) {
            WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
            WaitFlag<HardEvent::MTE3_V>(m3v[s]);
            WaitFlag<HardEvent::MTE3_MTE2>(m3m2[s]);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(m2v[s]);
            pipe.ReleaseEventID<HardEvent::V_MTE2>(v2m2[s]);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(v2m3[s]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(m3v[s]);
            pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(m3m2[s]);
        }
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
        Publish(completion,layer+2,processed);
        return;
    }

    // mode < 2: double-buffer MTE2 input tiles and pack all 6 int8 slices
    // before issuing one batched MTE3 burst per tile.
    auto scratch=base[2*kTile];
    auto nearest=base[3*kTile].ReinterpretCast<int32_t>();
    auto digitsBase=base[4*kTile];
    auto packedAll=base[(4+kDigits)*kTile].ReinterpretCast<int8_t>();
    auto asHalf=scratch.ReinterpretCast<half>();
    TEventID m2v[2],v2m2[2];
    for(int s=0;s<2;++s) {
        m2v[s]=pipe.AllocEventID<HardEvent::MTE2_V>();
        v2m2[s]=pipe.AllocEventID<HardEvent::V_MTE2>();
        SetFlag<HardEvent::V_MTE2>(v2m2[s]);
    }
    const TEventID v2m3=pipe.AllocEventID<HardEvent::V_MTE3>();
    const TEventID m3v=pipe.AllocEventID<HardEvent::MTE3_V>();
    SetFlag<HardEvent::MTE3_V>(m3v);
    if(firstStart<count) FetchEncodeTile(base,src,0,firstStart,count,v2m2,m2v);
    int slot=0;
    for(int start=firstStart;start<count;start+=step,slot^=1) {
        if(start+step<count) FetchEncodeTile(base,src,slot^1,start+step,count,v2m2,m2v);
        const int len=count-start<kTile ? count-start : kTile;
        auto x=base[slot*kTile];
        WaitFlag<HardEvent::MTE2_V>(m2v[slot]);
        Muls(x,x,factor,len);
        Expand256(x,scratch,nearest,digitsBase,len);
        SetFlag<HardEvent::V_MTE2>(v2m2[slot]);
        WaitFlag<HardEvent::MTE3_V>(m3v);
        for(int j=0;j<digits;++j) {
            Cast(asHalf,digitsBase[j*kTile],RoundMode::CAST_RINT,len);
            Cast(packedAll[j*kTile],asHalf,RoundMode::CAST_RINT,len);
        }
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        const DataCopyExtParams storeCp{1,static_cast<uint32_t>(len*kDigitBytes),0,0,0};
        for(int j=0;j<digits;++j) {
            const int plane=mode ? digits-1-j : j;
            const int64_t offset=static_cast<int64_t>(plane)*count+start;
            DataCopyPad(slices[offset],packedAll[j*kTile],storeCp);
        }
        SetFlag<HardEvent::MTE3_V>(m3v);
        processed+=len;
    }
    WaitFlag<HardEvent::MTE3_V>(m3v);
    for(int s=0;s<2;++s) {
        WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(m2v[s]);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(v2m2[s]);
    }
    pipe.ReleaseEventID<HardEvent::V_MTE3>(v2m3);
    pipe.ReleaseEventID<HardEvent::MTE3_V>(m3v);
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    Publish(completion,mode,processed);
#endif
}
