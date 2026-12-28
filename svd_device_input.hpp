#pragma once
#include "kernel_operator.h"

// Input-dependent reductions run on the AIV owning the data. No FP
// comparison is allowed to hide a signalling NaN or flush a tiny peak.
namespace svd_pre {
using namespace AscendC;
constexpr int invalid=1024;
constexpr int inf=0x7f800000;
__aicore__ inline int ScaleExponent(int peak,int target) {
    if(peak>=inf) return invalid;
    if(!peak) return 0;
    int e=(peak>>23)-127;
    if(e==-127) {
        e=-126;
        while(peak<0x800000) { peak<<=1; --e; }
    }
    return e-target;
}
__aicore__ inline float Pow2(int e) {
    union { int i; float f; } x;
    x.i=(e+127)<<23;
    return x.f;
}
// scratch and src are disjoint. The magnitude tree accepts any multiple
// of eight words, including the non-power-of-two 24-column panels.
__aicore__ inline int Peak(LocalTensor<float> src,LocalTensor<float> scratch,int count) {
    auto bits=scratch.ReinterpretCast<uint32_t>();
    auto mag=scratch.ReinterpretCast<int32_t>();
    ShiftLeft(bits,src.ReinterpretCast<uint32_t>(),1u,count);
    PipeBarrier<PIPE_V>();
    ShiftRight(bits,bits,1u,count);
    PipeBarrier<PIPE_V>();
    while(count>8) {
        const int half=((count+15)/16)*8;
        Max(mag,mag,mag[half],count-half);
        PipeBarrier<PIPE_V>();
        count=half;
    }
    PipeBarrier<PIPE_ALL>(); // V magnitude tree -> scalar lanes.
    int peak=0;
    for(int i=0;i<8;++i) peak=max(peak,mag.GetValue(i));
    return peak;
}
// For extremely small inputs, lift even subnormals to normal numbers
// using their binary representation before performing vector arithmetic.
__aicore__ inline void Lift(LocalTensor<float> x,int count) {
    PipeBarrier<PIPE_ALL>();
    auto bits=x.ReinterpretCast<uint32_t>();
    for(int i=0;i<count;++i) {
        const uint32_t raw=bits.GetValue(i);
        uint32_t mag=raw&0x7fffffffu;
        if(!mag) continue;
        int shift=64;
        if(mag<0x800000u) {
            while(mag<0x800000u) { mag<<=1; --shift; }
        }
        bits.SetValue(i,(raw&0x80000000u)|(mag+(uint32_t(shift)<<23)));
    }
    PipeBarrier<PIPE_ALL>();
}
__aicore__ inline void Scale(LocalTensor<float> x,int count,int e) {
    if(e<-110) { Lift(x,count); e+=64; }
    if(e>126) { Muls(x,x,0.25f,count); PipeBarrier<PIPE_V>(); e-=2; }
    if(e) { Muls(x,x,Pow2(-e),count); PipeBarrier<PIPE_V>(); }
}

// One AIV normalizes a private GM input once per request, before replay.
// Transform columns arrive as zero. Insert I only after measuring and
// scaling the data planes, so it cannot influence the peak or be scaled.
__aicore__ inline bool Small(GM_ADDR input,GM_ADDR metadata,int words,int k,
                             int cols,int length,int target) {
    constexpr int tile=8192;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf,2*tile*sizeof(float));
    auto x=buf.Get<float>();
    GlobalTensor<float> a;
    a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    GlobalTensor<int32_t> info;
    info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(metadata));
    int peak=0;
    for(int off=0;off<words;off+=tile) {
        const int n=min(tile,words-off);
        DataCopy(x,a[off],n);
        PipeBarrier<PIPE_ALL>();
        peak=max(peak,Peak(x,x[tile],n));
    }
    const int e=ScaleExponent(peak,target);
    if(e!=invalid) {
        for(int off=0;off<words;off+=tile) {
            const int n=min(tile,words-off);
            if(words>tile) {
                DataCopy(x,a[off],n);
                PipeBarrier<PIPE_ALL>();
            }
            Scale(x,n,e);
            if(length>cols) {
                PipeBarrier<PIPE_ALL>();
                for(int r=0;r<k;++r) {
                    const int index=r*length+cols+r-off;
                    if(index>=0 && index<n) x.SetValue(index,1.f);
                }
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(a[off],x,n);
            PipeBarrier<PIPE_ALL>(); // GM tile reusable by the solver's MTE2.
        }
    }
    info.SetValue(0,e);
    DataCacheCleanAndInvalid<int32_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(info);
    DataSyncBarrier<MemDsbT::DDR>();
    return e!=invalid;
}
} // namespace svd_pre
