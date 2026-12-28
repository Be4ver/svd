#pragma once
#include "kernel_operator.h"

namespace svd_vector {
using namespace AscendC;

// The caller drains factor writes before reusing 16 scratch words to
// publish the complex timing record or the real completion record.
template<bool Complex>
__aicore__ inline void Publish(LocalTensor<float> scratch,GM_ADDR status,int order,
                               int sweeps,int rotations,int completed,uint64_t start,
                               uint64_t loaded,uint64_t solved,uint64_t ready) {
    if constexpr(Complex) {
        auto rec=scratch.ReinterpretCast<uint64_t>();
        GlobalTensor<uint64_t> dest;
        dest.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(status));
        rec.SetValue(0,0); rec.SetValue(1,0);
        rec.SetValue(2,sweeps); rec.SetValue(3,rotations);
        rec.SetValue(4,loaded-start); rec.SetValue(5,solved-loaded);
        rec.SetValue(6,ready-solved); rec.SetValue(7,GetSystemCycle()-ready);
        PipeBarrier<PIPE_ALL>(); // Scalar cycle record to MTE3.
        DataCopy(dest,rec,8);
    } else {
        auto rec=scratch.ReinterpretCast<int32_t>();
        GlobalTensor<int32_t> dest;
        dest.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status));
        rec.SetValue(0,0x4d535644); rec.SetValue(1,order);
        rec.SetValue(2,sweeps); rec.SetValue(3,!rotations);
        rec.SetValue(4,completed); rec.SetValue(5,1);
        rec.SetValue(6,0); rec.SetValue(7,0);
        PipeBarrier<PIPE_ALL>(); // Scalar completion to MTE3.
        DataCopy(dest,rec,8);
    }
    PipeBarrier<PIPE_ALL>(); // This worker may now reuse the UB for a repeat.
}

// A 1-by-H or H-by-1 input has exactly one singular value. The host
// packs each plane with 8-float padding and an exact power-of-two scale.
// One AIV can retain the whole input while computing the norm. Real and
// complex callers use their own launch and trace formats.
template<bool Complex>
__aicore__ inline void Normalize(TPipe& pipe,GM_ADDR input,GM_ADDR sigma,
                                 GM_ADDR longSide,GM_ADDR shortSide,GM_ADDR status,int width) {
    constexpr int capacity=8192*(Complex?2:1);
    constexpr int words=2*capacity+2048+32;
    static_assert(words*4<=184*1024,"single-vector UB footprint");
    TBuf<TPosition::VECCALC> work;
    pipe.InitBuffer(work,words*4);
    auto data=work.Get<float>();
    auto square=data[capacity],tmp=data[2*capacity];
    auto value=tmp[2048];
    const int count=width*(Complex?2:1);
    GlobalTensor<float> src,sv;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    sv.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
    const int64_t start=GetSystemCycle();
    DataCopy(data,src,count);
    PipeBarrier<PIPE_ALL>();
    const int64_t loaded=GetSystemCycle();
    Mul(square,data,data,count);
    PipeBarrier<PIPE_V>();
    if constexpr(Complex) {
        Add(square,square,square[width],width);
        PipeBarrier<PIPE_V>();
    }
    ReduceSum(value,square,tmp,width);
    PipeBarrier<PIPE_ALL>();
    const float norm=sqrt(value.GetValue(0));
    const int64_t solved=GetSystemCycle();
    if(longSide) {
        if(norm>0.f) Muls(data,data,1.f/norm,count);
        else data.SetValue(0,1.f); // the input was identically zero
    }
    Duplicate(value,0.f,16);
    PipeBarrier<PIPE_ALL>();
    value.SetValue(0,norm);
    value.SetValue(8,1.f);
    PipeBarrier<PIPE_ALL>();
    DataCopy(sv,value,8);
    if(shortSide) {
        GlobalTensor<float> identity;
        identity.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(shortSide));
        DataCopy(identity,value[8],8);
    }
    if(longSide) {
        GlobalTensor<float> out;
        out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(longSide));
        DataCopy(out,data,count);
    }
    PipeBarrier<PIPE_ALL>();
    // No pivots or convergence sweeps. A zero input uses e0 as its long
    // direction if requested. Status is published after the factor DMAs.
    Publish<Complex>(value[16],status,1,0,0,norm==0.f && longSide?1:0,start,loaded,solved,solved);
}
} // namespace svd_vector
