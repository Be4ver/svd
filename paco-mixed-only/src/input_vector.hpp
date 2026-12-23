#pragma once
#include "kernel_operator.h"

namespace input_vector {
using namespace AscendC;

// Use integer magnitude bits so a NaN cannot disappear in an FP max
// reduction. The two halves are disjoint, and the accumulator aliases
// exactly the first source. Count must be a power of two.
template<int Count>
__aicore__ inline int Magnitude(LocalTensor<float> src,LocalTensor<float> scratch) {
    static_assert(Count>=16 && (Count&(Count-1))==0);
    auto bits=scratch.ReinterpretCast<uint32_t>();
    auto mag=scratch.ReinterpretCast<int32_t>();
    ShiftLeft(bits,src.ReinterpretCast<uint32_t>(),1u,Count);
    PipeBarrier<PIPE_V>();
    ShiftRight(bits,bits,1u,Count);
    PipeBarrier<PIPE_V>();
    for(int half=Count/2;half>=8;half/=2) {
        Max(mag,mag,mag[half],half);
        PipeBarrier<PIPE_V>();
    }
    // Read only the eight final lanes. Release the scratch for reuse.
    PipeBarrier<PIPE_ALL>();
    int largest=0;
    for(int i=0;i<8;++i) largest=max(largest,mag.GetValue(i));
    return largest;
}

__aicore__ inline float Power(int exponent) {
    union { int bits; float value; } v;
    v.bits=(exponent+127)<<23;
    return v.value;
}

__aicore__ inline int Exponent(int magnitude) {
    return min(127,(magnitude>>23)-126);
}

// Multiply while the DMA tile is still in UB. Split 2^-127 into two
// normal factors so the reciprocal need not be a subnormal scalar.
__aicore__ inline void Normalize(LocalTensor<float> data,LocalTensor<float> factors,
                                 int count,int exponent) {
    Duplicate(factors,Power(-min(126,exponent)),count);
    PipeBarrier<PIPE_V>();
    Mul(data,data,factors,count);
    PipeBarrier<PIPE_V>();
    if(exponent==127) {
        Muls(data,data,0.5f,count);
        PipeBarrier<PIPE_V>();
    }
}

// DataCopyPad fills the last partial 32-byte block. Clear only when
// additional complete rows or blocks are needed. GM strides are bytes,
// UB strides are 32-byte blocks. Valid for odd widths including one.
__aicore__ inline void Load(LocalTensor<float> dst,GlobalTensor<float> src,
                            int rows,int cols,int ld,int height,int pitch) {
    const int padded=(cols+7)/8*8;
    if(rows<height || padded<pitch) {
        Duplicate(dst,0.f,height*pitch);
        PipeBarrier<PIPE_ALL>(); // UB clear before MTE2 overwrites the live rectangle
    }
    DataCopyExtParams cp{uint16_t(rows),uint32_t(cols*4),uint32_t((ld-cols)*4),
                         uint32_t((pitch-padded)/8),0};
    DataCopyPad(dst,src,cp,DataCopyPadExtParams<float>{true,0,uint8_t(padded-cols),0.f});
}

__aicore__ inline void Store(GlobalTensor<float> dst,LocalTensor<float> src,
                             int rows,int cols,int ld,int pitch) {
    DataCopyExtParams cp{uint16_t(rows),uint32_t(cols*4),uint32_t((pitch-(cols+7)/8*8)/8),
                         uint32_t((ld-cols)*4),0};
    DataCopyPad(dst,src,cp);
}
} // namespace input_vector
