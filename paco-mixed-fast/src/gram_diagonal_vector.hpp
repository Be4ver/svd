#pragma once
#include "kernel_operator.h"
#include "gram_diagonal_policy.hpp"

namespace blocked_jacobi {
using namespace AscendC;

// AIC has published either a complete G or the compact XY^T panel.
// The latter needs two immutable diagonal slots for the current B versions.
// The caller orders these transfers between V_MTE2 and MTE2_V.
__aicore__ inline void LoadPairGram(LocalTensor<float> g, GlobalTensor<float> gram,
                                   int job, int d, int plane, int a, int b) {
    const int64_t src=static_cast<int64_t>(job)*d*d;
    if (SVD_REUSE_GRAM_DIAGONAL && plane) {
        const int side=d/2, count=side*side;
        const DataCopyParams rect{static_cast<uint16_t>(side),static_cast<uint16_t>(side/8),
                                  0,static_cast<uint16_t>(side/8)};
        DataCopy(g,gram[plane+a*count],rect);
        DataCopy(g[side*d+side],gram[plane+b*count],rect);
        DataCopy(g[side],gram[src],rect);
    } else {
        DataCopy(g,gram[src],d*d);
    }
}

// The cross predicate and its corrected dot products use only the upper
// rectangle. Mirror it just before the first active two-sided rotation.
// Work and temp are disjoint dead solver tiles, each at least side^2 floats.
__aicore__ inline void MirrorPairGram(LocalTensor<float> g, LocalTensor<float> work,
                                     LocalTensor<float> temp, int d) {
    const int side=d/2, count=side*side;
    CreateVecIndex(work,0.f,64);
    Muls(temp,work,static_cast<float>(4*d),side);
    for (int i=side;i<count;i*=2)
        Adds(temp[i],temp,static_cast<float>(4*(i/side)),i);
    Cast(work.ReinterpretCast<int32_t>(),temp,RoundMode::CAST_RINT,count);
    Gather(temp,g[side],work.ReinterpretCast<uint32_t>(),0,count);
    Copy(g[d*side],temp,static_cast<uint64_t>(side),side,
         {1,1,static_cast<uint8_t>(d/8),static_cast<uint8_t>(side/8)});
}
} // namespace blocked_jacobi
