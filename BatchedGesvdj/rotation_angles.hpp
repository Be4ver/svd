#pragma once
#include "kernel_operator.h"

namespace batched_gesvdj {
// One normal-mask repeat computes every pivot (16, 32 or 64 FP32 lanes).
// Count-mode Level-2 APIs switch/reset mask mode for EACH arithmetic operation;
// the Level-0 forms below keep the identical arithmetic with less scalar setup.
__aicore__ inline void RotationThreshold(AscendC::LocalTensor<float> params,
    AscendC::LocalTensor<uint8_t> activeMask,
    int32_t n, float tol, int32_t stride = 64)
{
    using namespace AscendC;
    const uint64_t mask = n;
    const BinaryRepeatParams binary{1, 1, 1, 8, 8, 8};
    const UnaryRepeatParams unary{1, 1, 8, 8};
    auto a = params, b = params[stride], c = params[2 * stride];
    auto ac = params[5 * stride], u = params[7 * stride];
    auto one = params[13 * stride];
    auto active = stride == 64 ? params[896] : params[6 * stride];
    auto accum = stride == 64 ? params[960] : params[14 * stride];
    Mul(u, a, b, mask, 1, binary); Abs(u, u, mask, 1, unary); Sqrt(u, u, mask, 1, unary);
    Muls(u, u, tol, mask, 1, unary); Adds(u, u, 1e-30f, mask, 1, unary);
    Abs(ac, c, mask, 1, unary);
    // Explicit full repeat also covers n<64; only the first n bits are used.
    Compare(activeMask, ac, u, CMPMODE::GT, uint64_t(64), 1, binary);
    Duplicate(one, 1.0f, mask, 1, 1, 8);
    Select(active, activeMask, one, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, 1, binary);
    Max(accum, accum, active, mask, 1, binary);
}

__aicore__ inline void RotationCoefficients(AscendC::LocalTensor<float> params,
    AscendC::LocalTensor<uint8_t> activeMask, AscendC::LocalTensor<uint8_t> signMask,
    int32_t n, int32_t stride = 64)
{
    using namespace AscendC;
    const uint64_t mask = n;
    const BinaryRepeatParams binary{1, 1, 1, 8, 8, 8};
    const UnaryRepeatParams unary{1, 1, 8, 8};
    auto a = params, b = params[stride], c = params[2 * stride];
    auto delta = params[3 * stride], ad = params[4 * stride], ac = params[5 * stride];
    auto scale = params[6 * stride], u = params[7 * stride], v = params[8 * stride];
    auto denom = params[9 * stride], t = params[10 * stride];
    auto cs = params[11 * stride], sn = params[12 * stride], one = params[13 * stride];
    Sub(delta, b, a, mask, 1, binary); Muls(delta, delta, 0.5f, mask, 1, unary);
    Abs(ad, delta, mask, 1, unary);
    Max(scale, ad, ac, mask, 1, binary); Maxs(scale, scale, 1e-30f, mask, 1, unary);
    // For an active pivot |c|>1e-30, scale is the true max. The bounded
    // ratio avoids overflow and uses one division for hypot instead of two.
    Min(u, ad, ac, mask, 1, binary); Div(u, u, scale, mask, 1, binary);
    Mul(u, u, u, mask, 1, binary); Adds(u, u, 1.0f, mask, 1, unary);
    Sqrt(u, u, mask, 1, unary); Mul(u, u, scale, mask, 1, binary); Add(denom, ad, u, mask, 1, binary);
    Maxs(denom, denom, 1e-30f, mask, 1, unary); Div(t, c, denom, mask, 1, binary);
    Muls(v, t, -1.0f, mask, 1, unary);
    CompareScalar(signMask, delta, 0.0f, CMPMODE::GE, uint64_t(64), 1, unary);
    Select(t, signMask, t, v, SELMODE::VSEL_TENSOR_TENSOR_MODE, mask, 1, binary);
    Select(t, activeMask, t, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, 1, binary);
    Mul(u, t, t, mask, 1, binary); Adds(u, u, 1.0f, mask, 1, unary); Sqrt(u, u, mask, 1, unary);
    Div(cs, one, u, mask, 1, binary); Mul(sn, cs, t, mask, 1, binary);
}

// Small-block queue layout is matrix-major inside each coefficient array.
// Each repeat owns a padded pivot vector, with repeat strides in 32B blocks.
//
// Activity is used to suppress rotations below the convergence threshold and
// to report the remaining active directions after each Gram sweep.
__aicore__ inline void RotationThresholdRepeated(AscendC::LocalTensor<float> params,
    AscendC::LocalTensor<uint8_t> activeMask, int32_t n, int32_t repeatTimes,
    int32_t fieldPitch, float tol, bool initializeOne = true)
{
    using namespace AscendC;
    const uint64_t mask = n;
    const uint8_t rep = static_cast<uint8_t>(n / 8);
    const BinaryRepeatParams binary{1, 1, 1, rep, rep, rep};
    const UnaryRepeatParams unary{1, 1, rep, rep};
    auto a = params, b = params[fieldPitch], c = params[2 * fieldPitch];
    auto ac = params[5 * fieldPitch], u = params[7 * fieldPitch];
    auto active = params[15 * fieldPitch], accum = params[14 * fieldPitch];
    auto one = params[13 * fieldPitch];
    Mul(u, a, b, mask, repeatTimes, binary); Abs(u, u, mask, repeatTimes, unary);
    Sqrt(u, u, mask, repeatTimes, unary); Muls(u, u, tol, mask, repeatTimes, unary);
    Adds(u, u, 1e-30f, mask, repeatTimes, unary); Abs(ac, c, mask, repeatTimes, unary);
    Compare(activeMask, ac, u, CMPMODE::GT, mask, repeatTimes, binary);
    if (initializeOne) Duplicate(one, 1.0f, mask, repeatTimes, 1, rep);
    Select(active, activeMask, one, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
        mask, repeatTimes, binary);
    Add(accum, accum, active, mask, repeatTimes, binary);
}

__aicore__ inline void RotationCoefficientsRepeated(AscendC::LocalTensor<float> params,
    AscendC::LocalTensor<uint8_t> activeMask, AscendC::LocalTensor<uint8_t> signMask,
    int32_t n,int32_t repeatTimes,int32_t fieldPitch, bool deRijk = false, int32_t microPolicy = 0)
{
    using namespace AscendC;
    const uint64_t mask=n;
    const uint8_t rep=static_cast<uint8_t>(n/8);
    const BinaryRepeatParams binary{1,1,1,rep,rep,rep};
    const UnaryRepeatParams unary{1,1,rep,rep};
    auto a=params,b=params[fieldPitch],c=params[2*fieldPitch];
    auto delta=params[3*fieldPitch],ad=params[4*fieldPitch],ac=params[5*fieldPitch];
    auto scale=params[6*fieldPitch],u=params[7*fieldPitch],v=params[8*fieldPitch];
    auto denom=params[9*fieldPitch],t=params[10*fieldPitch];
    auto cs=params[11*fieldPitch],sn=params[12*fieldPitch],one=params[13*fieldPitch];
    Sub(delta,b,a,mask,repeatTimes,binary); Muls(delta,delta,0.5f,mask,repeatTimes,unary);
    Abs(ad,delta,mask,repeatTimes,unary);
    Max(scale,ad,ac,mask,repeatTimes,binary); Maxs(scale,scale,1e-30f,mask,repeatTimes,unary);
    Min(u,ad,ac,mask,repeatTimes,binary);
    if (microPolicy & 32) {
        Reciprocal(v,scale,mask,repeatTimes,unary);
        Mul(denom,scale,v,mask,repeatTimes,binary);
        Muls(denom,denom,-1.0f,mask,repeatTimes,unary);
        Adds(denom,denom,2.0f,mask,repeatTimes,unary);
        Mul(v,v,denom,mask,repeatTimes,binary);
        Mul(u,u,v,mask,repeatTimes,binary);
    } else Div(u,u,scale,mask,repeatTimes,binary);
    Mul(u,u,u,mask,repeatTimes,binary); Adds(u,u,1.0f,mask,repeatTimes,unary);
    Sqrt(u,u,mask,repeatTimes,unary); Mul(u,u,scale,mask,repeatTimes,binary);
    Add(denom,ad,u,mask,repeatTimes,binary); Maxs(denom,denom,1e-30f,mask,repeatTimes,unary);
    if (microPolicy & 64) {
        Reciprocal(v,denom,mask,repeatTimes,unary);
        Mul(u,denom,v,mask,repeatTimes,binary);
        Muls(u,u,-1.0f,mask,repeatTimes,unary);
        Adds(u,u,2.0f,mask,repeatTimes,unary);
        Mul(v,v,u,mask,repeatTimes,binary);
        Mul(t,c,v,mask,repeatTimes,binary);
    } else Div(t,c,denom,mask,repeatTimes,binary); Muls(v,t,-1.0f,mask,repeatTimes,unary);
    CompareScalar(signMask,delta,0.0f,CMPMODE::GE,mask,repeatTimes,unary);
    Select(t,signMask,t,v,SELMODE::VSEL_TENSOR_TENSOR_MODE,mask,repeatTimes,binary);
    Select(t,activeMask,t,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,mask,repeatTimes,binary);
    Mul(u,t,t,mask,repeatTimes,binary); Adds(u,u,1.0f,mask,repeatTimes,unary);
    if (microPolicy & 1) {
        Rsqrt(cs,u,mask,repeatTimes,unary);
        Mul(v,cs,cs,mask,repeatTimes,binary);
        Mul(v,v,u,mask,repeatTimes,binary);
        Muls(v,v,-0.5f,mask,repeatTimes,unary);
        Adds(v,v,1.5f,mask,repeatTimes,unary);
        Mul(cs,cs,v,mask,repeatTimes,binary);
    } else { Sqrt(u,u,mask,repeatTimes,unary); Div(cs,one,u,mask,repeatTimes,binary); }
    Mul(sn,cs,t,mask,repeatTimes,binary);
    if (deRijk) {
        // u'=cs*u-sn*v, v'=sn*u+cs*v. For an active a<b pair,
        // (cs,sn)->(sn,-cs) puts the larger norm in the U slot.
        // Inactive pairs keep the identity; padding and completed lanes cannot swap.
        Select(delta,activeMask,delta,0.0f,SELMODE::VSEL_TENSOR_SCALAR_MODE,
            mask,repeatTimes,binary);
        CompareScalar(signMask,delta,0.0f,CMPMODE::GT,mask,repeatTimes,unary);
        Muls(v,cs,-1.0f,mask,repeatTimes,unary);
        Select(cs,signMask,sn,cs,SELMODE::VSEL_TENSOR_TENSOR_MODE,mask,repeatTimes,binary);
        Select(sn,signMask,v,sn,SELMODE::VSEL_TENSOR_TENSOR_MODE,mask,repeatTimes,binary);
    }
}

}
