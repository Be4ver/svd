#pragma once
#include "kernel_operator.h"

namespace batched_gesvdj {
// Same lower bound as single-matrix PACO. Only the pivot decision uses
// the floor. Its square is the smallest normal FP32 value. This prevents
// both a*b and a squared norm rounded to zero from causing endless sweeps.
// Rotation angles and singular values use the original data.
constexpr float kMinGramDiagonal = 0x1p-63f;

// Small-block panel layout is matrix-major inside each coefficient array.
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
    auto v = params[8 * fieldPitch];
    Maxs(u, a, kMinGramDiagonal, mask, repeatTimes, unary);
    Maxs(v, b, kMinGramDiagonal, mask, repeatTimes, unary);
    Mul(u, u, v, mask, repeatTimes, binary);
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
    auto delta=params[3*fieldPitch],ad=params[4*fieldPitch];
    auto scale=params[6*fieldPitch],u=params[7*fieldPitch],v=params[8*fieldPitch];
    auto denom=params[9*fieldPitch],t=params[10*fieldPitch];
    auto cs=params[11*fieldPitch],sn=params[12*fieldPitch],one=params[13*fieldPitch];
    // Use the same bounded hypot as the QR square path. The sign,
    // tangent, and relative test are invariant under power-of-two scaling.
    Sub(delta,b,a,mask,repeatTimes,binary);
    Muls(delta,delta,0x1p39f,mask,repeatTimes,unary);
    Muls(scale,c,0x1p40f,mask,repeatTimes,unary);
    Abs(ad,delta,mask,repeatTimes,unary);
    if (microPolicy & 32) {
        // Optional reciprocal diagnostic for the normalized hypot.
        Abs(u,scale,mask,repeatTimes,unary);
        Max(denom,ad,u,mask,repeatTimes,binary);
        Maxs(denom,denom,1e-30f*0x1p40f,mask,repeatTimes,unary);
        Min(u,ad,u,mask,repeatTimes,binary);
        Reciprocal(v,denom,mask,repeatTimes,unary);
        Mul(t,denom,v,mask,repeatTimes,binary);
        Muls(t,t,-1.0f,mask,repeatTimes,unary);
        Adds(t,t,2.0f,mask,repeatTimes,unary);
        Mul(v,v,t,mask,repeatTimes,binary);
        Mul(u,u,v,mask,repeatTimes,binary);
        Mul(u,u,u,mask,repeatTimes,binary);
        Adds(u,u,1.0f,mask,repeatTimes,unary);
        Sqrt(u,u,mask,repeatTimes,unary);
        Mul(u,u,denom,mask,repeatTimes,binary);
    } else {
        Mul(u,scale,scale,mask,repeatTimes,binary);
        MulAddDst(u,delta,delta,mask,repeatTimes,binary);
        Sqrt(u,u,mask,repeatTimes,unary);
    }
    Add(denom,ad,u,mask,repeatTimes,binary);
    Maxs(denom,denom,1e-30f*0x1p40f,mask,repeatTimes,unary);
    if (microPolicy & 64) {
        Reciprocal(v,denom,mask,repeatTimes,unary);
        Mul(u,denom,v,mask,repeatTimes,binary);
        Muls(u,u,-1.0f,mask,repeatTimes,unary);
        Adds(u,u,2.0f,mask,repeatTimes,unary);
        Mul(v,v,u,mask,repeatTimes,binary);
        Mul(t,scale,v,mask,repeatTimes,binary);
    } else Div(t,scale,denom,mask,repeatTimes,binary);
    Muls(v,t,-1.0f,mask,repeatTimes,unary);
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
