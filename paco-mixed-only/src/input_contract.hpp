#pragma once
#include <cstdint>

namespace input_plan {
// One stream submission owns one scratch area. The first 40 cache lines
// carry absolute maxima. The remaining rows carry 16x16 partial Grams.
constexpr int lanes=40, line=16, samples=16, gram=samples*samples;
constexpr int workspace=lanes*(line+gram);
constexpr int version=0x53564401;
enum Probe { None, Adaptive, Legacy };
enum Reason { Standard, Graded, Orthogonal, Concentrated, General };
enum Field { Version, Magnitude, Scale, Score, MaxCos, Small, Cap, Steps, ReasonId,
             ScanTicks, MaxWaitTicks, PackTicks, SampleTicks, GramWaitTicks, DecisionTicks, WeakPivots };
static_assert(WeakPivots<line);
constexpr const char* Name(int reason) {
    return reason==Graded?"graded-or-dependent":reason==Orthogonal?"nearly-orthogonal":
           reason==Concentrated?"concentrated":reason==General?"general":"standard";
}

struct Choice {
    int cap, steps, reason;
};

constexpr int HighBlock(int k,bool adaptive) {
    return k<1024?16:((adaptive && k>=6656) || k==8192?64:32);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr Choice Choose(int k,int small,float cosine,float score,int h=0) {
    const int extra=k<=5120?2:3;
    if(small>=samples/4 || cosine>=0.999f) return {0,extra,Graded};
    if(cosine<=1e-5f) return {0,1,Orthogonal};
    if(score>1.8f) {
        // Match the complex solver's moderate-concentration rule on 4096.
        // On the largest square, very concentrated spectra need fewer QR
        // steps. These decisions affect preconditioning only.
        if(h==k && k==4096 && score<6.f) return {0,3,Concentrated};
        if(h==k && k>=7168 && score>=6.f) return {0,2,Concentrated};
        return {0,extra,Concentrated};
    }
    if(k>7168 && !small && cosine<.075f && score<=1.45f) return {4,2,General};
    return {k==8192?4:(k<1024?1:2),k<=3072?1:extra,General};
}

// Keep Q0 and project in the k-dimensional coordinates of R0. With
// dependent or strongly graded columns, refresh from the original matrix
// instead so QR roundoff does not dominate the numerical null space.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool ProjectR(int h,int k,int probe,int reason=Standard) {
    return probe==Adaptive && h>k && k>512 && reason!=Graded;
}

// For A = Q R with nearly orthogonal columns, the triangular factor is
// already a good input to FP32 Jacobi. This skips only the basis/refresh
// projection. Unsampled correlations still see the complete Jacobi sweep.
// The initial QR also produces the long factor on ProjectR rectangles.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool DirectAfterQr(int h,int k,int requestedSteps,int requestedCap,int reason) {
    return (h==k || ProjectR(h,k,Adaptive)) && k>=512 &&
           requestedSteps<0 && requestedCap<0 && reason==Orthogonal;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr int LegacyCap(int h,int k,bool wide,float score) {
    const float offset=wide?0.f:1.f-float(k)/h;
    const float excess=score-offset;
    return k<2048 || h>2*k || excess<0.10f*(1.f+offset) || excess>1.15f ? 0 : (k>=4096?2:1);
}
} // namespace input_plan
