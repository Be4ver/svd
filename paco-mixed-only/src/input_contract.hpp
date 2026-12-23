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
             ScanTicks, MaxWaitTicks, PackTicks, SampleTicks, GramWaitTicks, DecisionTicks };
constexpr const char* Name(int reason) {
    return reason==Graded?"graded-or-dependent":reason==Orthogonal?"nearly-orthogonal":
           reason==Concentrated?"concentrated":reason==General?"general":"standard";
}

struct Choice {
    int cap, steps, reason;
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr Choice Choose(int k,int small,float cosine,float score) {
    const int extra=k<=5120?2:3;
    if(small>=samples/4 || cosine>=0.999f) return {0,extra,Graded};
    if(cosine<=1e-5f) return {0,1,Orthogonal};
    if(score>1.8f) return {0,extra,Concentrated};
    return {k==8192?4:(k<1024?1:2),k<=3072?1:extra,General};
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
