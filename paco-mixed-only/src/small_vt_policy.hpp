#pragma once

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_SMALL_VT_AICORE __aicore__
#else
#define BLOCKED_JACOBI_SMALL_VT_AICORE
#endif

namespace blocked_jacobi {
BLOCKED_JACOBI_SMALL_VT_AICORE constexpr bool ShouldNormalizeSmallVt(
    float sigma, float largest, bool preserveSmallVt)
{
    const float reference = largest > 1.0e-30f ? largest : 1.0e-30f;
    const float threshold = preserveSmallVt ? 0.0f : 1.0e-6f * reference;
    return sigma > threshold;
}
} // namespace blocked_jacobi

#undef BLOCKED_JACOBI_SMALL_VT_AICORE
