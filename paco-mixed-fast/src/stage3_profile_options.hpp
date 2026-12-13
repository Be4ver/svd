#pragma once

#ifndef SVD_PROFILE_STAGE3
#define SVD_PROFILE_STAGE3 0
#endif

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_STAGE3_OPTIONS_AICORE __aicore__
#else
#define BLOCKED_JACOBI_STAGE3_OPTIONS_AICORE
#endif

namespace blocked_jacobi {
constexpr int kStage3ProfilePrecisionBit = 8;

BLOCKED_JACOBI_STAGE3_OPTIONS_AICORE constexpr bool Stage3ProfileRequested(int precision) {
#if SVD_PROFILE_STAGE3
    return (precision & kStage3ProfilePrecisionBit) != 0;
#else
    (void)precision;
    return false;
#endif
}

constexpr int Stage3ProfilePrecision(int precision, bool enabled) {
    return enabled ? precision | kStage3ProfilePrecisionBit : precision;
}

inline const char* Stage3ProfileOptionError(bool requested, int split) {
    if (!requested) return nullptr;
#if SVD_PROFILE_STAGE3
    if (split >= 0) return "--profile-stage3 requires the core-local schedule";
    return nullptr;
#else
    (void)split;
    return "--profile-stage3 requires a build with SVD_PROFILE_STAGE3 enabled";
#endif
}
} // namespace blocked_jacobi

#undef BLOCKED_JACOBI_STAGE3_OPTIONS_AICORE
