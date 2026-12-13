#pragma once

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_PREPARE_AICORE __aicore__
#else
#define BLOCKED_JACOBI_PREPARE_AICORE
#endif

namespace blocked_jacobi {
BLOCKED_JACOBI_PREPARE_AICORE constexpr bool NeedsIdentityMaskPreparation(bool prepared) {
    return !prepared;
}
} // namespace blocked_jacobi

#undef BLOCKED_JACOBI_PREPARE_AICORE