#pragma once

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_ROUND_POLICY_AICORE __aicore__
#else
#define BLOCKED_JACOBI_ROUND_POLICY_AICORE
#endif

namespace blocked_jacobi {
BLOCKED_JACOBI_ROUND_POLICY_AICORE constexpr int RoundLocalSweeps(int round, int diagLocalSweeps) {
    return round == 0 ? diagLocalSweeps : 1;
}
// Dense pairs run masked rotations directly. Inactive lanes always get
// (cos,sin)=(1,0). Sparse pairs pay a V->S test to avoid entire empty
// rounds. This predicate does not alter the pivot threshold or active bits.
BLOCKED_JACOBI_ROUND_POLICY_AICORE constexpr bool CheckRoundActivity(
    bool crossOnly, int sweep, int active, int block) {
    return !crossOnly || sweep>0 || active<=2*block;
}
} // namespace blocked_jacobi

#undef BLOCKED_JACOBI_ROUND_POLICY_AICORE