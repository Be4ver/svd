#pragma once

#ifndef SVD_REUSE_OUTPUT_NORMS
#define SVD_REUSE_OUTPUT_NORMS 0
#endif

namespace blocked_jacobi {
// The host still provides a full-size B slot. With this bit it promises
// not to consume B and grants the final norm table exclusive use of it.
constexpr int kReuseOutputNorms = 1 << 9;

// Standalone solves can request Vt without materializing the rotated
// matrix. Bits 10..24 are reserved by band layout and pair scheduling.
constexpr int kSkipRotatedOutput = 1 << 25;

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool ReuseOutputNorms(int precision,int batch,int split,bool rectangular,bool accumulate) {
    return SVD_REUSE_OUTPUT_NORMS && (precision & kReuseOutputNorms) && batch==1 && split<0
        && !rectangular && !accumulate && !(precision & 32)
        && ((precision & 3)==1 || (precision & 3)==2);
}
} // namespace blocked_jacobi
