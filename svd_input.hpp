#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace svd_input {
constexpr uint32_t kInfinity=0x7f800000u;
#if defined(__aarch64__) && defined(__ARM_NEON)
// Four FP32 rows to four columns. Shared by both complex host layouts.
inline float32x4x4_t Transpose4(float32x4_t a,float32x4_t b,float32x4_t c,float32x4_t d) {
    const auto ab=vtrnq_f32(a,b),cd=vtrnq_f32(c,d);
    float32x4x4_t out;
    for(int i=0;i<2;++i) {
        out.val[i]=vcombine_f32(vget_low_f32(ab.val[i]),vget_low_f32(cd.val[i]));
        out.val[i+2]=vcombine_f32(vget_high_f32(ab.val[i]),vget_high_f32(cd.val[i]));
    }
    return out;
}
#endif
} // namespace svd_input
