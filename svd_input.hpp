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
// With the sign bit cleared, the integer ordering agrees with the absolute
// value of every finite binary32 number. All NaNs and infinities compare
// at least as large as kInfinity, including signalling NaNs and negative NaNs.
constexpr uint32_t kInfinity=0x7f800000u;
inline uint32_t PeakBits(const float* data, size_t count) {
    static_assert(sizeof(float)==sizeof(uint32_t) && std::numeric_limits<float>::is_iec559);
    uint32_t peak=0;
    size_t i=0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    auto a=vdupq_n_u32(0), b=a;
    const auto mask=vdupq_n_u32(0x7fffffffu);
    for(;i+8<=count;i+=8) {
        a=vmaxq_u32(a,vandq_u32(mask,vreinterpretq_u32_f32(vld1q_f32(data+i))));
        b=vmaxq_u32(b,vandq_u32(mask,vreinterpretq_u32_f32(vld1q_f32(data+i+4))));
    }
    peak=vmaxvq_u32(vmaxq_u32(a,b));
#endif
    for(;i<count;++i) {
        uint32_t bits;
        std::memcpy(&bits,data+i,sizeof(bits));
        peak=std::max(peak,bits&0x7fffffffu);
    }
    return peak;
}

inline float Magnitude(uint32_t bits) {
    float x;
    std::memcpy(&x,&bits,sizeof(x));
    return x;
}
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
