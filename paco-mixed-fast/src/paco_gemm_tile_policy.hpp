#pragma once

#if defined(PACO_GEMM_HOST_TEST)
#define PACO_GEMM_TILE_INLINE inline
#else
#define PACO_GEMM_TILE_INLINE __aicore__ inline
#endif

namespace paco_gemm {

struct Fp16TilePolicy {
    int gram_l1_k;
    int gram_l0_k;
    int apply_l1_n;
    int apply_l0_n;
    bool valid;
};

PACO_GEMM_TILE_INLINE constexpr Fp16TilePolicy GetFp16TilePolicy(int d) {
    if (d == 128) return {512, 128, 512, 128, true};
    if (d > 0 && d <= 64) return {1024, 256, 1024, 256, true};
    return {0, 0, 0, 0, false};
}

PACO_GEMM_TILE_INLINE constexpr int GramLoadDataRepeatTimes(int d, int l0_k) {
    const int da = ((d + 15) / 16) * 16;
    const int ka = ((l0_k + 15) / 16) * 16;
    return (da / 16) * (ka / 16);
}

PACO_GEMM_TILE_INLINE constexpr bool FitsFp16TileCapacity(int d, Fp16TilePolicy p) {
    return p.valid &&
        d * p.gram_l1_k * 2 <= 128 * 1024 &&
        d * p.gram_l0_k * 2 <= 32 * 1024 &&
        d * p.apply_l1_n * 2 <= 128 * 1024 &&
        d * p.apply_l0_n * 2 <= 32 * 1024 &&
        d * p.apply_l0_n * 4 <= 64 * 1024 &&
        GramLoadDataRepeatTimes(d, p.gram_l0_k) <= 255;
}

}  // namespace paco_gemm

#undef PACO_GEMM_TILE_INLINE
