#pragma once
#include <cstddef>

namespace fast_qr {

constexpr int kGramWords = 2048;

#if defined(__CCE_AICORE__)
#define FAST_QR_INLINE __aicore__ inline
#else
#define FAST_QR_INLINE inline
#endif

// Avoid 32 KiB HBM bank conflicts on 8192-tall matrices.
FAST_QR_INLINE constexpr int QrPitch(int ld) {
    return ld == 8192 ? ld + 64 : ld;
}

struct QrLayout {
    int t, y, p, z, splitP, splitZ, g, words;
    FAST_QR_INLINE QrLayout(int ld, int width) {
        t = kGramWords;
        y = t + 64 * 64;
        p = y + 256 * ld;
        z = p + 128 * width;
        splitP = z + 128 * ld;
        splitZ = splitP + 128 * width;
        g = splitZ + 128 * ld;
        words = g + 64 * 64;
    }
};

// Total workspace bytes in fastQrWs:
//   QrLayout(ld, width).words + width * 64 (archived T) + width (tau) + width (scales).
FAST_QR_INLINE size_t WorkspaceBytes(int ld, int width) {
    const QrLayout layout(ld, width);
    const size_t words = static_cast<size_t>(layout.words) +
                         static_cast<size_t>(width) * 64 +
                         static_cast<size_t>(width) * 2 + 64;
    return ((words * sizeof(float) + 63) / 64) * 64;
}

FAST_QR_INLINE size_t MatrixBytes(int ld, int width) {
    const size_t bytes = static_cast<size_t>(width) * QrPitch(ld) * sizeof(float);
    return ((bytes + 63) / 64) * 64;
}

FAST_QR_INLINE constexpr bool CanUseFastQr(int m, int n, bool sortRows, bool guarded) {
    return !sortRows && !guarded && n >= 1024 && m >= n && m <= 8192;
}

#undef FAST_QR_INLINE
} // namespace fast_qr
