#pragma once
#include <cstdint>

// Immutable per-call descriptor, uploaded before the sole kernel launch.
// All addresses refer to host-owned device allocations. A transposed
// square basis may bind raw=qrA and qout=qrQ when no padding is needed.
struct RectangularArgs {
    uint64_t raw, packed, qrA, qrQ, scale, tau, t, w, y, eye, work, finalQ;
    uint64_t bout, sout, vtout, qout, ticks;
    int32_t m, n, batch, computeU;
    uint64_t rowNorms, rowOrder, inverseRowOrder;
    uint32_t abiVersion, reserved;
};
constexpr uint32_t kRectangularArgsAbiVersion = 2;
// Optional internal prepare-only launch; legacy reserved encodings are unchanged.
constexpr uint32_t kRectangularPrepareOnly = 0x8u;
// Native QR receives scaled data. Optional row sorting is restricted to QR1.
constexpr uint32_t kRectangularNativeQr = 0x10u;
constexpr uint32_t kRectangularNativeQrPadded32 = 0x20u;
constexpr uint32_t kRectangularNativeQrSort = 0x40u;
constexpr uint32_t kRectangularNativeQrThin = 0x80u;
constexpr uint32_t kRectangularNativeQrInputT = 0x100u;
constexpr uint32_t kRectangularNativeQrAligned = 0x200u;
// Only the standalone single-panel kernel accepts this flag. The lane
// completion array has one extra 64-byte decision line after lane 39.
constexpr uint32_t kRectangularGuardedQr = 0x400u;
// AV was materialized in column-major order. Only the private, disposable
// projection buffer may be overwritten by the native Householder QR.
constexpr uint32_t kRectangularProjectedColumns = 0x800u;
constexpr int64_t kPanelAccepted=1, kPanelSmallPivot=2, kPanelLargeInverse=3;
static_assert(sizeof(RectangularArgs) == 184, "host/device descriptor ABI");

#if defined(__CCE_AICORE__)
#define BLOCKED_JACOBI_RECT_ARGS_AICORE __aicore__
#else
#define BLOCKED_JACOBI_RECT_ARGS_AICORE
#endif

namespace blocked_jacobi {
constexpr uint32_t kRectangularPhaseMask = 0x3u;
constexpr uint32_t kRectangularPreserveSmallVt = 0x4u;

BLOCKED_JACOBI_RECT_ARGS_AICORE constexpr uint32_t EncodeRectangularMode(
    uint32_t phase, bool preserveSmallVt)
{
    return (phase & kRectangularPhaseMask) |
        (preserveSmallVt ? kRectangularPreserveSmallVt : 0u);
}

BLOCKED_JACOBI_RECT_ARGS_AICORE constexpr uint32_t RectangularMode(uint32_t encoded)
{
    return encoded & kRectangularPhaseMask;
}

BLOCKED_JACOBI_RECT_ARGS_AICORE constexpr bool RectangularPreserveSmallVt(uint32_t encoded)
{
    return (encoded & kRectangularPreserveSmallVt) != 0;
}
} // namespace blocked_jacobi

#undef BLOCKED_JACOBI_RECT_ARGS_AICORE
