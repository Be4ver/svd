#pragma once

namespace bcj {
// Panel layout in FP32 words: [real/imag, side, pair, lane, B | optional H].
// Each row of B and H is padded separately to 32 bytes. A dummy zero row
// makes odd orders even. A whole round-robin sweep restores the input order.
constexpr int kWorkers = 40;
// Each nonzero matrix is scaled to a peak in [2^39,2^40). Only
// roundoff tails below 2^-69 relative to the peak reach this floor.
constexpr float kMinPivotNorm = 0x1p-30f;
constexpr int kPitch = 128;  // at most two Vector repeats of independent pairs
constexpr int kPlane = 24 * 8 * 48;  // 8 full 24x24 or 4 full 32x32 matrices
constexpr int kSkew = 64;
constexpr int kParams = 24 * kPitch;
constexpr int kBroadcast = 5 * 8 * kPitch;
// Gram and Finish borrow the inactive plane for product scratch.
// Two complex panels, or a 32-row complex panel plus one spare plane.
// The last 5*pitch words before the trace hold the ring and reduction maps.
constexpr int kUbWords = 4 * kPlane + kSkew + kParams + kBroadcast + 5 * kPitch + 16;
static_assert(3 * 32 * 6 * 64 <= 4 * kPlane, "compact panel storage");
static_assert(kParams + kBroadcast >= 8192, "QR and sparse scratch storage");
static_assert(kUbWords * sizeof(float) <= 184 * 1024, "AIV UB budget exceeded");

// One independently owned status line per panel. Cycle counts include local
// pipeline drains, there are no AIC or inter-worker waits.
enum TraceField {
    PanelId, WorkerId, Sweeps, LastRotations, LoadCycles, SolveCycles,
    NormalizeCycles, StoreCycles, TraceWords
};
} // namespace bcj
