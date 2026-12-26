#pragma once

namespace bcj {
// Panel layout in FP32 words: [real/imag, side, pair, lane, B | optional H].
// Each row of B and H is padded separately to 32 bytes. A dummy zero row
// makes odd orders even. A whole round-robin sweep restores the input order.
constexpr int kWorkers = 40;
constexpr int kPitch = 64;  // one Vector repeat of independent Jacobi pairs
constexpr int kPlane = 2 * kPitch * 64;
constexpr int kProducts = 2 * kPitch * 32;
constexpr int kParams = 24 * kPitch;
constexpr int kBroadcast = 5 * 8 * kPitch;
constexpr int kUbWords = 4 * kPlane + kProducts + kParams + kBroadcast + 16;
static_assert(kUbWords * sizeof(float) <= 184 * 1024, "AIV UB budget exceeded");

// One independently owned status line per panel. Cycle counts include local
// pipeline drains, there are no AIC or inter-worker waits.
enum TraceField {
    PanelId, WorkerId, Sweeps, LastRotations, LoadCycles, SolveCycles,
    NormalizeCycles, StoreCycles, TraceWords
};
} // namespace bcj
