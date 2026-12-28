#pragma once

namespace bcj {
// Panel layout in FP32 words: [real/imag, side, pair, lane, B | optional H].
// Each row of B and H is padded separately to 32 bytes. A dummy zero row
// makes odd orders even. A whole round-robin sweep restores the input order.
constexpr int kWorkers = 40;
// Match batched complex Jacobi on the same [2^39,2^40) input scale.
constexpr float kMinPivotNorm = 0x1p-30f;
// The single-input entry always packs one matrix, at most 16 pairs.
constexpr int kPitch = 16;
constexpr int kPlane = 10 * 1024;
// One independently owned status line per panel. Cycle counts include local
// pipeline drains, there are no AIC or inter-worker waits.
enum TraceField {
    PanelId, WorkerId, Sweeps, LastRotations, LoadCycles, SolveCycles,
    NormalizeCycles, StoreCycles, TraceWords
};
} // namespace bcj
