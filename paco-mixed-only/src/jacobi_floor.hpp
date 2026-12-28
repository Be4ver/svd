#pragma once

namespace blocked_jacobi {
// Inputs are scaled before Jacobi. Limit the denominator of the correlation
// test, never the diagonal used for rotations or the reported singular values.
// The product of two such bounds is the smallest normal FP32 number. Without
// this guard, underflow makes roundoff in a null row trigger endless sweeps.
constexpr float kMinGramDiagonal = 0x1p-63f;
// The blocked solver normalizes by the largest element before its first
// sweep. Distinguishing correlations between normalized rows below half
// an FP32 epsilon is ill-conditioned. This floor only changes the test
// denominator. The rotation itself still uses the original Gram entries.
constexpr float kBlockGramFloor = 0x1p-48f;
}
