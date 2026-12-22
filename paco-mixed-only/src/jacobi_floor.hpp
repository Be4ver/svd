#pragma once

namespace blocked_jacobi {
// Inputs are scaled before Jacobi. Limit the denominator of the correlation
// test, never the diagonal used for rotations or the reported singular values.
// The product of two such bounds is the smallest normal FP32 number. Without
// this guard, underflow makes roundoff in a null row trigger endless sweeps.
constexpr float kMinGramDiagonal = 0x1p-63f;
}
