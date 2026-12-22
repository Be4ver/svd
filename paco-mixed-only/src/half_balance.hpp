#pragma once
#include "kernel_operator.h"

namespace blocked_jacobi {
// A positive pair of scales selects block-floating FP16. All b rows of a
// block share one immutable scale. A zero sentinel selects the ordinary path.
struct HalfBalance {
    float a, b;
    __aicore__ inline bool Enabled() const { return a > 0.0f; }

    __aicore__ inline void Quadrant(AscendC::LocalTensor<float> q, int d, float factor) const {
        const auto stride = static_cast<uint8_t>(d / 8);
        AscendC::Muls(q, q, factor, static_cast<uint64_t>(d/2),
                      static_cast<uint8_t>(d/2), {1,1,stride,stride});
    }
    __aicore__ inline void RestoreGram(AscendC::LocalTensor<float> g, int d) const {
        // D G D / max(a,b)^2 has the same Jacobi angles as the unscaled Gram.
        const float maximum = a > b ? a : b;
        const float x = a / maximum, y = b / maximum;
        Quadrant(g, d, x*x);
        Quadrant(g[d/2], d, x*y);
        Quadrant(g[d*d/2], d, x*y);
        Quadrant(g[d*d/2 + d/2], d, y*y);
    }
    __aicore__ inline void Pack(AscendC::LocalTensor<float> g,
                               AscendC::LocalTensor<float> r, int d) const {
        // G is dead. Use its exact byte span for [D^-1 R D, R], each half.
        auto out = g.ReinterpretCast<half>();
        AscendC::Cast(out[d*d], r, AscendC::RoundMode::CAST_RINT, d*d);
        Quadrant(r[d/2], d, b/a);
        Quadrant(r[d*d/2], d, a/b);
        AscendC::Cast(out, r, AscendC::RoundMode::CAST_RINT, d*d);
    }
};
}
