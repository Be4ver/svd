#pragma once
#include <cstdint>
#include "gram_refinement_options.hpp"

#ifndef SVD_REUSE_GRAM_DIAGONAL
#define SVD_REUSE_GRAM_DIAGONAL 0
#endif

#if defined(__DAV_C220_CUBE__) || defined(__DAV_C220_VEC__)
#define SVD_DIAG_FN __aicore__ inline
#else
#define SVD_DIAG_FN inline
#endif

namespace blocked_jacobi {
// The extra bit signals that the caller allocated nb further b-by-b slots.
// Older launches and stand-alone precision modes never advertise them.
constexpr int kGramDiagonalStorage = 1 << 8;
constexpr int64_t kGramCrossRequest = int64_t(1) << 48;

SVD_DIAG_FN constexpr bool UseGramDiagonal(bool skipPairs, bool halfInput,
                                         int block, int width, int blocks) {
    return SVD_REUSE_GRAM_DIAGONAL && SVD_ENABLE_GRAM_REFINEMENT &&
           SVD_FUSE_GRAM_REFINEMENT && skipPairs && !halfInput && blocks>=4 &&
           blocks<=256 && (block==32 || block==64) && width>=1024;
}

// At epoch e a block last changed by Apply(e-1) has modification version e.
// It MUST take a full Gram now: no check can already cover that new version.
// Even a skipped pair therefore keeps valid diagonal slots on both sides.
SVD_DIAG_FN constexpr bool CanReuseGramDiagonal(int sweep, int round, int epoch,
                                                int64_t modA, int64_t modB) {
    return sweep>0 && round>0 && modA<epoch && modB<epoch;
}
SVD_DIAG_FN constexpr int64_t EncodeGramRequest(int64_t token, bool skip, bool cross) {
    return skip ? -token : cross ? (token | kGramCrossRequest) : token;
}
SVD_DIAG_FN constexpr int64_t GramToken(int64_t request) {
    return request<0 ? -request : request & ~kGramCrossRequest;
}
SVD_DIAG_FN constexpr bool CrossRequest(int64_t request) {
    return request>0 && (request & kGramCrossRequest)!=0;
}
} // namespace blocked_jacobi
#undef SVD_DIAG_FN
