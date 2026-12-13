#pragma once
#include <string>

namespace blocked_jacobi {
inline bool ShouldNormalizeFinalMixedQ(bool singleQr, bool computeQ, int block,
                                       const std::string& mode) {
    return singleQr && computeQ && (mode == "on" || (mode == "auto" && block == 32));
}
} // namespace blocked_jacobi
