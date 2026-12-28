#pragma once
#include "projection_contract.hpp"

namespace triangular {
// m and k describe the taller orientation. Only a strictly rectangular
// solve has a right refresh. A square refresh consumes a different basis.
struct RectangularPlan {
    bool qrSeed, micro, packed, band;
    int width;  // Physical column count used by QR, projection and Jacobi.
};

constexpr RectangularPlan PlanRectangular(int m,int k) {
    // A narrow panel that outgrows the resident vector path can use a
    // zero-padded 64-column QR. Its height must leave room for the refresh.
    const bool qr=m>k && (k>=32 || (m>64 && k>=2)) && k<=512;
    // Zero extension is confined to a single panel. Keep the tall and
    // square refreshes distinct even when the original long side is 64.
    const bool micro=qr && k<=64 && m>64;
    const int width=micro?64:k;
    return {qr,micro,qr && projection_contract::PackedRightSupported(width),
            qr && k>=192,width};
}
} // namespace triangular
