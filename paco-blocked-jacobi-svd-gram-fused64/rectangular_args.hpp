#pragma once
#include <cstdint>

// Immutable per-call descriptor, uploaded before the sole kernel launch.
// All addresses refer to disjoint device allocations owned by the host object.
struct RectangularArgs {
    uint64_t raw, packed, qrA, qrQ, scale, tau, t, w, y, eye, work, finalQ;
    uint64_t bout, sout, vtout, qout, ticks;
    int32_t m, n, batch, computeU;
};
static_assert(sizeof(RectangularArgs) == 152, "host/device descriptor ABI");
