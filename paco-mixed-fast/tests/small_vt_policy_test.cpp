#include <cassert>
#include "rectangular_args.hpp"
#include "small_vt_policy.hpp"

int main() {
    using blocked_jacobi::ShouldNormalizeSmallVt;
    using blocked_jacobi::EncodeRectangularMode;
    using blocked_jacobi::RectangularMode;
    using blocked_jacobi::RectangularPreserveSmallVt;

    // The opt-in path keeps nonzero directions below the legacy 1e-6 cutoff.
    assert(!ShouldNormalizeSmallVt(5.0e-7f, 1.0f, false));
    assert(ShouldNormalizeSmallVt(5.0e-7f, 1.0f, true));
    assert(!ShouldNormalizeSmallVt(0.0f, 1.0f, true));
    assert(ShouldNormalizeSmallVt(2.0e-6f, 1.0f, false));
    assert(!ShouldNormalizeSmallVt(1.0e-37f, 0.0f, false));
    assert(ShouldNormalizeSmallVt(1.0e-20f, 0.0f, false));

    // The descriptor keeps its legacy phase values while adding the opt-in bit.
    assert(EncodeRectangularMode(1, false) == 1);
    assert(EncodeRectangularMode(2, false) == 2);
    const uint32_t finishAndPreserve = EncodeRectangularMode(2, true);
    assert(RectangularMode(finishAndPreserve) == 2);
    assert(RectangularPreserveSmallVt(finishAndPreserve));
    assert(!RectangularPreserveSmallVt(EncodeRectangularMode(1, false)));
}
