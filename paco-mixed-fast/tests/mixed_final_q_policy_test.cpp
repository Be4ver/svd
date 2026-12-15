#include <cassert>
#include <initializer_list>
#include "mixed_final_q_policy.hpp"

int main() {
    using blocked_jacobi::ShouldNormalizeFinalMixedQ;
    assert(ShouldNormalizeFinalMixedQ(true, true, 32, "auto"));
    assert(!ShouldNormalizeFinalMixedQ(true, true, 64, "auto"));
    assert(ShouldNormalizeFinalMixedQ(true, true, 64, "on"));
    assert(!ShouldNormalizeFinalMixedQ(true, true, 32, "off"));
    for (const auto mode : {"auto", "on", "off"}) {
        assert(!ShouldNormalizeFinalMixedQ(false, true, 32, mode));
        assert(!ShouldNormalizeFinalMixedQ(true, false, 32, mode));
    }
}
