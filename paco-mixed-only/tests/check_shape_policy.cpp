// Host-only contract checks. They do not execute a decomposition.
#include "adaptive_plan.hpp"
#include "rectangular_policy.hpp"
#include "qr_shape_policy.hpp"
#include "input_contract.hpp"
#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace triangular;

void require(bool pass, const char* rule) {
    if (!pass) throw std::runtime_error(rule);
}

void check_sampling() {
    constexpr int h = 8192, k = 513;
    std::vector<float> x(h * k, 0.f), xt(h * k, 0.f);
    for (int c = 0; c < k; ++c) x[c * k + c] = 1;
    auto orth = SelectAdaptive(x.data(), h, k, false);
    require(orth.cap == 0 && orth.steps == 1 && orth.maxCos == 0, "orthogonal");
    for (int c = 0; c < k; ++c) x[c] = 1.f;
    auto correlated = SelectAdaptive(x.data(), h, k, false);
    require(correlated.cap == 0 && correlated.steps == 2 &&
            correlated.score > 1.8 && correlated.maxCos < .999, "concentrated");
    for (int c = 0; c < k; ++c) {
        for (int i = 0; i < h; ++i) xt[c * h + i] = x[i * k + c] * 0x1p-80f;
    }
    auto flipped = SelectAdaptive(xt.data(), h, k, true);
    require(flipped.score == correlated.score && flipped.maxCos == correlated.maxCos &&
            flipped.cap == correlated.cap && flipped.steps == correlated.steps,
            "scale and transpose");
    for (int i = 0; i < 4; ++i) {
        const int c = (2 * i + 1) * k / 32;
        x[c] = x[c * k + c] = 0x1p-10f;
    }
    auto graded = SelectAdaptive(x.data(), h, k, false);
    require(graded.small == 4 && graded.cap == 0, "small-column threshold");
}
} // namespace

int main() try {
    using namespace triangular;
    std::uint64_t shapes = 0, direct = 0, eligible = 0, aligned = 0;
    for (int m = 1; m <= 8192; ++m) {
        for (int n = 1; n <= 8192; ++n) {
            const int k = std::min(m, n), h = std::max(m, n);
            const int order = MicroOrder(m, n);
            require(order == (h <= 32 ? ((h + 7) / 8) * 8 : 0), "micro dispatch");
            const auto plan = PlanRectangular(h, k);
            const bool qr = m != n && k >= 32 && k <= 512;
            require(plan.qrSeed == qr, "direct QR interval");
            require(plan.width >= k && plan.width <= h, "physical width");
            require(plan.micro == (qr && k <= 64 && h > 64), "micro range");
            require(plan.band == (qr && k >= 192), "band range");
            const auto backend = PlanBasis(BasisProduct::Hybrid, k, plan.qrSeed);
            const bool custom = k >= 512 && k % 128 == 0 && !qr;
            require(backend == (custom ? BasisProduct::Hybrid : BasisProduct::Fp32),
                    "basis backend guard");
            ++shapes;
            direct += qr;
            eligible += !qr && k >= 512;
            aligned += custom && k >= 1024;
        }
    }
    int orders = 0;
    for (int k = 512; k <= 8192; k += 128) {
        const int d = BasisDigits(k);
        require((d == 64 || d == 128) && k % d == 0, "contraction width");
        require((k * k) % 4096 == 0 && 128 % (4096 / d) == 0, "pack tails");
        for (int steps = 1; steps <= 4; ++steps) {
            for (int index = 0; index < steps; ++index) {
                auto product = BasisAt(BasisProduct::Hybrid, index, steps);
                require(product == (index + 1 == steps ? BasisProduct::StructuredFp32 :
                                   BasisProduct::Rot128), "hybrid sequence");
            }
        }
        ++orders;
    }
    check_sampling();
    using namespace input_plan;
    require(Choose(512, 4, .1f, 1.f).reason == Graded, "graded");
    require(Choose(1024, 0, .999f, 1.f).reason == Graded, "dependent");
    require(Choose(1024, 0, 1e-5f, 0.f).reason == Orthogonal, "orthogonal bound");
    require(Choose(1024, 0, .3f, 1.8f).cap == 2, "score bound");
    require(Choose(1024, 0, .3f, 1.81f).reason == Concentrated, "high score");
    require(Choose(8192, 0, .1f, 1.f).cap == 4, "largest cap");
    require(LegacyCap(8192, 2048, false, 1.f) == 0, "legacy aspect");
    require(LegacyCap(4096, 4096, true, 1.f) == 2, "legacy cap");
    std::cout << "shapes,direct_qr,adaptive_eligible,auto_structured,aligned_orders,result\n"
              << shapes << ',' << direct << ',' << eligible << ',' << aligned
              << ',' << orders << ",PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
