// Host-only contract checks. They do not execute a decomposition.
#include "adaptive_plan.hpp"
#include "rectangular_policy.hpp"
#include "qr_shape_policy.hpp"
#include "input_contract.hpp"
#include "solve_contract.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
using namespace triangular;

void require(bool pass, const char* rule) {
    if (!pass) throw std::runtime_error(rule);
}

// Model the two vector passes in Expand256, including tie-to-even
// rounding followed by a backwards carry before the INT8 narrowing.
void check_projection() {
    using namespace projection_contract;
    auto expand=[](float value) {
        std::array<int,kDigits> d{};
        float x=value;
        for(auto& digit:d) {
            digit=static_cast<int>(std::nearbyint(x));
            x=(x-digit)*kRadix;
        }
        for(int j=kDigits-1;j>0;--j) {
            int carry=std::max(d[j]-127,0);
            d[j-1]+=carry;
            d[j]-=kRadix*carry;
        }
        double decoded=0;
        for(int digit:d) {
            require(digit>=-128 && digit<128,"projection digit overflow");
            decoded=kRadix*decoded+digit;
        }
        require(std::abs(std::ldexp(decoded,-kDigitBits*(kDigits-1))-value)<=0x1p-41,
                "projection carry lost a low bit");
        return d;
    };
    for(int sign:{-1,1}) {
        for(float x:{.5f,127.5f/256,.5f-0x1p-17f,91.f,64.f,0x1p-41f}) {
            expand(sign*x);
            expand(sign*std::nextafter(x,0.f));
            expand(sign*std::nextafter(x,100.f));
        }
    }
    std::mt19937 random(89031);
    std::uniform_real_distribution<float> unit(-1.f,1.f);
    for(int it=0;it<20000;++it) {
        const float q=unit(random), a=unit(random)*(it%2?182.f:2.f);
        auto u=expand(kInitialScale*q), v=expand(it%2?.5f*a:(1<<kInputBits)*a);
        double value=0;
        for(int t=0;t<kDigits;++t) {
            value*=kRadix;
            for(int j=0;j<=t;++j) value+=u[j]*v[t-j];
        }
        // The integer dot keeps just the first six anti-diagonals.
        value=std::ldexp(value,it%2?kLocalExponent:kFinalExponent);
        require(std::abs(value-double(q)*a)<(it%2?4e-11:6e-13),"projection dot scale");
    }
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
            const bool qr = m != n && k <= 512 && (k >= 32 || (h > 64 && k >= 2));
            require(plan.qrSeed == qr, "direct QR interval");
            require(input_plan::ProjectR(h,k,input_plan::Adaptive)==(h>k && k>512),
                    "adaptive triangular projection");
            require(!input_plan::ProjectR(h,k,input_plan::Legacy), "legacy right refresh");
            require(!input_plan::ProjectR(h,k,input_plan::Adaptive,input_plan::Graded),
                    "refresh dependent columns from A");
            require(plan.width >= k && plan.width <= h, "physical width");
            require(plan.micro == (qr && k <= 64 && h > 64), "micro range");
            require(plan.band == (qr && k >= 192), "band range");
            const int tile = plan.width >= 1024 ? 128 : 64;
            const int mp = paco::ProductExtent(h, plan.width);
            const int np = paco::ProductExtent(plan.width, plan.width);
            require(mp >= h && mp - h < tile && mp % tile == 0 && mp <= 8192, "product height");
            require(np >= plan.width && np - plan.width < tile && np % tile == 0 && np <= mp, "product width");
            const auto backend = PlanBasis(BasisProduct::Hybrid, k, plan.qrSeed);
            const bool custom = k >= 512 && k % 128 == 0 && !qr;
            require(backend == (custom ? BasisProduct::Hybrid : BasisProduct::Fp32),
                    "basis backend guard");
            const auto automatic = PlanBasis(BasisProduct::StructuredFp32, k, qr, true);
            require(automatic == (k >= 1024 || custom ? BasisProduct::StructuredFp32 : BasisProduct::Fp32),
                    "automatic structured backend");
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
    check_projection();
    check_sampling();
    using namespace input_plan;
    require(Choose(512, 4, .1f, 1.f).reason == Graded, "graded");
    require(Choose(1024, 0, .999f, 1.f).reason == Graded, "dependent");
    require(Choose(1024, 0, 1e-5f, 0.f).reason == Orthogonal, "orthogonal bound");
    require(Choose(1024, 0, .3f, 1.8f).cap == 2, "score bound");
    require(Choose(1024, 0, .3f, 1.81f).reason == Concentrated, "high score");
    require(HighBlock(6655, true) == 32 && HighBlock(6656, true) == 64, "high block boundary");
    require(HighBlock(8191, false) == 32 && HighBlock(8192, false) == 64, "legacy high block");
    require(Choose(7168, 0, .04f, 1.f).cap == 2, "nominal upper bound");
    require(Choose(7169, 0, .04f, 1.f).cap == 4, "large general cap");
    require(Choose(8191, 0, .04f, 1.f, 8192).steps == 2, "large well-spread rectangular");
    require(Choose(8192, 0, .04f, 1.f, 8192).steps == 2, "large well-spread square");
    require(Choose(8191, 1, .04f, 1.f, 8192).steps == 3, "one weak sample");
    require(Choose(8191, 0, .075f, 1.f, 8192).cap == 2, "cosine boundary");
    require(Choose(8191, 0, .04f, 1.46f, 8192).cap == 2, "score boundary");
    require(Choose(8192, 0, .1f, 1.f).cap == 4, "largest cap");
    require(Choose(4096, 0, .1f, 4.f, 4096).steps == 3, "moderately concentrated square");
    require(Choose(4096, 0, .1f, 6.f, 4096).steps == 2, "concentration boundary");
    require(Choose(4096, 0, .1f, 4.f, 8192).steps == 2, "rectangular schedule");
    require(Choose(8192, 0, .1f, 7.f, 8192).steps == 2, "concentrated large square");
    require(Choose(8192, 0, .1f, 4.f, 8192).steps == 3, "moderately concentrated large square");
    require(Choose(8192, 4, .1f, 7.f, 8192).steps == 3, "graded priority");
    require(DirectAfterQr(512,512,-1,-1,Orthogonal), "QR-only orthogonal square");
    require(!DirectAfterQr(511,511,-1,-1,Orthogonal), "below probe threshold");
    require(DirectAfterQr(1024,513,-1,-1,Orthogonal), "tall orthogonal triangular solve");
    require(!DirectAfterQr(1024,512,-1,-1,Orthogonal), "direct QR requires refresh");
    require(!DirectAfterQr(1024,1024,1,-1,Orthogonal), "manual projection");
    require(!DirectAfterQr(1024,1024,-1,0,Orthogonal), "manual seed");
    require(!DirectAfterQr(1024,1024,-1,-1,Graded), "dependent sample");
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
