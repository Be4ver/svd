#include <cassert>
#include <cmath>
#include "precision_tolerance.hpp"

int main() {
    using blocked_jacobi::PrecisionToleranceOptions;

    PrecisionToleranceOptions explicitTolerance;
    explicitTolerance.Parse("--precision", "fp16");
    explicitTolerance.Parse("--fp16-tol", "0.001");
    explicitTolerance.Parse("--tol", "0.0002");
    assert(std::abs(explicitTolerance.EffectiveTolerance() - 0.0002f) < 1e-9f);

    PrecisionToleranceOptions fp16Default;
    fp16Default.Parse("--precision", "fp16");
    fp16Default.Parse("--fp16-tol", "0.002");
    assert(std::abs(fp16Default.EffectiveTolerance() - 0.002f) < 1e-9f);

    PrecisionToleranceOptions fp32Default;
    fp32Default.Parse("--precision", "fp32");
    assert(std::abs(fp32Default.EffectiveTolerance() - 1.1920929e-7f) < 1e-12f);
}
