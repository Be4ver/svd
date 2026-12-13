#pragma once
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace blocked_jacobi {
struct PrecisionToleranceOptions {
    std::string precision = "fp32";
    float tolerance = std::numeric_limits<float>::epsilon();
    float fp16Tolerance = 1e-3f;
    bool toleranceSpecified = false;

    void Parse(const std::string& flag, const char* value) {
        if (flag == "--precision") precision = value;
        else if (flag == "--tol") {
            tolerance = ParseFloat(value, "invalid tol");
            toleranceSpecified = true;
        } else if (flag == "--fp16-tol") {
            fp16Tolerance = ParseFloat(value, "invalid fp16 tol");
        } else throw std::runtime_error("unsupported tolerance option " + flag);
    }

    float EffectiveTolerance() const {
        return precision == "fp16" && !toleranceSpecified ? fp16Tolerance : tolerance;
    }

private:
    static float ParseFloat(const char* value, const char* error) {
        size_t used = 0;
        const float result = std::stof(value, &used);
        if (value[used]) throw std::runtime_error(error);
        return result;
    }
};
}
