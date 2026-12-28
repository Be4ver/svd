#pragma once

namespace triangular {
enum class BasisProduct { Fp32, Rot128, StructuredFp32, Hybrid };

constexpr const char* BasisName(BasisProduct mode) {
    return mode==BasisProduct::Hybrid?"hybrid":
           mode==BasisProduct::Rot128?"rot128":
           mode==BasisProduct::StructuredFp32?"structured-fp32":"fp32";
}

// A mixed early projection can be corrected in a subsequent iteration.
// Keep the final Gram (or the sole projection) in structured FP32.
constexpr BasisProduct BasisAt(BasisProduct mode,int index,int steps) {
    if(mode!=BasisProduct::Hybrid) return mode;
    return index+1==steps ? BasisProduct::StructuredFp32:BasisProduct::Rot128;
}

// Explicit mixed products require complete panels. A direct QR seed bypasses all W products
// under the rectangular policy. Only the normal Jacobi seed consumes R0.
constexpr BasisProduct PlanBasis(BasisProduct request,int k,bool qrSeed,bool automatic=false) {
    // The automatic FP32 route can pack a final partial 128-panel. A
    // manually requested digit product keeps its original alignment rule.
    if(automatic && !qrSeed && k>=1024 && request==BasisProduct::StructuredFp32)
        return request;
    return !qrSeed && k>=512 && k%128==0 ? request:BasisProduct::Fp32;
}

// Keep rot128's original contraction group. The two orders of accumulation
// can change the subsequent number of Jacobi sweeps even on the same input.
constexpr int BasisDigits(int n) {
    return n%256 || n<1024 || (n>=1536 && n<=2048) ? 128:64;
}
} // namespace triangular
