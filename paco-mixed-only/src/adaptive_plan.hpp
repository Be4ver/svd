#pragma once

#include "basis_policy.hpp"
#include "input_contract.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>

namespace triangular {
// Sample columns of the taller orientation. The normalized dot products
// are invariant under uniform rescaling. They do not estimate cond(R).
struct AdaptivePlan {
    const char* reason="standard";
    double score=-1, maxCos=-1;
    int small=0, cap=1, steps=1;
    BasisProduct product=BasisProduct::Fp32;
};

inline AdaptivePlan SelectAdaptive(const float* x,int h,int k,bool wide) {
    constexpr int samples=16;
    int col[samples];
    for(int j=0;j<samples;++j) col[j]=(2*j+1)*k/(2*samples);
    double gram[samples][samples]={};
    for(int i=0;i<h;++i) {
        double v[samples];
        for(int j=0;j<samples;++j)
            v[j]=wide?x[std::size_t(col[j])*h+i]:x[std::size_t(i)*k+col[j]];
        for(int j=0;j<samples;++j)
            for(int l=j;l<samples;++l) gram[j][l]+=v[j]*v[l];
    }
    AdaptivePlan p;
    double largest=0, squares=0, maxSquare=0;
    int pairs=0;
    for(int j=0;j<samples;++j) largest=std::max(largest,gram[j][j]);
    for(int j=0;j<samples;++j) {
        // 2^-10 in norm (2^-20 in squared norm), including exact zeros.
        if(gram[j][j]<=largest*0x1p-20) ++p.small;
        for(int l=j+1;l<samples;++l) {
            const double den=gram[j][j]*gram[l][l];
            if(den<=0) continue;
            const double rho2=gram[j][l]*gram[j][l]/den;
            squares+=rho2;
            maxSquare=std::max(maxSquare,rho2);
            ++pairs;
        }
    }
    p.score=pairs?k*squares/pairs:0;
    p.maxCos=std::sqrt(maxSquare);
    p.product=k>=1024 ? BasisProduct::StructuredFp32:BasisProduct::Fp32;
    const auto choice=input_plan::Choose(k,p.small,float(p.maxCos),float(p.score),h);
    p.reason=input_plan::Name(choice.reason);
    p.cap=choice.cap;
    p.steps=choice.steps;
    return p;
}
} // namespace triangular
