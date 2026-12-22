#pragma once
#include <cstddef>

namespace triangular {
// Read only contiguous rows of the matrix in its original layout. Use
// independent accumulators so the host can vectorize the dot products.
inline double SeedDot(const float* a,const float* b,int n) {
    double sums[4]={};
    int j=0;
    for(;j+4<=n;j+=4)
        for(int i=0;i<4;++i) sums[i]+=double(a[j+i])*b[j+i];
    for(;j<n;++j) sums[0]+=double(a[j])*b[j];
    return (sums[0]+sums[1])+(sums[2]+sums[3]);
}

inline double SeedCorrelation(const float* a,int h,int k,bool wide) {
    constexpr int count=16;
    const int m=wide?k:h,n=wide?h:k;
    const float* rows[count];
    double norms[count];
    double sum=0;
    int pairs=0;
    for(int i=0;i<count;++i) {
        rows[i]=a+std::size_t((2*i+1)*m/(2*count))*n;
        norms[i]=SeedDot(rows[i],rows[i],n);
        for(int j=0;j<i;++j) {
            const double denom=norms[i]*norms[j];
            if(denom>0) {
                const double dot=SeedDot(rows[i],rows[j],n);
                sum+=dot*dot/denom;
                ++pairs;
            }
        }
    }
    return pairs?k*sum/pairs:0.;
}

// Heuristic for the default FP32 projection schedule. For tall A with
// orthonormal columns in random orientation the baseline row correlation
// score is about 1 - k/h. This is not an estimate of the condition number.
inline int SeedSweeps(const float* a,int h,int k,bool wide,double& score) {
    if(k<2048 || h>2*k) return 0; // Too little margin for an input probe.
    score=SeedCorrelation(a,h,k,wide);
    const double offset=wide?0.:1.-double(k)/h;
    const double excess=score-offset;
    if(excess<0.10*(1.+offset) || excess>1.15) return 0;
    return k>=4096?2:1;
}
} // namespace triangular
