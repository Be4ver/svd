#pragma once

#include "../batched_basis.hpp"
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace batched_gesvdj {

inline void TransposeBatch(std::vector<float>& input, int rows, int cols)
{
    if (rows < 1 || rows > 32 || cols < 1 || cols > 32 || input.size() % (rows * cols))
        throw std::invalid_argument("invalid batch transpose layout");
    if (cols == 1 || rows == 1) return;
    const int batch = int(input.size() / (rows*cols));
    svd_batch::ForPanels(batch, 1, input.size(), [&](int b) {
        float tile[32 * 32];
        const size_t first = size_t(b)*rows*cols;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j)
                tile[j*rows+i] = input[first+i*cols+j];
        std::copy_n(tile, rows*cols, input.data()+first);
    });
}

struct HostSvdRows {
    std::vector<float> sigma;
    std::vector<float> vt;
    std::vector<int32_t> qOrder;
};

// For a single column the transposed solve gives its normalized direction.
// Extend it to an orthogonal row transform with a signed Householder
// reflector. The denominator is at least one, even for a nearly axial input.
inline void ExtendColumn(const float* u, float sigma, int m, float* q)
{
    if (sigma == 0) {
        std::fill_n(q, m*m, 0.f);
        for (int i=0; i<m; ++i) q[i*m+i] = 1.f;
        return;
    }
    double norm = 0.;
    for (int j=0; j<m; ++j) norm += double(u[j])*u[j];
    if (!(norm>0 && std::isfinite(norm))) throw std::runtime_error("invalid column direction");
    const double inv = 1.0/std::sqrt(norm);
    for (int j=0; j<m; ++j) q[j] = float(u[j]*inv);
    const float sign = q[0]<0 ? -1.f : 1.f;
    const float scale = 1.f/(1.f + std::abs(q[0]));
    for (int i=1; i<m; ++i) {
        q[i*m] = -sign*q[i];
        const float factor = q[i]*scale;
        for (int j=1; j<m; ++j) q[i*m+j] = float(i==j) - factor*q[j];
    }
}

// The short-side solve returns k normalized rows of length m. Keep these
// rows in device order. Reduce their transpose with signed reflectors and
// apply the reflectors only to the m-k missing coordinate vectors. This
// preserves Q_order and the signs of both factors, also for repeated values.
inline void ExtendRows(float* u, const float* sigma, int m, int k, float* q)
{
    if (k == 1) return ExtendColumn(u, sigma[0], m, q);
    const auto extremes = std::minmax_element(sigma, sigma+k);
    const double floor = double(*extremes.second) * 1e-9;
    if (*extremes.first <= floor)
        svd_batch::CompleteBasis(u, m, 1, k, m, sigma, nullptr, floor);
    std::copy_n(u, k*m, q);
    float tau[32];
    for (int i=0; i<k; ++i) {
        float* v = u+i*m;
        float norm2 = 0;
        for (int j=i; j<m; ++j) norm2 += v[j]*v[j];
        if (!(norm2 > 0 && std::isfinite(norm2)))
            throw std::runtime_error("invalid thin left factor");
        const float beta = -std::copysign(std::sqrt(norm2), v[i]);
        tau[i] = 1.f - v[i]/beta;
        const float scale = 1.f/(v[i]-beta);
        for (int j=i+1; j<m; ++j) v[j] *= scale;
        for (int r=i+1; r<k; ++r) {
            float* x = u+r*m;
            float t = x[i];
            for (int j=i+1; j<m; ++j) t += v[j]*x[j];
            t *= tau[i];
            for (int j=i+1; j<m; ++j) x[j] -= t*v[j];
        }
    }
    for (int r=k; r<m; ++r) {
        float* x = q+r*m;
        std::fill(x+k, x+m, 0.f);
        x[r] = 1.f;
        for (int i=k-1; i>=0; --i) {
            const float* v = u+i*m;
            float t = 0;
            for (int j=i+1; j<m; ++j) t += v[j]*x[j];
            x[i] = -t*tau[i];
            for (int j=i+1; j<m; ++j) x[j] += x[i]*v[j];
        }
    }
}

// Work on four independent matrices per SIMD vector. The reduction
// order within each matrix is the scalar Householder order. A deficient
// thin factor takes the checked scalar completion path for all four lanes.
#if defined(__aarch64__) && defined(__ARM_NEON)
inline void ExtendFour(float* data,const float* sigma,int m,int k,float* out)
{
    bool weak=false;
    for(int lane=0;lane<4;++lane) {
        const auto e=std::minmax_element(sigma+lane*k,sigma+(lane+1)*k);
        weak|=double(*e.first)<=double(*e.second)*1e-9;
    }
    if(weak || k==1) {
        for(int i=0;i<4;++i) ExtendRows(data+i*k*m,sigma+i*k,m,k,out+i*m*m);
        return;
    }
    using Lane=float32x4_t;
    Lane panel[32][32],tau[32];
    const int size=m*k;
    for(int i=0;i<4;++i) std::copy_n(data+i*size,size,out+i*m*m);
    for(int i=0;i<k;++i) for(int j=0;j<m;++j) {
        const float* a=data+i*m+j;
        panel[i][j]=Lane{a[0],a[size],a[2*size],a[3*size]};
    }
    const auto zero=vdupq_n_f32(0.f),one=vdupq_n_f32(1.f);
    for(int i=0;i<k;++i) {
        Lane* v=panel[i];
        // The prefix was eliminated by the preceding reflectors.
        Lane norm2=zero;
        for(int j=i;j<m;++j) norm2=vfmaq_f32(norm2,v[j],v[j]);
        if(!(vminvq_f32(norm2)>0.f && std::isfinite(vmaxvq_f32(norm2))))
            throw std::runtime_error("invalid thin left factor");
        const auto length=vsqrtq_f32(norm2);
        const auto beta=vbslq_f32(vcltq_f32(v[i],zero),length,vnegq_f32(length));
        tau[i]=one-v[i]/beta;
        const Lane scale=one/(v[i]-beta);
        for(int j=i+1;j<m;++j) v[j]*=scale;
        for(int r=i+1;r<k;++r) {
            Lane* x=panel[r];
            Lane t=x[i];
            for(int j=i+1;j<m;++j) t=vfmaq_f32(t,v[j],x[j]);
            t*=tau[i];
            for(int j=i+1;j<m;++j) x[j]=vfmsq_f32(x[j],t,v[j]);
        }
    }
    for(int r=k;r<m;++r) {
        Lane x[32];
        for(int j=k;j<m;++j) x[j]=zero;
        x[r]=one;
        for(int i=k-1;i>=0;--i) {
            const auto* v=panel[i];
            Lane t=zero;
            for(int j=i+1;j<m;++j) t=vfmaq_f32(t,v[j],x[j]);
            x[i]=-t*tau[i];
            for(int j=i+1;j<m;++j) x[j]=vfmaq_f32(x[j],x[i],v[j]);
        }
        for(int j=0;j<m;++j) {
            float* dst=out+r*m+j;
            dst[0]=x[j][0]; dst[m*m]=x[j][1];
            dst[2*m*m]=x[j][2]; dst[3*m*m]=x[j][3];
        }
    }
}
#endif

inline void ExtendBatch(float* u, const float* s, int batch, int m, int k, float* q)
{
    const int64_t work = int64_t(batch)*m*m*k;
    const int64_t cost = std::min(work,int64_t(batch)*4096);
#if defined(__aarch64__) && defined(__ARM_NEON)
    if(k>1 && batch>=4) {
        const int groups=batch/4;
        svd_batch::ForPanels(groups,1,cost,[&](int group) {
            const size_t b=size_t(group)*4;
            ExtendFour(u+b*k*m,s+b*k,m,k,q+b*m*m);
        });
        for(size_t b=size_t(groups)*4;b<size_t(batch);++b)
            ExtendRows(u+b*k*m,s+b*k,m,k,q+b*m*m);
        return;
    }
#endif
    svd_batch::ForPanels(batch,1,cost,[&](int i) {
        const size_t b=i;
        ExtendRows(u+b*k*m,s+b*k,m,k,q+b*m*m);
    });
}

// Device output is matrix-major and unsorted: one norm and normalized B row
// for each Jacobi row. Compact to the public rank on host. When sorting is
// disabled, tall matrices still need rank-row selection; selected rows retain
// their original Jacobi row order instead of being value-sorted.
inline HostSvdRows PostprocessSvdRows(const std::vector<float>& rawSigma,
    const std::vector<float>& rawVt, int rows, int cols, int batch, bool sort,
    bool valuesOnly=false)
{
    if(rows<1 || cols<1 || rows>32 || cols>32 || batch<1)
        throw std::invalid_argument("expected 1..32 rows and columns and a positive batch");
    const size_t expectedSigma=static_cast<size_t>(batch)*rows;
    const size_t expectedVt=valuesOnly?0:expectedSigma*cols;
    if(rawSigma.size()!=expectedSigma || rawVt.size()!=expectedVt)
        throw std::invalid_argument("raw sigma/Vt size does not match [batch,rows,(cols)]");
    if(!std::all_of(rawSigma.begin(),rawSigma.end(),[](float x){return x>=0 && std::isfinite(x);}) ||
       !std::all_of(rawVt.begin(),rawVt.end(),[](float x){return std::isfinite(x);}))
        throw std::invalid_argument("raw sigma/Vt contains nonfinite values");

    const int rank=std::min(rows,cols);
    HostSvdRows result;
    result.sigma.resize(static_cast<size_t>(batch)*rank);
    if(!valuesOnly) {
        result.vt.resize(static_cast<size_t>(batch)*rank*cols);
        result.qOrder.resize(static_cast<size_t>(batch)*rank);
    }
    const int64_t work=int64_t(batch)*rows*(valuesOnly?4:cols+4);
    svd_batch::ForPanels(batch,1,work,[&](int m) {
        int selected[32];
        std::iota(selected,selected+rows,0);
        const auto greater=[&](int a,int b) {
            const float va=rawSigma[static_cast<size_t>(m)*rows+a];
            const float vb=rawSigma[static_cast<size_t>(m)*rows+b];
            return va>vb || (va==vb && a<b);
        };
        if(sort) {
            // The original index breaks ties, so no stable-sort scratch is needed.
            std::sort(selected,selected+rows,greater);
        } else if(rank<rows) {
            std::nth_element(selected,selected+rank,selected+rows,greater);
            std::sort(selected,selected+rank);
        }
        for(int k=0;k<rank;++k) {
            const int source=selected[k];
            const size_t out=static_cast<size_t>(m)*rank+k;
            const size_t in=static_cast<size_t>(m)*rows+source;
            result.sigma[out]=rawSigma[in];
            if(valuesOnly) continue;
            result.qOrder[out]=source;
            std::copy_n(rawVt.begin()+in*cols,cols,result.vt.begin()+out*cols);
        }
        if(!valuesOnly) {
            const size_t start=static_cast<size_t>(m)*rank;
            // The absolute pivot floor can dominate the relative tolerance
            // for pairs of extremely small rows. Restore orthogonality in
            // that subspace without truncating any positive singular value.
            const float* s = result.sigma.data() + start;
            const auto extremes = std::minmax_element(s, s + rank);
            const double floor = *extremes.second * 1e-9;
            if (*extremes.first <= floor)
                svd_batch::CompleteBasis(result.vt.data()+start*cols, cols, 1, rank, cols, s, nullptr, floor);
        }
    });
    return result;
}

} // namespace batched_gesvdj
