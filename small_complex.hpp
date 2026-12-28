#pragma once

#include "batched_basis.hpp"
#include "svd_input.hpp"
#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace bcj {

using Complex = std::complex<float>;

#if defined(__aarch64__) && defined(__ARM_NEON)
inline void StoreComplexRows(int m,int n,const float* norms,const int* order,
                             const float* re,const float* im,int stride,Complex* u,Complex* vh) {
    const bool tall=m>n;
    const int k=std::min(m,n), start=(std::max(m,n)+7)/8*8;
    auto peak=vdupq_n_u32(0);
    const auto check=[&](float32x4_t x) {
        peak=vmaxq_u32(peak,vreinterpretq_u32_f32(vabsq_f32(x)));
    };
    const auto read=[&](int pos) {
        if(!std::isfinite(re[pos]) || !std::isfinite(im[pos]))
            throw std::runtime_error("nonfinite singular vector");
        return Complex(re[pos],im[pos]);
    };
    if(vh) for(int i=0;i<k;++i) {
        const int r=order[i];
        if(!tall && !norms[r]) continue;
        const int pos=r*stride+(tall?start:0);
        int j=0;
        for(;j+4<=n;j+=4) {
            const float32x4x2_t x={vld1q_f32(re+pos+j),vld1q_f32(im+pos+j)};
            check(x.val[0]); check(x.val[1]);
            vst2q_f32(reinterpret_cast<float*>(vh+i*n+j),x);
        }
        for(;j<n;++j) vh[i*n+j]=read(pos+j);
    }
    if(u) {
        int i=0;
        // Transpose four sorted rows at a time. Use the scalar path if a
        // zero column in this group still requires basis completion.
        for(;i+4<=k;i+=4) {
            int off[4];
            bool zero=false;
            for(int l=0;l<4;++l) {
                const int r=order[i+l];
                zero|=norms[r]==0;
                off[l]=r*stride+(tall?0:start);
            }
            if(tall && zero) break;
            int j=0;
            for(;j+4<=m;j+=4) {
                float32x4x2_t y[4];
                for(int q=0;q<2;++q) {
                    const float* x=(q?im:re)+j;
                    auto ab=vtrnq_f32(vld1q_f32(x+off[0]),vld1q_f32(x+off[1]));
                    auto cd=vtrnq_f32(vld1q_f32(x+off[2]),vld1q_f32(x+off[3]));
                    for(int l=0;l<2;++l) {
                        y[l].val[q]=vcombine_f32(vget_low_f32(ab.val[l]),vget_low_f32(cd.val[l]));
                        y[l+2].val[q]=vcombine_f32(vget_high_f32(ab.val[l]),vget_high_f32(cd.val[l]));
                    }
                }
                for(int l=0;l<4;++l) {
                    check(y[l].val[0]); check(y[l].val[1]);
                    y[l].val[1]=vnegq_f32(y[l].val[1]);
                    vst2q_f32(reinterpret_cast<float*>(u+(j+l)*k+i),y[l]);
                }
            }
            for(;j<m;++j) for(int l=0;l<4;++l) u[j*k+i+l]=std::conj(read(off[l]+j));
        }
        for(;i<k;++i) {
            const int r=order[i];
            if(tall && !norms[r]) continue;
            for(int j=0;j<m;++j) u[j*k+i]=std::conj(read(r*stride+(tall?0:start)+j));
        }
    }
    if(vmaxvq_u32(peak)>=svd_input::kInfinity) throw std::runtime_error("nonfinite singular vector");
}
#endif

// Each row of the two device planes contains [normalized B, padding, H].
// B = H X, where X is A/scale for m <= n and A^H/scale for m > n.
template<class T>
inline void FinishRows(int m, int n, const float* norms, const float* real,
                         const float* imag, int stride, double scale, bool sort,
                         float* sigma, T* u, T* vh, float pivotFloor,
                         float weakRelative = 0.f)
{
    const int k = std::min(m, n), length = std::max(m, n);
    if (k < 1 || k>32 || length > 8192 || !std::isfinite(scale) || scale < 0)
        throw std::invalid_argument("invalid matrix dimensions or scale");
    int order[32];
    bool hasWeak = false;
    const float cutoff = weakRelative > 0.f
        ? std::max(pivotFloor, *std::max_element(norms, norms + k) * weakRelative)
        : pivotFloor;
    for (int i = 0; i < k; ++i) {
        if (!std::isfinite(norms[i]) || norms[i] < 0)
            throw std::runtime_error("invalid Jacobi row norm");
        hasWeak |= norms[i] <= cutoff;
        order[i] = i;
    }
    if (sort) {
        std::sort(order, order + k, [norms](int a, int b) {
            return norms[a] > norms[b] || (norms[a] == norms[b] && a < b);
        });
    }
    const bool tall = m > n;
    const int hOffset = (length + 7) / 8 * 8;
    for (int i = 0; i < k; ++i) {
        const int row = order[i];
        const double s = norms[row] * scale;
        if (s > std::numeric_limits<float>::max())
            throw std::overflow_error("singular value exceeds FP32 range");
        sigma[i] = static_cast<float>(s);
        if (!vh && !u) continue;
#if defined(__aarch64__) && defined(__ARM_NEON)
        if constexpr(std::is_same_v<T,Complex>) continue;
#endif

        const auto read = [&](int col) {
            const int pos = row * stride + col;
            if (!std::isfinite(real[pos]) || (imag && !std::isfinite(imag[pos])))
                throw std::runtime_error("nonfinite singular vector");
            if constexpr(std::is_same_v<T,float>) return real[pos];
            else return Complex(real[pos], imag[pos]);
        };
        const int right = tall ? hOffset : 0;
        if (vh && (tall || norms[row] > 0))
            for (int j = 0; j < n; ++j) vh[i * n + j] = read(right + j);
        const int left = tall ? 0 : hOffset;
        if (u && (!tall || norms[row] > 0))
            for (int j = 0; j < m; ++j) {
                if constexpr(std::is_same_v<T,float>) u[j * k + i] = read(left + j);
                else u[j * k + i] = std::conj(read(left + j));
            }
    }
#if defined(__aarch64__) && defined(__ARM_NEON)
    if constexpr(std::is_same_v<T,Complex>)
        if(vh || u) StoreComplexRows(m,n,norms,order,real,imag,stride,u,vh);
#endif
    if (hasWeak && (tall ? u != nullptr : vh != nullptr))
        svd_batch::CompleteBasis(tall ? u : vh, tall ? 1 : n, tall ? k : 1,
                                 k, length, norms, order, cutoff);
}

inline void FinishMatrix(int m, int n, const float* norms, const float* real,
                         const float* imag, int stride, double scale, bool sort,
                         float* sigma, Complex* u, Complex* vh, float pivotFloor,
                         float weakRelative = 0.f) {
    FinishRows(m,n,norms,real,imag,stride,scale,sort,sigma,u,vh,pivotFloor,weakRelative);
}

// These crossovers include the cost of the extra round-robin copies.
// Reserve space for both factors even for values-only calls. Changing
// the output mode must not change the rotation order or convergence.
inline bool UseRing(int h,int k,bool complex) {
    const int stride=(h+7)/8*8+(k+7)/8*8;
    const int rows=(k+1)/2*2;
    if(k<2 || k>32 || stride>2040 || rows*stride*(complex?2:1)>20*1024) return false;
    if(h<=32) return complex || (k>=10 && ((h>16 && k<=14) || (h>24 && k<=18)));
    if(complex)
        return k>10 && h<=(k<=13?104:k<=16?184:k<=20?128:96);
    return k>11 && h<=(k<=13?96:k<=15?120:k<=17?192:k<=23?256:384);
}

inline bool Narrow(int h,int k,bool complex) {
    const int stride=(h+7)/8*8+(k+7)/8*8;
    if(k<2 || k>32 || k*stride*(complex?2:1)>33*1024) return false;
    // A compensated solve pads to the next multiple of eight. When only
    // the long side crosses that boundary a resident k-row solve wins.
    if(h<=32) return !complex && (k<=5 || (h>8 && k<=8) || (h>16 && k<=9) ||
                                    UseRing(h,k,false));
    return !complex || k<=14 || UseRing(h,k,true);
}
} // namespace bcj
