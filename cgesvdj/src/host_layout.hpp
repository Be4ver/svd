#pragma once
#include "../../svd_input.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace cgesvdj::layout {
using Complex = std::complex<float>;

// Each worker owns a contiguous range of columns or output rows.
// One caller thread suffices for small inputs. No ACL calls on helpers.
template<class Range>
inline void ForRanges(int count, size_t elements, Range run) {
    const int workers = std::min({count, 8, int(std::thread::hardware_concurrency()),
                                  int(elements / (256 * 1024))});
    if (workers < 2) {
        run(0, count);
        return;
    }
    std::array<std::future<void>, 7> jobs;
    for (int i = 1; i < workers; ++i)
        jobs[i - 1] = std::async(std::launch::async, run, count*i/workers, count*(i+1)/workers);
    run(0, count/workers);
    for (int i = 1; i < workers; ++i) jobs[i - 1].get();
}

#if defined(__aarch64__) && defined(__ARM_NEON)
// Tall matrices need a 4x4 transpose. Wide rows are already contiguous.
inline void PackNeon(const Complex* input,int m,int n,int hp,int kp,
                     float* packed,int begin,int end) {
    const int h=std::max(m,n);
    const int plane=hp*kp;
    const auto* raw=reinterpret_cast<const float*>(input);
    if(m<n) {
        for(int col=begin;col<end;++col) {
            int j=0;
            for(;j+4<=h;j+=4) {
                const auto p=vld2q_f32(raw+2*(col*h+j));
                const auto r=p.val[0],i=vnegq_f32(p.val[1]);
                vst1q_f32(packed+col*hp+j,r);
                vst1q_f32(packed+plane+col*hp+j,i);
            }
            for(;j<h;++j) {
                const auto z=input[col*h+j];
                const float r=z.real(),i=-z.imag();
                packed[col*hp+j]=r; packed[plane+col*hp+j]=i;
            }
        }
        return;
    }
    for(int first=0;first<h;first+=16) {
        const int last=std::min(first+16,h);
        int col=begin;
        for(;col+4<=end;col+=4) {
            int j=first;
            for(;j+4<=last;j+=4) {
                float32x4_t re[4],im[4];
                for(int l=0;l<4;++l) {
                    const auto z=vld2q_f32(raw+2*((j+l)*n+col));
                    re[l]=z.val[0]; im[l]=z.val[1];
                }
                const auto r=svd_input::Transpose4(re[0],re[1],re[2],re[3]);
                const auto i=svd_input::Transpose4(im[0],im[1],im[2],im[3]);
                for(int l=0;l<4;++l) {
                    vst1q_f32(packed+(col+l)*hp+j,r.val[l]);
                    vst1q_f32(packed+plane+(col+l)*hp+j,i.val[l]);
                }
            }
            for(;j<last;++j) for(int l=col;l<col+4;++l) {
                const auto z=input[j*n+l];
                const float re=z.real(),im=z.imag();
                packed[l*hp+j]=re; packed[plane+l*hp+j]=im;
            }
        }
        for(;col<end;++col) {
            for(int j=first;j<last;++j) {
                const auto z=input[j*n+col];
                const float re=z.real(),im=z.imag();
                packed[col*hp+j]=re; packed[plane+col*hp+j]=im;
            }
        }
    }
}
#endif

// A or A^H. Initialize just the padding in the shared column-major layout.
// Pure layout conversion, including the A^H sign. Peak, finite check,
// column energies, device scaling and refresh gates belong to the AIVs.
inline void Pack(const Complex* input,int m,int n,int hp,int kp,float* packed) {
    const int h = std::max(m, n), k = std::min(m, n);
    const size_t plane = size_t(hp)*kp;
    for(size_t off : {size_t(0),plane}) {
        if(hp>h) {
            for(int j=0;j<k;++j) std::fill_n(packed+off+size_t(j)*hp+h,hp-h,0.f);
        }
        if(kp>k) {
            std::fill_n(packed+off+size_t(k)*hp,size_t(kp-k)*hp,0.f);
        }
    }
    ForRanges(k, size_t(m)*n, [&](int begin, int end) {
#if defined(__aarch64__) && defined(__ARM_NEON)
        PackNeon(input,m,n,hp,kp,packed,begin,end);
        return;
#endif
        for (int first = 0; first < h; first += 16) {
            const int last = std::min(first + 16, h);
            for (int col = begin; col < end; ++col) {
                for (int row = first; row < last; ++row) {
                    const Complex x = m < n ? std::conj(input[size_t(col)*n + row])
                                            : input[size_t(row)*n + col];
                    const float re = float(x.real()), im = float(x.imag());
                    const size_t dst = size_t(col)*hp + row;
                    packed[dst] = re;
                    packed[dst + plane] = im;
                }
            }
        }
    });
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline void UnpackNeon(const float* src,size_t plane,int stride,int begin,int end,
                       int cols,Complex* out) {
    auto* dst=reinterpret_cast<float*>(out);
    for(int first=begin;first<end;first+=16) {
        const int last=std::min(first+16,end);
        int col=0;
        for(;col+4<=cols;col+=4) {
            int j=first;
            for(;j+4<=last;j+=4) {
                const auto gather=[&](const float* x) {
                    return svd_input::Transpose4(vld1q_f32(x),vld1q_f32(x+stride),
                        vld1q_f32(x+2*stride),vld1q_f32(x+3*stride));
                };
                const auto* p=src+col*stride+j;
                const auto r=gather(p),i=gather(p+plane);
                for(int l=0;l<4;++l) {
                    float32x4x2_t x;
                    x.val[0]=r.val[l]; x.val[1]=i.val[l];
                    vst2q_f32(dst+2*((j+l)*cols+col),x);
                }
            }
            for(;j<last;++j) for(int l=col;l<col+4;++l) {
                const int at=l*stride+j;
                out[j*cols+l]={src[at],src[plane+at]};
            }
        }
        for(;col<cols;++col) for(int j=first;j<last;++j) {
            const int at=col*stride+j;
            out[j*cols+col]={src[at],src[plane+at]};
        }
    }
}
#endif

// Device columns are contiguous. U needs a transpose, Vh just a conjugation.
inline void Unpack(const float* src, size_t plane, int stride, int rows, int cols,
                   bool adjoint, Complex* out) {
    ForRanges(rows, size_t(rows)*cols, [&](int begin, int end) {
        if (adjoint) {
            for (int row = begin; row < end; ++row) {
                int col = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                auto* dst = reinterpret_cast<float*>(out + size_t(row) * cols);
                const float* sr = src + size_t(row) * stride;
                const float* si = sr + plane;
                for (; col + 4 <= cols; col += 4) {
                    float32x4x2_t x;
                    x.val[0] = vld1q_f32(sr + col);
                    x.val[1] = vnegq_f32(vld1q_f32(si + col));
                    vst2q_f32(dst + 2 * col, x);
                }
#endif
                for (; col < cols; ++col) {
                    const size_t at = size_t(row)*stride + col;
                    out[size_t(row)*cols + col] = {src[at], -src[plane + at]};
                }
            }
        } else {
#if defined(__aarch64__) && defined(__ARM_NEON)
            UnpackNeon(src,plane,stride,begin,end,cols,out);
#else
            for (int first = begin; first < end; first += 16) {
                const int last = std::min(first + 16, end);
                for (int col = 0; col < cols; ++col)
                    for (int row = first; row < last; ++row) {
                        const size_t at = size_t(col)*stride + row;
                        out[size_t(row)*cols + col] = {src[at], src[plane + at]};
                    }
            }
#endif
        }
    });
}
} // namespace cgesvdj::layout
