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

// Each worker owns a contiguous range of columns for packing, or rows
// for output. Column norms accumulate in FP64.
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

inline double CheckAndMax(const std::vector<Complex>& raw) {
    std::array<uint32_t,8> peaks{};
    ForRanges(8,raw.size(),[&](int start,int end) {
        const size_t first=raw.size()*start/8;
        const size_t count=raw.size()*end/8-first;
        if(count) peaks[start]=svd_input::PeakBits(
            reinterpret_cast<const float*>(raw.data()+first),2*count);
    });
    const uint32_t bits=*std::max_element(peaks.begin(),peaks.end());
    if(bits>=svd_input::kInfinity) throw std::runtime_error("nonfinite input");
    return svd_input::Magnitude(bits);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
inline float64x2_t Squares(float32x2_t r,float32x2_t i) {
    const auto x=vcvt_f64_f32(r),y=vcvt_f64_f32(i);
    return vaddq_f64(vmulq_f64(x,x),vmulq_f64(y,y));
}

// Accumulate independent column norms in FP64 while deinterleaving.
// Tall matrices need a 4x4 transpose. Wide rows are already contiguous.
inline void PackNeon(const Complex* input,int m,int n,int hp,int kp,float inv,
                     float* packed,double* squares,int begin,int end) {
    const int h=std::max(m,n);
    const int plane=hp*kp;
    const auto* raw=reinterpret_cast<const float*>(input);
    if(m<n) {
        for(int col=begin;col<end;++col) {
            auto low=vdupq_n_f64(0.),high=low;
            int j=0;
            for(;j+4<=h;j+=4) {
                const auto p=vld2q_f32(raw+2*(col*h+j));
                const auto r=vmulq_n_f32(p.val[0],inv),i=vmulq_n_f32(p.val[1],-inv);
                vst1q_f32(packed+col*hp+j,r);
                vst1q_f32(packed+plane+col*hp+j,i);
                low=vaddq_f64(low,Squares(vget_low_f32(r),vget_low_f32(i)));
                high=vaddq_f64(high,Squares(vget_high_f32(r),vget_high_f32(i)));
            }
            double norm=vaddvq_f64(vaddq_f64(low,high));
            for(;j<h;++j) {
                const auto z=input[col*h+j];
                const float r=z.real()*inv,i=-z.imag()*inv;
                packed[col*hp+j]=r; packed[plane+col*hp+j]=i;
                norm+=double(r)*r+double(i)*i;
            }
            squares[col]=norm;
        }
        return;
    }
    for(int first=0;first<h;first+=16) {
        const int last=std::min(first+16,h);
        int col=begin;
        for(;col+4<=end;col+=4) {
            auto low=first?vld1q_f64(squares+col):vdupq_n_f64(0.);
            auto high=first?vld1q_f64(squares+col+2):vdupq_n_f64(0.);
            int j=first;
            for(;j+4<=last;j+=4) {
                float32x4_t re[4],im[4];
                for(int l=0;l<4;++l) {
                    const auto z=vld2q_f32(raw+2*((j+l)*n+col));
                    re[l]=vmulq_n_f32(z.val[0],inv); im[l]=vmulq_n_f32(z.val[1],inv);
                    low=vaddq_f64(low,Squares(vget_low_f32(re[l]),vget_low_f32(im[l])));
                    high=vaddq_f64(high,Squares(vget_high_f32(re[l]),vget_high_f32(im[l])));
                }
                const auto r=svd_input::Transpose4(re[0],re[1],re[2],re[3]);
                const auto i=svd_input::Transpose4(im[0],im[1],im[2],im[3]);
                for(int l=0;l<4;++l) {
                    vst1q_f32(packed+(col+l)*hp+j,r.val[l]);
                    vst1q_f32(packed+plane+(col+l)*hp+j,i.val[l]);
                }
            }
            vst1q_f64(squares+col,low); vst1q_f64(squares+col+2,high);
            for(;j<last;++j) for(int l=col;l<col+4;++l) {
                const auto z=input[j*n+l];
                const float re=z.real()*inv,im=z.imag()*inv;
                packed[l*hp+j]=re; packed[plane+l*hp+j]=im;
                squares[l]+=double(re)*re+double(im)*im;
            }
        }
        for(;col<end;++col) {
            double norm=first?squares[col]:0.;
            for(int j=first;j<last;++j) {
                const auto z=input[j*n+col];
                const float re=z.real()*inv,im=z.imag()*inv;
                packed[col*hp+j]=re; packed[plane+col*hp+j]=im;
                norm+=double(re)*re+double(im)*im;
            }
            squares[col]=norm;
        }
    }
}
#endif

// A or A^H. Initialize just the padding in the shared column-major layout.
// Multiplication by a binary64 power of two is exact, including
// for subnormal complex64 inputs. Cast just once per component.
inline void Pack(const Complex* input, int m, int n, int hp, int kp, double inv,
                 float* packed, double* squares) {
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
        // The scale is a power of two. Use the double fallback when its
        // reciprocal is subnormal or not representable as a float.
        if(inv>=std::numeric_limits<float>::min() && inv<=std::numeric_limits<float>::max()) {
            PackNeon(input,m,n,hp,kp,float(inv),packed,squares,begin,end);
            return;
        }
#endif
        for (int first = 0; first < h; first += 16) {
            const int last = std::min(first + 16, h);
            for (int col = begin; col < end; ++col) {
                double norm = first ? squares[col] : 0.0;
                for (int row = first; row < last; ++row) {
                    const Complex x = m < n ? std::conj(input[size_t(col)*n + row])
                                            : input[size_t(row)*n + col];
                    const float re = float(x.real()*inv), im = float(x.imag()*inv);
                    const size_t dst = size_t(col)*hp + row;
                    packed[dst] = re;
                    packed[dst + plane] = im;
                    norm += double(re)*re + double(im)*im;
                }
                squares[col] = norm;
            }
        }
    });
}

// A tall QR can lose small singular values if its columns are nearly
// dependent. A compact solve alone is then only a preconditioner. Test a
// small, evenly spaced submatrix before deciding whether to keep the A V
// refresh. Reading both components is essential for phase-shifted copies.
inline bool RefreshShort(const float* packed,const double* squares,int h,int k,int hp,int kp) {
    constexpr int sample=16;
    const double peak=*std::max_element(squares,squares+k);
    if(!peak) return false;
    if(*std::min_element(squares,squares+k)<=peak*0x1p-20) return true;
    const int plane=hp*kp;
    double real[sample][sample],imag[sample][sample],norm[sample]={};
    int empty=0;
    for(int j=0;j<sample;++j) {
        const int base=(2*j+1)*k/(2*sample)*hp;
        for(int r=0;r<sample;++r) {
            const int i=base+(2*r+1)*h/(2*sample);
            const double x=packed[i],y=packed[plane+i];
            real[j][r]=x; imag[j][r]=y;
            norm[j]+=x*x+y*y;
        }
        if(!norm[j]) {
            if(++empty>=sample/4) return true;
            continue;
        }
        for(int i=0;i<j;++i) {
            if(!norm[i]) continue;
            double x=0,y=0;
            for(int r=0;r<sample;++r) {
                x+=real[j][r]*real[i][r]+imag[j][r]*imag[i][r];
                y+=real[j][r]*imag[i][r]-imag[j][r]*real[i][r];
            }
            if(x*x+y*y>=0.98*norm[i]*norm[j]) return true;
        }
    }
    return false;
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
            for (int row = begin; row < end; ++row)
                for (int col = 0; col < cols; ++col) {
                    const size_t at = size_t(row)*stride + col;
                    out[size_t(row)*cols + col] = {src[at], -src[plane + at]};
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
