#pragma once

#include "contract.hpp"
#include "../svd_input.hpp"
#include "../small_complex.hpp"
#include <optional>
#include <vector>

namespace bcj {

struct Plan {
    int m, n, k, cols, order, length, width, panels, chunkPanels, plane, normSize;
    bool vectors, withU, withH, normalize;

    Plan(int rows, int columns, int batch, bool valuesOnly, bool computeU, int requestedWidth)
        : m(rows), n(columns), k(std::min(m, n)), cols((std::max(m, n) + 7) / 8 * 8),
          order((k + 1) / 2 * 2), vectors(!valuesOnly), withU(computeU),
          withH(withU || (vectors && m > n)), normalize(withU || (vectors && m <= n))
    {
        length = cols + (withH ? (k + 7) / 8 * 8 : 0);
        // One extra plane suffices for in-place rotation at widths 5 and 6.
        // Use it when the whole batch fits in one wave, otherwise prefer
        // width 4 and the faster ping-pong rotation.
        const bool compact = k == 32 && withH && (batch <= 6 * kWorkers || requestedWidth);
        const int capacity = compact ? 6 : std::min(kPitch / (order / 2), kPlane / (order * length));
        if (requestedWidth < 0 || requestedWidth > capacity)
            throw std::invalid_argument("panel width exceeds pair capacity");
        const auto divideUp = [](int a, int b) { return 1 + (a - 1) / b; };
        // Balance the last wave without sacrificing workers on small batches.
        const int waves = divideUp(batch, capacity * kWorkers);
        width = requestedWidth ? requestedWidth : divideUp(batch, waves * kWorkers);
        panels = divideUp(batch, width);
        plane = width * order * length;
        normSize = divideUp(width * order, 8) * 8;
        // Bound host staging to 32 MiB per packed buffer. The entire batch resides in GM.
        const int waveBytes = 2 * plane * kWorkers * sizeof(float);
        chunkPanels = std::min(panels, (32 * 1024 * 1024 / waveBytes) * kWorkers);
    }
};

// A short final wave at width 4 can cost as much as 160 matrices.
// Both widths run inside a single launch using the same AIVs and UB.
struct Schedule {
    int tailCount;
    Plan primary;
    std::optional<Plan> tail;

    static int TailCount(int m, int n, int batch, bool withU, int width)
    {
        if (m != 32 || n != 32 || width) return 0;
        const int wave = (withU ? 4 : 8) * kWorkers;
        if (batch <= (withU ? 6 : 8) * kWorkers) return 0;
        const int left = batch % wave;
        // A full-output tail of three lanes takes almost the same device
        // time as four. Keep it in the main group and avoid extra DMA.
        return left <= (withU ? 2 : 4) * kWorkers ? left : 0;
    }

    Schedule(int m, int n, int batch, bool valuesOnly, bool withU, int width)
        : tailCount(TailCount(m, n, batch, withU, width)),
          primary(m, n, batch - tailCount, valuesOnly, withU, width)
    {
        if (tailCount) tail.emplace(m, n, tailCount, valuesOnly, withU, 0);
    }
};

#if defined(__aarch64__) && defined(__ARM_NEON)
// Transpose four 4-float rows as two register shuffles. Store into
// different panel rows so tall input is conjugate-transposed on load.
inline void StoreColumns(float* out, int stride, float32x4_t a, float32x4_t b,
                         float32x4_t c, float32x4_t d, float scale)
{
    const auto cols=svd_input::Transpose4(a,b,c,d);
    for(int i=0;i<4;++i) vst1q_f32(out+i*stride,vmulq_n_f32(cols.val[i],scale));
}
#endif

// Every matrix is multiplied by an exact power of two. Keep a binary64
// fallback for the smallest inputs, whose inverse scale exceeds FLT_MAX.
inline void PackRows(const Plan& p,const Complex* a,float* base,double inv)
{
    const int pitch=p.width*p.length, h=std::max(p.m,p.n);
    int r=0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    if(inv<=std::numeric_limits<float>::max()) {
        const float mul=float(inv);
        const auto* raw=reinterpret_cast<const float*>(a);
        if(p.m>p.n) {
            for(;r+4<=p.k;r+=4) {
                int j=0;
                for(;j+4<=h;j+=4) {
                    auto* src=raw+2*(j*p.k+r);
                    auto a0=vld2q_f32(src), a1=vld2q_f32(src+2*p.k);
                    auto a2=vld2q_f32(src+4*p.k), a3=vld2q_f32(src+6*p.k);
                    auto* row=base+r*pitch+j;
                    StoreColumns(row,pitch,a0.val[0],a1.val[0],a2.val[0],a3.val[0],mul);
                    StoreColumns(row+p.plane,pitch,a0.val[1],a1.val[1],a2.val[1],a3.val[1],-mul);
                }
                for(;j<h;++j) for(int i=0;i<4;++i) {
                    const auto x=a[j*p.k+r+i];
                    auto* row=base+(r+i)*pitch+j;
                    row[0]=x.real()*mul;
                    row[p.plane]=-x.imag()*mul;
                }
            }
        } else {
            for(;r<p.k;++r) {
                float* row=base+r*pitch;
                int j=0;
                for(;j+4<=h;j+=4) {
                    const auto x=vld2q_f32(raw+2*(r*h+j));
                    vst1q_f32(row+j,vmulq_n_f32(x.val[0],mul));
                    vst1q_f32(row+p.plane+j,vmulq_n_f32(x.val[1],mul));
                }
                for(;j<h;++j) {
                    const auto x=a[r*h+j];
                    row[j]=x.real()*mul;
                    row[p.plane+j]=x.imag()*mul;
                }
            }
        }
    }
#endif
    for(;r<p.k;++r) {
        float* row=base+r*pitch;
        for(int j=0;j<h;++j) {
            const auto x=p.m>p.n?std::conj(a[j*p.n+r]):a[r*p.n+j];
            row[j]=float(x.real()*inv);
            row[p.plane+j]=float(x.imag()*inv);
        }
    }
    if(p.withH) for(int i=0;i<p.k;++i) base[i*pitch+p.cols+i]=1.f;
}

struct Chunk {
    Plan plan;
    std::vector<Complex> input, u, vh;
    std::vector<float> packed, rawNorms, sigma;
    std::vector<double> scales;
    std::vector<uint64_t> trace;

    explicit Chunk(Plan p) : plan(p)
    {
        const size_t count = p.chunkPanels * p.width;
        input.resize(count * p.m * p.n);
        packed.resize(p.chunkPanels * 2 * p.plane);
        rawNorms.resize(p.chunkPanels * p.normSize);
        sigma.resize(count * p.k);
        if (p.withU) u.resize(count * p.m * p.k);
        if (p.vectors) vh.resize(count * p.k * p.n);
        scales.resize(count);
        trace.resize(p.chunkPanels * TraceWords);
    }

    void Pack(int count, int panels)
    {
        const auto& p = plan;
        const int size=p.m*p.n;
        const bool clear=p.withH || p.order!=p.k || p.cols!=std::max(p.m,p.n);
        svd_batch::ForPanels(count,p.width,int64_t(count)*size,[&](int i) {
            // ForPanels partitions whole panels. Lane zero initializes all
            // padding, including unused lanes in a partial final panel.
            const int panel=i/p.width, lane=i%p.width;
            auto* start=packed.data()+panel*2*p.plane;
            if(!lane && (clear || (panel+1==panels && count%p.width)))
                std::fill_n(start,2*p.plane,0.f);
            const auto* a=input.data()+i*size;
            const uint32_t bits=svd_input::PeakBits(reinterpret_cast<const float*>(a),2*size);
            if(bits>=svd_input::kInfinity) throw std::invalid_argument("nonfinite complex input");
            const float peak=svd_input::Magnitude(bits);
            scales[i]=peak?std::ldexp(1.,std::ilogb(peak)-39):1.;
            PackRows(p,a,start+lane*p.length,1./scales[i]);
        });
    }

    void Unpack(int count, bool sort)
    {
        const auto& p = plan;
        svd_batch::ForPanels(count, p.width, int64_t(count) * p.m * p.n, [&](int i) {
            const int panel = i / p.width, lane = i % p.width;
            float norms[32];
            for (int r = 0; r < p.k; ++r)
                norms[r] = rawNorms[panel * p.normSize + r * p.width + lane];
            const float* base = packed.data() + panel * 2 * p.plane + lane * p.length;
            FinishMatrix(p.m, p.n, norms, base, base + p.plane, p.width * p.length,
                scales[i], sort, sigma.data() + i * p.k,
                p.withU ? u.data() + i * p.m * p.k : nullptr,
                p.vectors ? vh.data() + i * p.k * p.n : nullptr, kMinPivotNorm);
        });
    }
};
} // namespace bcj
