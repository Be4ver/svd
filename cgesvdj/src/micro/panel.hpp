#pragma once

#include "contract.hpp"
#include "../../../small_complex.hpp"
#include <vector>

namespace bcj {

// One matrix per launch. The row transformation H supplies U for a
// wide or square input and V^H for a tall input. Only append it if used.
struct Plan {
    int m, n, k, cols, order, length, plane, normSize;
    bool vectors, withU, withVh, withH, normalize, narrow;

    Plan(int rows, int columns, bool computeU, bool computeVh)
        : m(rows), n(columns), k(std::min(m, n)), cols((std::max(m, n) + 7) / 8 * 8),
          order((k + 1) / 2 * 2), vectors(computeU || computeVh),
          withU(computeU), withVh(computeVh), withH(m > n ? computeVh : computeU),
          normalize(m > n ? computeU : computeVh)
    {
        if(k==1) {
            // The short-side unit vector is the scalar one. Its plane and
            // the usual second, dummy row are unnecessary.
            withH=false;
            order=1;
        }
        narrow=(cols<=32 && k==5) || (cols>32 && k>1 && !UseRing(cols,k,true));
        if(narrow) order=k;
        length = cols + (withH ? (k + 7) / 8 * 8 : 0);
        plane = order * length;
        normSize = (order + 7) / 8 * 8;
        if (order / 2 > kPitch || (k > 1 && plane > kPlane && !Narrow(cols,k,true)) || cols > 8192)
            throw std::invalid_argument("micro panel exceeds the AIV workspace");
    }
};

struct Chunk {
    Plan plan;
    std::vector<Complex> u, vh;
    std::vector<float> packed, rawNorms, sigma;
    double scale;

    Chunk(Plan p, const std::vector<Complex>& input, double peak)
        : plan(p), u(p.withU ? p.m * p.k : 0), vh(p.withVh ? p.k * p.n : 0),
          packed(2 * p.plane, 0.f), sigma(p.k),
          scale(peak ? std::ldexp(1.0, std::ilogb(peak) - (p.narrow?0:39)) : 1.0)
    {
        // CheckAndMax already validated the complete complex input.
        // The narrow solver uses [1, 2). Other panels use [2^39, 2^40).
        const double inv = 1.0 / scale;
        for (int r = 0; r < p.k; ++r) {
            float* row = packed.data() + r * p.length;
            for (int j = 0; j < std::max(p.m, p.n); ++j) {
                const auto x = p.m > p.n ? std::conj(input[j * p.n + r]) : input[r * p.n + j];
                row[j] = static_cast<float>(x.real() * inv);
                row[p.plane + j] = static_cast<float>(x.imag() * inv);
            }
            if (p.withH) row[p.cols + r] = 1.0f;
        }
    }

    void Unpack(float weakRelative)
    {
        const auto& p = plan;
        if(p.k==1) {
            const double s=rawNorms[0]*scale;
            if(!(s>=0. && s<=std::numeric_limits<float>::max()))
                throw std::overflow_error("invalid vector norm or singular value exceeds FP32");
            sigma[0]=float(s);
            const bool tall=p.m>p.n;
            if(p.withU && !tall) u[0]=1.f;
            if(p.withVh && tall) vh[0]=1.f;
            if(p.normalize) {
                auto& factor=tall?u:vh;
                for(int j=0;j<std::max(p.m,p.n);++j) {
                    const Complex z(packed[j],packed[p.plane+j]);
                    if(!std::isfinite(z.real()) || !std::isfinite(z.imag()))
                        throw std::runtime_error("invalid normalized vector");
                    factor[j]=tall?std::conj(z):z;
                }
            }
            return;
        }
        FinishMatrix(p.m, p.n, rawNorms.data(), packed.data(), packed.data() + p.plane, p.length,
                     scale, true, sigma.data(), p.withU ? u.data() : nullptr,
                     p.withVh ? vh.data() : nullptr, p.narrow?1.e-7f:kMinPivotNorm, weakRelative);
    }
};
} // namespace bcj
