// Host-only tests. Build with C++17, without CANN or an NPU.
#include <cassert>
#include <climits>
#include <cstdint>
#include <iostream>
#include "../panel.hpp"

using namespace bcj;

static void CheckPlan(int m, int n, int batch, int mode)
{
    Plan p(m, n, batch, mode == 0, mode == 2, 0);
    assert(p.order % 2 == 0 && p.order >= p.k && p.order <= p.k + 1);
    assert(p.width > 0 && p.width * p.order <= 2 * kPitch);
    assert(p.plane <= kPlane && p.plane % 8 == 0 && p.length <= 64);
    assert(p.normSize >= p.order * p.width && p.normSize % 8 == 0);
    assert(int64_t(p.panels) * p.width >= batch);
    assert(int64_t(p.panels - 1) * p.width < batch);
    assert(p.chunkPanels > 0 && p.chunkPanels <= p.panels);
    assert(p.chunkPanels * 2 * p.plane * sizeof(float) <= 32 * 1024 * 1024);
    assert(p.panels == p.chunkPanels || p.chunkPanels % kWorkers == 0);
}

// Rectangular phased diagonal input requires no Jacobi rotations. Emulate
// just the device normalization to isolate packing, strides and host sorting.
static void CheckLayout(int m, int n)
{
    Plan p(m, n, 3, false, true, 4);
    Chunk chunk(p);
    for (int i = 0; i < 3; ++i)
        for (int r = 0; r < p.k; ++r)
            if (i != 2 && (i != 1 || r % 2))
                chunk.input[(i*m+r)*n+r] = Complex(3.0f, -4.0f) * float(r+1);
    chunk.Pack(3, 1);
    for (int r = 0; r < p.order; ++r) {
        for (int i = 0; i < p.width; ++i) {
            const int index = r * p.width + i, base = index * p.length;
            auto* re = chunk.packed.data() + base;
            auto* im = re + p.plane;
            if (i == 3 || r >= p.k) {
                for (int j = 0; j < p.length; ++j) assert(!re[j] && !im[j]);
                continue;
            }
            const auto a = chunk.input[(i*m+r)*n+r];
            assert(Complex(re[r], im[r]) * float(chunk.scales[i]) == (m > n ? std::conj(a) : a));
            const float norm = std::hypot(re[r], im[r]);
            chunk.rawNorms[index] = norm;
            if (norm > 0) {
                re[r] /= norm;
                im[r] /= norm;
            }
        }
    }
    chunk.Unpack(3, true);
    for (int i = 0; i < 3; ++i) {
        auto* s = chunk.sigma.data() + i*p.k;
        auto* u = chunk.u.data() + i*m*p.k;
        auto* vh = chunk.vh.data() + i*p.k*n;
        assert(std::is_sorted(s, s+p.k, std::greater<float>()));
        for (int r = 0; r < m; ++r)
            for (int j = 0; j < n; ++j) {
                Complex a{};
                for (int t = 0; t < p.k; ++t) a += u[r*p.k+t] * s[t] * vh[t*n+j];
                assert(std::abs(a - chunk.input[(i*m+r)*n+j]) < 2e-5f);
            }
        for (int r = 0; r < p.k; ++r)
            for (int j = 0; j < p.k; ++j) {
                Complex left{}, right{};
                for (int t = 0; t < m; ++t) left += std::conj(u[t*p.k+r]) * u[t*p.k+j];
                for (int t = 0; t < n; ++t) right += vh[r*n+t] * std::conj(vh[j*n+t]);
                assert(std::abs(left - float(r == j)) < 1e-6f);
                assert(std::abs(right - float(r == j)) < 1e-6f);
            }
    }
}

int main()
{
    for (int m = 1; m <= 32; ++m)
        for (int n = 1; n <= 32; ++n) {
            for (int batch : {1, 2, 39, 40, 41, 320, 1281, 2049, INT_MAX})
                for (int mode = 0; mode < 3; ++mode)
                    CheckPlan(m, n, batch, mode);
            CheckLayout(m, n);
        }
    std::cout << "PASS 1024 shapes, 27648 plans\n";
}
