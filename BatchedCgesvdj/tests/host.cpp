// Host-only tests. Build with C++17, without CANN or an NPU.
#include <cassert>
#include <climits>
#include <cstdint>
#include <iostream>
#include <random>
#include "../panel.hpp"

using namespace bcj;

static void CheckPlan(int m, int n, int batch, int mode)
{
    Plan p(m, n, batch, mode == 0, mode == 2, 0);
    assert(p.order % 2 == 0 && p.order >= p.k && p.order <= p.k + 1);
    assert(p.width > 0 && p.width * p.order <= 2 * kPitch);
    assert(p.plane % 8 == 0 && p.length <= 64);
    if (p.plane > kPlane) {
        assert(p.k == 32 && p.withH && (p.width == 5 || p.width == 6));
        assert(3 * p.plane <= 4 * kPlane);
    }
    assert(p.normSize >= p.order * p.width && p.normSize % 8 == 0);
    assert(int64_t(p.panels) * p.width >= batch);
    assert(int64_t(p.panels - 1) * p.width < batch);
    assert(p.chunkPanels > 0 && p.chunkPanels <= p.panels);
    assert(p.chunkPanels * 2 * p.plane * sizeof(float) <= 32 * 1024 * 1024);
    assert(p.panels == p.chunkPanels || p.chunkPanels % kWorkers == 0);
}

static void CheckWaves()
{
    for (int batch = 1; batch <= 4097; ++batch) {
        Schedule s(32, 32, batch, false, true, 0);
        const auto& p = s.primary;
        assert(s.tailCount >= 0 && s.tailCount < batch);
        assert(p.panels * p.width >= batch - s.tailCount);
        if (batch > 160 && batch <= 240)
            assert(p.panels <= kWorkers && p.width == (batch + 39) / 40);
        assert(s.tail.has_value() == (s.tailCount != 0));
        // The last panel belongs to the primary plan when no tail was split.
        const auto last = s.tail.value_or(p);
        assert(last.panels * last.width >= (s.tailCount ? s.tailCount : batch));
        if (s.tailCount) {
            assert(last.panels <= kWorkers && last.width < p.width);
            assert(p.panels % kWorkers == 0 && p.panels * p.width + s.tailCount == batch);
        }
    }
    assert(Schedule(32, 32, 481, false, true, 0).tail->width == 1);
    assert(!Schedule(32, 32, 241, false, true, 0).tail);
    assert(Schedule(32, 32, 400, false, true, 0).tail->width == 2);
    assert(!Schedule(32, 32, 481, false, true, 4).tail);
    assert(Schedule(32, 32, 401, true, false, 0).tail->width == 3);
    assert(!Schedule(31, 32, 481, false, true, 0).tail);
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
            assert(Complex(re[r], im[r]) == (m > n ? std::conj(a) : a));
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

static void CheckParallelChunk()
{
    constexpr int batch = 641;
    const Plan p(32, 32, batch, false, true, 4);
    Chunk chunk(p);
    for (int i = 0; i < batch; ++i) {
        for (int j = 0; j < 32; ++j)
            chunk.input[i * 1024 + 33 * j] = Complex(0, float(i + 1));
    }
    chunk.Pack(batch, p.panels);
    for (int i = 0; i < batch; ++i) {
        for (int j = 0; j < 32; ++j) {
            const int at = (i / p.width) * 2 * p.plane + p.plane +
                           (j * p.width + i % p.width) * p.length + j;
            assert(chunk.packed[at] == i + 1);
            chunk.rawNorms[i / p.width * p.normSize + j * p.width + i % p.width] = chunk.packed[at];
            chunk.packed[at] = 1;
        }
    }
    chunk.Unpack(batch, true);
    for (int i = 0; i < batch; ++i)
        for (int j = 0; j < 32; ++j) {
            assert(chunk.sigma[i * 32 + j] == i + 1);
            assert(chunk.vh[i * 1024 + 33 * j] == Complex(0, 1));
            assert(chunk.u[i * 1024 + 33 * j] == Complex(1, 0));
        }
    // The storage after batch*1024 belongs to inactive lanes.
    chunk.input[batch * 1024 - 1] = Complex(0, std::numeric_limits<float>::infinity());
    bool rejected = false;
    chunk.Pack(batch, p.panels);
    // Emulate the invalid exponent returned by the panel owner.
    chunk.rawNorms[(p.panels-1)*p.normSize+p.order*p.width+(batch-1)%p.width]=1024.f;
    try { chunk.Unpack(batch, true); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
}

static void CheckWeakColumns()
{
    // A tall long-side factor has strided columns. The weak column has
    // both an imaginary component parallel to the strong one and a phase
    // on its independent component. The latter must survive projection.
    const float norms[] = {0.0f, 0x1p39f, 0x1p-35f};
    const int order[] = {0, 2, 1};
    Complex u[12]{};
    u[1] = Complex(0, .8f);
    u[4] = Complex(.48f, .36f);
    u[2] = Complex(1, 0);
    svd_batch::CompleteBasis(u, 1, 3, 3, 4, norms, order, kMinPivotNorm);
    assert(std::abs(u[4] - Complex(.8f, .6f)) < 1e-6f);
    for (int i=0; i<3; ++i) for (int j=0; j<3; ++j) {
        Complex dot{};
        for (int r=0; r<4; ++r) dot += std::conj(u[3*r+i]) * u[3*r+j];
        assert(std::abs(dot - float(i==j)) < 1e-6f);
    }
}

static void CheckScaledPanels()
{
    std::mt19937 rng(152);
    std::normal_distribution<float> norm;
    for(int m=1;m<=32;++m) for(int n=1;n<=32;++n) for(int mode=0;mode<3;++mode) {
        int count=11;
        bcj::Plan p(m,n,count,mode==0,mode==2,2);
        bcj::Chunk c(p);
        for(int i=0;i<count;++i) for(int j=0;j<m*n;++j) {
            int exp=(i%5==0?-137:i%5==1?-90:i%5==2?100:0);
            c.input[m*n*i+j]={std::ldexp(norm(rng),exp),std::ldexp(norm(rng),exp)};
        }
        std::fill(c.packed.begin(),c.packed.end(),std::nanf(""));
        c.Pack(count,p.panels);
        for(int i=0;i<count;++i)for(int r=0;r<p.k;++r)
            c.rawNorms[i/p.width*p.normSize+r*p.width+i%p.width]=r+1;
        c.Unpack(count,true);
        for(int i=0;i<count;++i)for(int r=0;r<p.k;++r) {
            const int old=p.k-1-r;
            int pos=i/p.width*2*p.plane+(old*p.width+i%p.width)*p.length;
            auto read=[&](int x){return bcj::Complex(c.packed[pos+x],c.packed[pos+x+p.plane]);};
            if(p.vectors)for(int j=0;j<n;++j)
                assert(c.vh[(i*p.k+r)*n+j]==read((m>n?p.cols:0)+j));
            if(p.withU)for(int j=0;j<m;++j)
                assert(c.u[(i*m+j)*p.k+r]==std::conj(read((m>n?0:p.cols)+j)));
        }
        for(int i=0;i<p.panels*p.width;++i) for(int r=0;r<p.order;++r) {
            auto off=i/p.width*2*p.plane+(r*p.width+i%p.width)*p.length;
            for(int j=0;j<p.length;++j) {
                bcj::Complex expected=0;
                if(i<count && r<p.k) {
                    if(j<std::max(m,n)) {
                        auto* src=c.input.data()+i*m*n;
                        auto x=m>n?std::conj(src[j*n+r]):src[r*n+j];
                        expected=x;
                    } else if(j==p.cols+r) expected=1;
                }
                assert(c.packed[off+j]==expected.real() && c.packed[off+p.plane+j]==expected.imag());
            }
        }
    }
}

int main()
{
    CheckScaledPanels();
    CheckWeakColumns();
    CheckWaves();
    CheckParallelChunk();
    for (int m = 1; m <= 32; ++m)
        for (int n = 1; n <= 32; ++n) {
            for (int batch : {1, 2, 39, 40, 41, 161, 200, 201, 240, 241, 320, 1281, 2049, INT_MAX})
                for (int mode = 0; mode < 3; ++mode)
                    CheckPlan(m, n, batch, mode);
            CheckLayout(m, n);
        }
    std::cout << "PASS 1024 shapes, 43008 plans and 4097 full 32x32 schedules\n";
}
