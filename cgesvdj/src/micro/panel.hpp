#pragma once

#include "contract.hpp"
#include "postprocess.hpp"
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
        const int capacity = kPitch / (order / 2);
        if (requestedWidth < 0 || requestedWidth > capacity)
            throw std::invalid_argument("panel width exceeds pair capacity");
        const auto divideUp = [](int a, int b) { return 1 + (a - 1) / b; };
        // Balance the last wave without sacrificing workers on small batches.
        const int waves = divideUp(batch, capacity * kWorkers);
        width = requestedWidth ? requestedWidth : divideUp(batch, waves * kWorkers);
        panels = divideUp(batch, width);
        plane = width * order * length;
        normSize = divideUp(width * order, 8) * 8;
        // Bound packed input/output to 32 MiB each, cutting only at wave boundaries.
        const int waveBytes = 2 * plane * kWorkers * sizeof(float);
        chunkPanels = std::min(panels, (32 * 1024 * 1024 / waveBytes) * kWorkers);
    }
};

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
        std::fill_n(packed.data(), panels * 2 * p.plane, 0.0f);
        const int size = p.m * p.n;
        for (int i = 0; i < count; ++i) {
            const auto* a = input.data() + i * size;
            float peak = 0;
            for (int j = 0; j < size; ++j) {
                if (!std::isfinite(a[j].real()) || !std::isfinite(a[j].imag()))
                    throw std::invalid_argument("nonfinite complex input");
                peak = std::max(peak, std::max(std::abs(a[j].real()), std::abs(a[j].imag())));
            }
            // Leave headroom on both sides of the FP32 exponent range. The
            // largest component is in [2^39,2^40), so ||X||_F^2 < 2^91.
            scales[i] = peak ? std::ldexp(1.0, std::ilogb(peak) - 39) : 1.0;
            const double inv = 1.0 / scales[i];
            auto* base = packed.data() + (i / p.width) * 2 * p.plane + (i % p.width) * p.length;
            for (int r = 0; r < p.k; ++r) {
                float* row = base + r * p.width * p.length;
                for (int j = 0; j < std::max(p.m, p.n); ++j) {
                    const auto x = p.m > p.n ? std::conj(a[j * p.n + r]) : a[r * p.n + j];
                    row[j] = static_cast<float>(x.real() * inv);
                    row[p.plane + j] = static_cast<float>(x.imag() * inv);
                }
                if (p.withH) row[p.cols + r] = 1.0f;
            }
        }
    }

    void Unpack(int count, bool sort, float weakRelative)
    {
        const auto& p = plan;
        for (int i = 0; i < count; ++i) {
            const int panel = i / p.width, lane = i % p.width;
            float norms[32];
            for (int r = 0; r < p.k; ++r)
                norms[r] = rawNorms[panel * p.normSize + r * p.width + lane];
            const float* base = packed.data() + panel * 2 * p.plane + lane * p.length;
            FinishMatrix(p.m, p.n, norms, base, base + p.plane, p.width * p.length,
                scales[i], sort, sigma.data() + i * p.k,
                p.withU ? u.data() + i * p.m * p.k : nullptr,
                p.vectors ? vh.data() + i * p.k * p.n : nullptr, weakRelative);
        }
    }
};
} // namespace bcj
