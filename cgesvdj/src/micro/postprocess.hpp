#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>

namespace bcj {

using Complex = std::complex<float>;

// The long factor holds either Vh rows or U columns. Project twice to limit
// loss of orthogonality, treating weak directions as missing in this pass.
inline void CompleteZeroVectors(Complex* out, int step, int inc, int k, int length,
                                const float* norms, const int* order)
{
    using Wide = std::complex<double>;
    if (std::all_of(norms, norms + k, [](float s) { return s == 0; })) {
        for (int i = 0; i < k; ++i)
            for (int j = 0; j < length; ++j) out[i * step + j * inc] = float(i == j);
        return;
    }
    double occupied[32]{};
    for (int i = 0; i < k; ++i) {
        if (norms[order[i]] == 0) continue;
        for (int j = 0; j < length; ++j)
            occupied[j] += std::norm(Wide(out[i * step + j * inc]));
    }
    for (int i = 0; i < k; ++i) {
        if (norms[order[i]] != 0) continue;
        // The least occupied coordinate has the largest projected norm.
        Wide v[32]{};
        v[std::min_element(occupied, occupied + length) - occupied] = 1.0;
        for (int pass = 0; pass < 2; ++pass) {
            for (int r = 0; r < k; ++r) {
                if (r >= i && norms[order[r]] == 0) continue;
                const Complex* q = out + r * step;
                Wide dot{};
                for (int j = 0; j < length; ++j)
                    dot += std::conj(Wide(q[j * inc])) * v[j];
                for (int j = 0; j < length; ++j)
                    v[j] -= dot * Wide(q[j * inc]);
            }
        }
        double sq = 0;
        for (int j = 0; j < length; ++j) sq += std::norm(v[j]);
        if (!(sq > 0) || !std::isfinite(sq))
            throw std::runtime_error("cannot complete singular vector basis");
        const double inv = 1.0 / std::sqrt(sq);
        for (int j = 0; j < length; ++j) {
            v[j] *= inv;
            out[i * step + j * inc] = Complex(v[j]);
            occupied[j] += std::norm(v[j]);
        }
    }
}

// Each row of the two device planes contains [normalized B, padding, H].
// B = H X, where X is A/scale for m <= n and A^H/scale for m > n.
inline void FinishMatrix(int m, int n, const float* norms, const float* real,
                         const float* imag, int stride, double scale, bool sort,
                         float* sigma, Complex* u, Complex* vh, float weakRelative)
{
    const int k = std::min(m, n), length = std::max(m, n);
    if (k < 1 || length > 32 || !std::isfinite(scale) || scale < 0)
        throw std::invalid_argument("invalid matrix dimensions or scale");
    int order[32];
    bool hasWeak = false;
    const float cutoff = *std::max_element(norms, norms + k) * weakRelative;
    float strengths[32];
    for (int i = 0; i < k; ++i) {
        if (!std::isfinite(norms[i]) || norms[i] < 0)
            throw std::runtime_error("invalid Jacobi row norm");
        strengths[i] = norms[i] > cutoff ? norms[i] : 0;
        hasWeak |= strengths[i] == 0;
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
        if (!vh) continue;

        const auto read = [&](int col) {
            const int pos = row * stride + col;
            if (!std::isfinite(real[pos]) || !std::isfinite(imag[pos]))
                throw std::runtime_error("nonfinite singular vector");
            return Complex(real[pos], imag[pos]);
        };
        const int right = tall ? hOffset : 0;
        if (tall || norms[row] > 0)
            for (int j = 0; j < n; ++j) vh[i * n + j] = read(right + j);
        const int left = tall ? 0 : hOffset;
        if (u && (!tall || norms[row] > 0))
            for (int j = 0; j < m; ++j) u[j * k + i] = std::conj(read(left + j));
    }
    if (hasWeak && vh && (!tall || u))
        CompleteZeroVectors(tall ? u : vh, tall ? 1 : n, tall ? k : 1, k, length, strengths, order);
}

} // namespace bcj
