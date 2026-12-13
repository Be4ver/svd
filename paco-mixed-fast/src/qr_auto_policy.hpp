#pragma once

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

namespace blocked_jacobi {
constexpr double kQrAutoMaxOffDiagonalEnergyRatio = 1.0e-6;

// Preserve the legacy aspect-ratio gate. Small squares pay QR setup cost
// without reducing the Jacobi dimension; larger squares use a host-side
// energy scan for larger squares to bypass QR only when off-diagonal energy is negligible.
inline bool ShouldUseQrAuto(int rows, int cols, int batch, const float* input) {
    const int shortSide = std::min(rows, cols);
    const int longSide = std::max(rows, cols);
    if (shortSide <= 0 || batch <= 0 || input == nullptr) return false;
    if (rows != cols) return static_cast<int64_t>(longSide) >= 2LL * shortSide;
    if (rows <= 256) return true;

    const int totalRows = batch * rows;
    const int workers = rows < 1024 ? 1 : std::min(20, totalRows);
    std::vector<double> totalPart(workers, 0.0), diagonalPart(workers, 0.0);
    auto accumulateRows = [&](int worker) {
        const int begin = static_cast<int>((static_cast<int64_t>(totalRows) * worker) / workers);
        const int end = static_cast<int>((static_cast<int64_t>(totalRows) * (worker + 1)) / workers);
        double total = 0.0, diagonal = 0.0;
        for (int linearRow = begin; linearRow < end; ++linearRow) {
            const int row = linearRow % rows;
            const size_t base = static_cast<size_t>(linearRow) * cols;
            for (int col = 0; col < cols; ++col) {
                const double value = input[base + col];
                const double energy = value * value;
                total += energy;
                if (row == col) diagonal += energy;
            }
        }
        totalPart[worker] = total;
        diagonalPart[worker] = diagonal;
    };
    std::vector<std::thread> threads;
    threads.reserve(workers > 0 ? workers - 1 : 0);
    for (int worker = 1; worker < workers; ++worker)
        threads.emplace_back(accumulateRows, worker);
    accumulateRows(0);
    for (auto& thread : threads) thread.join();
    double totalEnergy = 0.0, diagonalEnergy = 0.0;
    for (int worker = 0; worker < workers; ++worker) {
        totalEnergy += totalPart[worker];
        diagonalEnergy += diagonalPart[worker];
    }
    if (totalEnergy == 0.0) return false;
    const double offDiagonal = std::max(0.0, totalEnergy - diagonalEnergy);
    return offDiagonal / totalEnergy > kQrAutoMaxOffDiagonalEnergyRatio;
}
} // namespace blocked_jacobi
