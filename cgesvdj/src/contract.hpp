#pragma once
#include <cstdint>

namespace cgesvdj {
constexpr uint32_t kAbi = 1;
constexpr int kMaxDimension = 8192;
// All GM addresses have 64-byte alignment. Matrices are real/imaginary
// FP32 planes in column-major order, with 64-element padded dimensions.
struct Args {
    uint64_t a, acube, b, v, product, uout, vout, norms, sigma, order, lanes, status, trace;
    int32_t h, k, hp, kp, cores, maxSweeps, refresh, reserved;
    float tolerance, weakRelative, floorSquared, padding;
    uint32_t abi, reserved2;
};
static_assert(sizeof(Args) == 160, "cgesvdj descriptor ABI");
// One cache line per scalar writer. status is written only by AIV0.
enum Status { Sweeps, Converged, WeakColumns, Error, PhaseId, Refresh, Count };
enum Phase { Initialize = 1, Jacobi = 2, CubeRefresh = 3, Output = 4, Complete = 5 };
constexpr int kTraceFields = 8;
// Every endpoint owns an isolated 64-byte trace line, in SYS_CNT ticks.
enum Trace { ComputeTicks, WaitTicks, Tasks, RefreshTicks, FinalizeTicks, MteTicks, ArithmeticTicks };
}
