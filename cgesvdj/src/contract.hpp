#pragma once
#include <cstdint>

namespace cgesvdj {
constexpr uint32_t kAbi = 7;
constexpr int kMaxDimension = 8192;
constexpr unsigned kStructured = 1u<<24;
constexpr unsigned kAutoV2 = 1u<<25;
constexpr unsigned kNoLong = 1u<<26;
constexpr unsigned kNoShort = 1u<<27;
constexpr unsigned kRectQr = 1u<<28;
// Automatic 4096/8192 square solves only. Enables two-round overlap and
// one additional trace line for each refinement sweep, including the check.
constexpr unsigned kLargePipeline = 1u<<29;
// Low two bits of each large-pipeline mailbox. The upper bits hold
// the matching epoch. Ready and Idle share the zero payload.
constexpr int kPairSkipped = 2;
// All GM addresses have 64-byte alignment. Matrices are real/imaginary
// FP32 planes in column-major order, with 64-element padded dimensions.
struct Args {
    uint64_t a, acube, b, v, product, uout, vout, norms, sigma, order, lanes, status, trace, scratch;
    uint64_t qrWork, qrGather, qrEye, rowVersions, pairCache;
    int32_t h, k, hp, kp, cores, maxSweeps, refresh, block;
    float tolerance, weakRelative, floorSquared, coarseTolerance;
    uint32_t abi, reserved2; // flags bit 0 debug, bit 1 cycled band prefix, bit 2 coarse Gram HF32, bits 8..9 local sweeps minus one, bits 16..19 coarse sweeps
    int32_t basisSteps, bandPasses;
    int32_t pipeline, initialSweeps;
    uint64_t plan; // One device report cache line. Nonzero enables the joint probe.
    int32_t seedCap, fixedSeed; // -1 in seedCap or basisSteps uses the device choice.
    uint64_t maps; // immutable 5 x 64 x 64 uint32 gather byte offsets, or zero
    uint64_t coarseRadius; // maximum block distance in the optional coarse prefix, zero for all
};
static_assert(sizeof(Args) == 256, "cgesvdj descriptor ABI");
// One cache line per scalar writer. status is written only by AIV0.
enum Status { Sweeps, Converged, WeakColumns, Error, PhaseId, SeedSweeps, SeedTicks, SeedStopped, Count };
static_assert(Count<=8, "one status cache line");
enum Phase { Initialize = 1, Jacobi = 2, CubeRefresh = 3, Output = 4, Complete = 5, SeedJacobi = 6 };
constexpr int kTraceFields = 8;
// Every endpoint owns an isolated 64-byte trace line, in SYS_CNT ticks.
enum Trace { ComputeTicks, WaitTicks, Tasks, RefreshTicks, FinalizeTicks, MteTicks, ArithmeticTicks, SkippedPairs };
}
