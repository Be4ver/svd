#pragma once
#include <cstdint>

namespace cgesvdj {
constexpr uint32_t kAbi = 15;
constexpr int kMaxDimension = 8192;

// Three double-buffered T blocks, W and Y planes, tau and alignment.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr int QrWords(int rows) {
    return 6*128*128+2*(2*rows*128+2112)+6*rows*128+2*rows+40*16;
}
constexpr unsigned kStructured = 1u<<24;
constexpr unsigned kAutoV2 = 1u<<25;
constexpr unsigned kNoLong = 1u<<26;
constexpr unsigned kNoShort = 1u<<27;
constexpr unsigned kRefineShort = 1u<<3;
constexpr unsigned kSeedProbe=1u<<5;
constexpr unsigned kDirectBlock=1u<<4;
constexpr unsigned kRectQr = 1u<<28;
// Combine the epoch and pair result in one cache line. Large grids
// may overlap adjacent rounds. AIV 0 also records every refinement sweep.
constexpr unsigned kLargePipeline = 1u<<29;
// An even non-power-of-two grid uses compact distance matchings in
// the initial band followed by complete anti-diagonal sweeps.
constexpr unsigned kCompactBand = 1u<<30;
// Low two bits of each large-pipeline mailbox. The upper bits hold
// the matching epoch. Ready and Idle share the zero payload.
constexpr int kPairSkipped = 2;
constexpr unsigned kDiagonal = 1u<<31;
// Gram requests 1/3 ask the AIV to populate/reuse both diagonals.
// Reply 3 means neither row changed and both diagonals can be reused.
constexpr int kSaveDiagonal = 1, kCrossGram = 3, kCached = 3;
// All GM addresses have 64-byte alignment. Matrices are real/imaginary
// FP32 planes in column-major order, with 64-element padded dimensions.
struct Args {
    uint64_t a, acube, b, v, product, uout, vout, norms, sigma, order, lanes, status, trace, scratch;
    uint64_t qrWork, qrEye, elapsed, rowVersions, pairCache;
    int32_t h, k, hp, kp, cores, maxSweeps, refresh, block;
    float tolerance, weakRelative, floorSquared, coarseTolerance;
    uint32_t abi, reserved2; // flags bit 0 debug, bit 1 cycled band prefix, bit 2 coarse Gram HF32, bits 8..9 local sweeps minus one, bits 16..19 coarse sweeps
    int32_t basisSteps, bandPasses;
    int32_t pipeline, initialSweeps;
    uint64_t plan; // One device report cache line. Nonzero enables the joint probe.
    int32_t seedCap, fixedSeed; // -1 in seedCap or basisSteps uses the device choice.
    uint64_t maps; // immutable 5 x 64 x 32 uint32 gather byte offsets, or zero
    uint64_t coarseRadius; // maximum block distance in the optional coarse prefix, zero for all
};
static_assert(sizeof(Args) == 256, "cgesvdj descriptor ABI");
// The descriptor owns QR storage for both basis iterations and tall QR.
// Only a requested long factor needs an orthogonal complement.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool QrCompletionEnabled(int block,int basis,int cores,int refresh,unsigned flags) {
    return block==32 && (basis!=0 || (flags&(kRectQr|kDirectBlock))) && cores==20 && refresh &&
           !(flags&kNoLong);
}
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool QrCompletionCount(int weak,int k,int hp) {
    // Two MGS passes stream the entire tall factor for every missing
    // direction. Augmented QR has nearly fixed cost for a given width.
    // These crossovers are based on 910B3 finalization ticks.
    if(weak<=0 || weak>=k) return false;
    if(hp>=7168 && k<=2048) return true;
    if((hp>=4096 && k<=2048) || (hp>=7168 && k<=4096)) return weak>=2;
    if(k>6144 || hp<=320) return weak>=5;
    if(k>4096 || hp<=1024) return weak>=4;
    return weak>=3;
}
// One cache line per scalar writer. status is written only by AIV0.
enum Status { Sweeps, Converged, WeakColumns, Error, PhaseId, SeedSweeps, SeedTicks, SeedStopped, Count };
static_assert(Count<=8, "one status cache line");
enum Phase { Initialize = 1, Jacobi = 2, CubeRefresh = 3, Output = 4, Complete = 5, SeedJacobi = 6 };
constexpr int kTraceFields = 8;
// Every endpoint owns an isolated 64-byte trace line, in SYS_CNT ticks.
enum Trace { ComputeTicks, WaitTicks, Tasks, RefreshTicks, FinalizeTicks, MteTicks, ArithmeticTicks, SkippedPairs };
}
