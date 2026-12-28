#pragma once
#include <cstdint>

// A single mixed launch packs the two operands, then accumulates the
// product by anti-diagonals. Each int32 dot fits even at depth 8192.
namespace projection_contract {
// Orthogonal rows use six leading bits, normalized input five. An R
// factor from the initial QR can reach 2 sqrt(h) and uses scale 1/2.
constexpr int kDigits = 6;
constexpr int kDigitBits = 8;
constexpr int kInitialBits = 6;
constexpr int kDigitBytes = 1;
constexpr int kRadix = 1 << kDigitBits;
constexpr int kInitialScale = 1 << kInitialBits;
constexpr int kMaxRows = 8192;
constexpr int kTile = 4096;
// A single strided load brings in all layers plus space for conversion
// and the Horner accumulator. Each GEMM result starts on a 512-byte boundary.
constexpr int kMergeTile = 1024;
constexpr int kMergePlanes = 6;
constexpr int PlaneStride(int elements) { return (elements+127)/128*128; }
static_assert((kDigits+2)*kMergeTile<=4*kTile && kMergeTile%8==0);
static_assert(int64_t(kDigits)*PlaneStride(kMaxRows*kMaxRows)<(1LL<<31));
constexpr int kLanes = 40;
constexpr int kLineBytes = 64;
constexpr int kComplete = 0x44504700;
constexpr int kInputBits = kInitialBits-1;
constexpr int kFinalExponent = -kInitialBits-kInputBits-kDigitBits*(kDigits-1);
constexpr int kLocalExponent = -kInitialBits+1-kDigitBits*(kDigits-1);

constexpr bool PackedRightSupported(int n) {
    return kDigitBytes==1 && n>0 && n<=512 && n%32==0;
}
// Keep complete, 32-byte aligned rows together in the packed right product.
// Minimize the number of waves and distribute the final wave across lanes.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr int PackedTile(int count,int n) {
    const int rows=count/n;
    const int perWave=(kTile/n)*kLanes;
    const int waves=(rows+perWave-1)/perWave;
    return ((rows+waves*kLanes-1)/(waves*kLanes))*n;
}

// The last partial tile is owned by exactly one lane, even when count
// is smaller than the number of lanes or not a multiple of 32 bytes.
constexpr int ExpectedElements(int count, int lane, int tile=kTile) {
    const int full = count / tile;
    const int tiles = full / kLanes + int(lane < full % kLanes);
    return tiles*tile + (lane == full % kLanes ? count % tile : 0);
}
static_assert(int64_t(kDigits)*kMaxRows*(kRadix/2)*(kRadix/2)<(1LL<<31),
              "digit dot can overflow INT32");
static_assert(kFinalExponent==-51 && kLocalExponent==-45, "check integer projection normalization");
static_assert(kDigits*kMaxRows*kMaxRows < (1LL<<31), "digit stack index");
}
