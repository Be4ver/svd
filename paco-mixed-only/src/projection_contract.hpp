#pragma once
#include <cstdint>

// Version 1. Each launch consumes a contiguous descriptor on a single ACL
// stream. Phase 0 packs A, phase 1 packs L and phase t+2 consumes dot t.
namespace projection_contract {
#if defined(SVD_FLOAT_PROJECTION)
// Balanced radix-32 digits, exact integers stored as FP32. FP32 partial
// sums stay exact up to and including the complete anti-diagonal dot.
constexpr int kDigits = 10;
constexpr int kDigitBits = 5;
constexpr int kInitialBits = 4;
constexpr int kDigitBytes = 4;
#elif defined(SVD_RADIX256_PROJECTION)
// Carry +128 into the previous digit before narrowing. Inputs normally
// lie in [-1,1]. A source near FLT_MAX is scaled down one more bit.
constexpr int kDigits = 6;
constexpr int kDigitBits = 8;
constexpr int kInitialBits = 6;
constexpr int kDigitBytes = 1;
#else
constexpr int kDigits = 7;
constexpr int kDigitBits = 7;
constexpr int kInitialBits = 5;
constexpr int kDigitBytes = 1;
#endif
constexpr int kRadix = 1 << kDigitBits;
constexpr int kInitialScale = 1 << kInitialBits;
#if SVD_TILED_SQUARE && !defined(SVD_FLOAT_PROJECTION)
// Largest contraction uses 6*16384*128^2 < 2^31 (radix 256) or
// 7*16384*64^2 < 2^31 (radix 128). Digit offsets fit signed INT32.
constexpr int kMaxRows = 16384;
#else
constexpr int kMaxRows = 8192;
#endif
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
constexpr int kFinalExponent = -2*kInitialBits-kDigitBits*(kDigits-1);
constexpr int InputShift(bool large) { return kDigitBits==8 && large ? 1 : 0; }
constexpr int DigitScale(bool large) { return kInitialScale >> InputShift(large); }
constexpr int ResultExponent(bool large) { return kFinalExponent+2*InputShift(large); }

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
#if defined(SVD_FLOAT_PROJECTION)
// A binary32 input has 24 significand bits. A nonzero digit i implies
// |2^(4+5i)*x| >= 1/2. Its spacing is at least 2^-24, so after another
// five radix shifts the residual is integral. Digits after i+5 are zero.
// At most six products per original k contribute on any anti-diagonal.
// With |x| <= 2 the first digit is <= 32, the others <= 16. At t>0
// up to two of the six products can contain one first digit.
constexpr int kFirst = 2*kInitialScale, kTail = kRadix/2;
constexpr int kActive = 1+(24+kDigitBits-1)/kDigitBits;
static_assert(int64_t(kMaxRows)*kFirst*kFirst <= (1LL<<24), "inexact first dot");
static_assert(int64_t(kMaxRows)*(2*kFirst*kTail+(kActive-2)*kTail*kTail)
              <= (1LL<<24), "inexact digit dot");
static_assert(kFinalExponent==-53, "check FP32 projection normalization");
#else
static_assert(int64_t(kDigits)*kMaxRows*(kRadix/2)*(kRadix/2)<(1LL<<31),
              "digit dot can overflow INT32");
static_assert(kFinalExponent==-52, "check integer projection normalization");
#endif
static_assert(kDigits*kMaxRows*kMaxRows < (1LL<<31), "digit stack index");
}
