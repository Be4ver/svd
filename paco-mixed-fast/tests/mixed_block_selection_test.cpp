#include "../src/block_selection.hpp"

constexpr auto k64 = SelectMixedBlockSizes(64, 1, 0, 0);
constexpr auto k128 = SelectMixedBlockSizes(128, 1, 0, 0);
constexpr auto k256 = SelectMixedBlockSizes(256, 1, 0, 0);
constexpr auto k512 = SelectMixedBlockSizes(512, 1, 0, 0);
constexpr auto k1024 = SelectMixedBlockSizes(1024, 1, 0, 0);
constexpr auto k2048 = SelectMixedBlockSizes(2048, 1, 0, 0);
constexpr auto k4096 = SelectMixedBlockSizes(4096, 1, 0, 0);
constexpr auto k8192 = SelectMixedBlockSizes(8192, 1, 0, 0);

static_assert(k64.fp16Block == 16 && k64.fp32Block == 16);
static_assert(k128.fp16Block == 16 && k128.fp32Block == 16);
static_assert(k256.fp16Block == 16 && k256.fp32Block == 16);
static_assert(k512.fp16Block == 16 && k512.fp32Block == 16);
static_assert(k1024.fp16Block == 32 && k1024.fp32Block == 32);
static_assert(k2048.fp16Block == 32 && k2048.fp32Block == 32);
static_assert(k4096.fp16Block == 64 && k4096.fp32Block == 32);
static_assert(k8192.fp16Block == 64 && k8192.fp32Block == 64);

constexpr auto kExplicit16_64 = SelectMixedBlockSizes(4096, 1, 16, 64);
constexpr auto kExplicit32_16 = SelectMixedBlockSizes(8192, 1, 32, 16);
constexpr auto kExplicit64_32 = SelectMixedBlockSizes(512, 1, 64, 32);
static_assert(kExplicit16_64.fp16Block == 16 && kExplicit16_64.fp32Block == 64);
static_assert(kExplicit32_16.fp16Block == 32 && kExplicit32_16.fp32Block == 16);
static_assert(kExplicit64_32.fp16Block == 64 && kExplicit64_32.fp32Block == 32);
static_assert(kExplicit16_64.fp16Explicit && kExplicit16_64.fp32Explicit);
static_assert(kExplicit32_16.fp16Explicit && kExplicit32_16.fp32Explicit);
static_assert(kExplicit64_32.fp16Explicit && kExplicit64_32.fp32Explicit);
static_assert(!k8192.fp16Explicit && !k8192.fp32Explicit);

int main() { return 0; }
