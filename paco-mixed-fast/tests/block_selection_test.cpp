#include "block_selection.hpp"
static_assert(EffectiveJacobiDimension(4096, 8192, true) == 4096);
static_assert(EffectiveJacobiDimension(8192, 4096, false) == 8192);
static_assert(RoundUpEvenBlockCount(4992, 64) == 78);
static_assert(RoundUpEvenBlockCount(4993, 64) == 80);
static_assert(SelectBlockSize(1, 1, 0) == 16);
static_assert(SelectBlockSize(512, 8, 0) == 16);
static_assert(SelectBlockSize(1024, 1, 0) == 32);
static_assert(SelectBlockSize(2048, 1, 0) == 32);
static_assert(SelectBlockSize(4095, 1, 0) == 32);
static_assert(SelectBlockSize(4096, 1, 0) == 32);
static_assert(SelectBlockSize(4096, 8, 0) == 32);
static_assert(SelectBlockSize(4992, 1, 0) == 32);
static_assert(SelectBlockSize(4993, 1, 0) == 32);
static_assert(SelectBlockSize(6144, 1, 0) == 32);
static_assert(SelectBlockSize(7168, 1, 0) == 32);
static_assert(SelectBlockSize(8192, 1, 0) == 64);
static_assert(SelectBlockSize(8192, 8, 0) == 64);
static_assert(SelectBlockSize(512, 1, 64) == 64);
static_assert(SelectBlockSize(8192, 8, 16) == 16);
static_assert(SelectBlockSize(1024, 8, 32) == 32);
int main() { return 0; }
