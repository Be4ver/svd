#include "block_selection.hpp"
static_assert(SelectBlockSize(1, 0) == 16);
static_assert(SelectBlockSize(512, 0) == 16);
static_assert(SelectBlockSize(1023, 0) == 16);
static_assert(SelectBlockSize(1024, 0) == 32);
static_assert(SelectBlockSize(2048, 0) == 32);
static_assert(SelectBlockSize(4095, 0) == 32);
static_assert(SelectBlockSize(4096, 0) == 64);
static_assert(SelectBlockSize(4097, 0) == 64);
static_assert(SelectBlockSize(8192, 0) == 64);
static_assert(SelectBlockSize(512, 64) == 64);
static_assert(SelectBlockSize(8192, 16) == 16);
static_assert(SelectBlockSize(1024, 32) == 32);
int main() { return 0; }
