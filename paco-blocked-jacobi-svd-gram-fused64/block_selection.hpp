#pragma once

// M is the original input row count, before padding or optional QR reduction.
constexpr int SelectBlockSize(int m, int requestedBlock) {
    return requestedBlock != 0 ? requestedBlock : m < 1024 ? 16 : m < 4096 ? 32 : 64;
}
