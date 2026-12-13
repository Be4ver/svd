#pragma once

constexpr int EffectiveJacobiDimension(int rows, int cols, bool qrEnabled) {
    return qrEnabled ? (rows < cols ? rows : cols) : rows;
}

constexpr int RoundUpEvenBlockCount(int k, int block) {
    int blocks = (k + block - 1) / block;
    if (blocks < 2) blocks = 2;
    return (blocks + 1) / 2 * 2;
}

constexpr int SelectBlockSize(int k, int batch, int requestedBlock) {
    if (requestedBlock != 0) return requestedBlock;
    if (k < 1024) return 16;
    // ABBA sweeps on 910B3 show block64 regresses through k=7168 and wins at 8192.
    if (k < 8192) return 32;
    const int jobs64 = batch * (RoundUpEvenBlockCount(k, 64) / 2);
    return jobs64 >= 40 ? 64 : 32;
}

struct MixedBlockSizes {
    int fp16Block;
    int fp32Block;
    bool fp16Explicit;
    bool fp32Explicit;
};

constexpr MixedBlockSizes SelectMixedBlockSizes(int dim, int batch,
                                                int reqFp16Block, int reqFp32Block) {
    // Keep enough independent work for the 20 AIC / 40 AIV topology on
    // small matrices. At 8192, b=64 exposes 64 pair groups for batch=1.
    const int jobs64 = batch * (RoundUpEvenBlockCount(dim, 64) / 2);
    const int wideBlock = dim >= 8192 && jobs64 >= 40 ? 64 : 32;
    const int autoFp16 = dim < 1024 ? 16 : (dim <= 2048 ? 32 : (dim < 8192 ? 64 : wideBlock));
    const int autoFp32 = dim < 1024 ? 16 : (dim < 8192 ? 32 : wideBlock);
    return {reqFp16Block == 0 ? autoFp16 : reqFp16Block,
            reqFp32Block == 0 ? autoFp32 : reqFp32Block,
            reqFp16Block != 0, reqFp32Block != 0};
}
