#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t kRows = 128;
constexpr int32_t kCols = 32;
constexpr int32_t kInputFloats = kRows * kCols;
constexpr int32_t kStage1Floats = 512;
constexpr int32_t kStage2Floats = 256;
constexpr int32_t kFinalFloats = 128;
constexpr int32_t kOutputFloats = 896;

__aicore__ inline void RunWhole(LocalTensor<float> output,
    LocalTensor<float> input)
{
    WholeReduceSum(output, input, kCols, kRows, 1, 1, kCols / 8);
}

__aicore__ inline void RunBlockPair(LocalTensor<float> output,
    LocalTensor<float> input, LocalTensor<float> stage1,
    LocalTensor<float> stage2)
{
    BlockReduceSum(stage1, input, 64, 64, 1, 1, 8);
    PairReduceSum(stage2, stage1, 8, 64, 1, 1, 8);
    PairReduceSum(output, stage2, 4, 64, 1, 1, 8);
}
}  // namespace

extern "C" __global__ __aicore__ void reduction_microbench(
    GM_ADDR input, GM_ADDR output, int32_t mode, int32_t iterations)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> ub;
    constexpr int32_t kUbFloats = kInputFloats + kStage1Floats +
        kStage2Floats + kFinalFloats;
    pipe.InitBuffer(ub, kUbFloats * sizeof(float));

    const uint32_t block = GetBlockIdx();
    auto local = ub.Get<float>();
    auto in = local;
    auto stage1 = local[kInputFloats];
    auto stage2 = stage1[kStage1Floats];
    auto out = stage2[kStage2Floats];
    GlobalTensor<float> inputGm;
    GlobalTensor<float> outputGm;
    inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output) +
        block * kOutputFloats);

    const auto mte2ToVector = pipe.FetchEventID(HardEvent::MTE2_V);
    const auto vectorToMte3 = pipe.FetchEventID(HardEvent::V_MTE3);
    DataCopy(in, inputGm, kInputFloats);
    SetFlag<HardEvent::MTE2_V>(mte2ToVector);
    WaitFlag<HardEvent::MTE2_V>(mte2ToVector);
    Duplicate(stage1, 0.0f, kStage1Floats);
    Duplicate(stage2, 0.0f, kStage2Floats);

    if (mode == 0) {
        for (int32_t i = 0; i < iterations; ++i) RunWhole(out, in);
    } else {
        for (int32_t i = 0; i < iterations; ++i)
            RunBlockPair(out, in, stage1, stage2);
    }
    PipeBarrier<PIPE_V>();

    SetFlag<HardEvent::V_MTE3>(vectorToMte3);
    WaitFlag<HardEvent::V_MTE3>(vectorToMte3);
    DataCopy(outputGm, stage1, kStage1Floats);
    DataCopy(outputGm[kStage1Floats], stage2, kStage2Floats);
    DataCopy(outputGm[kStage1Floats + kStage2Floats], out, kFinalFloats);
}
