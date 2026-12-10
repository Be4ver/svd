#include "kernel_operator.h"
#include "order32_transpose.hpp"
using namespace AscendC;

extern "C" __global__ __aicore__ void transpose_probe(GM_ADDR input,
    GM_ADDR output, int32_t mode, int32_t iterations)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer, 3 * 8192 * sizeof(float));
    auto src = buffer.Get<float>();
    auto dst = src[8192];
    auto map = src[16384].ReinterpretCast<uint32_t>();
    GlobalTensor<float> in, out;
    in.SetGlobalBuffer((__gm__ float*)input);
    out.SetGlobalBuffer((__gm__ float*)output + GetBlockIdx() * (8192 + 8));
    auto m2v = pipe.FetchEventID(HardEvent::MTE2_V);
    auto s2v = pipe.FetchEventID(HardEvent::S_V);
    auto v2m3 = pipe.FetchEventID(HardEvent::V_MTE3);
    DataCopy(src, in, 8192);
    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    for (int row=0; row<32; ++row)
        for (int lane=0; lane<8; ++lane)
            for (int col=0; col<32; ++col)
                map.SetValue((row*8+lane)*32+col, ((col*8+lane)*32+row)*4);
    SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
    const uint64_t start = GetSystemCycle();
    for (int i=0; i<iterations; ++i) {
        if (mode == 0) Gather(dst, src, map, 0, 8192);
        else batched_gesvdj::TransposeOrder32Panels(dst, src);
        PipeBarrier<PIPE_V>();
    }
    const uint64_t cycles = GetSystemCycle() - start;
    SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
    DataCopy(out, dst, 8192);
    auto counter = src[16384].ReinterpretCast<uint64_t>();
    auto m3s = pipe.FetchEventID(HardEvent::MTE3_S);
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    counter.SetValue(0, cycles);
    auto s2m3 = pipe.FetchEventID(HardEvent::S_MTE3);
    SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
    DataCopy(out[8192], counter.ReinterpretCast<float>(), 8);
}
