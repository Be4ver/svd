#pragma once

#include "kernel_operator.h"
#include "paco_gemm.hpp"

namespace batched_gesvdj {
using namespace AscendC;

class SmallCube {
public:
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR matrix, GM_ADDR gram,
        GM_ADDR rotations, GM_ADDR q, int32_t d, int32_t colsPad, bool computeQ)
    {
        d_ = d;
        block_ = d / 2;
        colsPad_ = colsPad;
        computeQ_ = computeQ;
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matrix));
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gram));
        r_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rotations));
        if (computeQ) q_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q));
        mm_.Init(pipe);
        fixToScalar_ = pipe->FetchEventID(HardEvent::FIX_S);
        scalarToMte2_ = pipe->FetchEventID(HardEvent::S_MTE2);
    }

    __aicore__ inline void AcquireInputs()
    { SetFlag<HardEvent::S_MTE2>(scalarToMte2_); WaitFlag<HardEvent::S_MTE2>(scalarToMte2_); }

    __aicore__ inline void ReleaseOutputs()
    { SetFlag<HardEvent::FIX_S>(fixToScalar_); WaitFlag<HardEvent::FIX_S>(fixToScalar_); }

    __aicore__ inline void GramToSlot(int32_t matrix, int32_t slot)
    {
        AcquireInputs();
        auto b = b_[static_cast<int64_t>(matrix) * d_ * colsPad_];
        auto g = g_[static_cast<int64_t>(slot) * d_ * d_];
        mm_.SetMatrix(b, b, g, d_, colsPad_);
        mm_.SetPairedGramRows(block_, 0, block_);
        mm_.ProcessResidentPairedGram(d_, colsPad_);
        ReleaseOutputs();
    }

    __aicore__ inline void ApplyRotation(int32_t matrix, int32_t slot)
    {
        AcquireInputs();
        auto r = r_[static_cast<int64_t>(slot) * d_ * d_];
        auto b = b_[static_cast<int64_t>(matrix) * d_ * colsPad_];
        mm_.SetMatrix(r, b, b, colsPad_, d_);
        mm_.SetPairedRows(block_, 0, block_);
        if (computeQ_) {
            auto q = q_[static_cast<int64_t>(matrix) * d_ * d_];
            mm_.ProcessResidentPairedRotationAndQ(d_, colsPad_, q, d_);
        } else mm_.ProcessResidentPairedRotation(d_, colsPad_);
        ReleaseOutputs();
    }

private:
    MatmulCustom<float, float, float> mm_;
    GlobalTensor<float> b_, g_, r_, q_;
    int32_t d_ = 0, block_ = 0, colsPad_ = 0, fixToScalar_ = 0, scalarToMte2_ = 0;
    bool computeQ_ = false;
};

}  // namespace batched_gesvdj
