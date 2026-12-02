#pragma once
#include "kernel_operator.h"
#include "rotation_prepare.hpp"
#include "rotation_angles.hpp"
#include "block_rotation128.hpp"
#include "sparse_gram_refinement.hpp"

namespace blocked_jacobi {
using namespace AscendC;
class SparseGramRefinement;

// Small symmetric eigensolve: R G R^T = diagonal. Only Cube applies R to X.
// A circle schedule batches d/2 disjoint pivots per round. The schedule is
// conjugated into [P rows, Q rows], so all row arithmetic is contiguous.
class BlockRotationSmall {
public:
    __aicore__ inline void Init(TPipe* pipe, int32_t d)
    {
        // Compact matrices + batched workspaces + immutable Gather maps.
        // The first 128 KiB is also Pack/pre/postprocessing scratch. C220
        // reserves 8 KiB of its 192 KiB UB for APIs: at most 184 KiB is ours.
        pipe->InitBuffer(buf_, (d == 64 ? 184 : 180) * 1024);
        auto memory = buf_.Get<float>();
        g_ = memory; r_ = memory[4096]; trans_ = memory[8192]; rNext_ = memory[12288];
        tmp_ = memory[16384];
        tmp2_ = memory[d == 64 ? 20480 : 18432];
        cos_ = memory[d == 64 ? 24576 : 20480];
        sin_ = memory[d == 64 ? 28672 : 22528];
        broadcast_ = memory[24576];
        params_ = memory[d == 64 ? 32768 : 28672];
        // Pack can overwrite the first 128 KiB between jobs. Immutable maps
        // stay above it; block32's expanded layout reaches 182 KiB.
        auto indices = memory.ReinterpretCast<uint32_t>();
        transposeIdx_ = indices[d == 64 ? 33984 : 32768];
        nextTransposeIdx_ = indices[d == 64 ? 38080 : 36864];
        nextRowIdx_ = indices[d == 64 ? 42176 : 40960];
        aIdx_ = indices[d == 64 ? 46272 : 45056];
        bIdx_ = indices[d == 64 ? 46336 : 45120];
        cIdx_ = indices[d == 64 ? 46400 : 45184];
        identityMask_ = memory[d == 64 ? 46464 : 45248].ReinterpretCast<uint8_t>();
        activeMask_ = params_[1088].ReinterpretCast<uint8_t>();
        signMask_ = params_[1120].ReinterpretCast<uint8_t>();
        prepared_ = false; preparedCrossOnly_ = false;
        m2v_ = pipe->FetchEventID(HardEvent::MTE2_V);
        v2m2_ = pipe->FetchEventID(HardEvent::V_MTE2);
        v2s_ = pipe->FetchEventID(HardEvent::V_S);
        s2v_ = pipe->FetchEventID(HardEvent::S_V);
        v2m3_ = pipe->FetchEventID(HardEvent::V_MTE3);
        m3v_ = pipe->FetchEventID(HardEvent::MTE3_V);
    }

    __aicore__ inline LocalTensor<float> Scratch() { return g_; }

    __aicore__ inline bool Run(GlobalTensor<float> gram, GlobalTensor<float> rotations,
                               GlobalTensor<float> flags, int32_t job, int32_t d,
                               int32_t sweeps, float tol, bool crossOnly, bool requireIdentity = true,
                               int32_t rotationSlot = 0, int32_t rotationSlots = 1,
                               SparseGramRefinement* refinement = nullptr,int blockA = 0,int blockB = 0)
    {
        if (!prepared_ || preparedCrossOnly_ != crossOnly) Prepare(d, crossOnly);
        // A prior job's vector row correction still reads g_. MTE3_V orders
        // later vector work, but cannot stop this independent MTE2 overwrite.
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        DataCopy(g_, gram[static_cast<int64_t>(job) * d * d], d * d);
        SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_);
        bool skip = crossOnly && !CrossActive(d, tol, refinement);
#ifdef __DAV_C220_VEC__
        if (!skip && crossOnly && refinement &&
            refinement->RunLoaded(job,blockA,blockB,g_,tmp_,r_)) {
            // Accurate dots reuse coefficient scratch, but never G/maps.
            // Order their scalar G writes before the original vector test.
            SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
            skip = !CrossActive(d,tol);
        }
#endif
        // The core-local identity token makes AIC leave B untouched and never
        // read R/flag. The global phase path still needs a materialized R.
        if (skip && !requireIdentity) return false;
        Duplicate(r_, 1.0f, d * d);
        Select(r_, identityMask_, r_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, d * d);
        bool initialActive = false;
        const int32_t pairs = d / 2;
        for (int32_t sweep = 0; sweep < sweeps && !skip; ++sweep) {
            Duplicate(params_[960], 0.0f, pairs);
            for (int32_t round = 0; round < (crossOnly ? d / 2 : d - 1); ++round) {
                if (Angles(d, tol, crossOnly)) {
                    if (crossOnly) {
                        RotateCrossRows(g_, d);
                        RotateCrossRows(r_, d);
                        RotateCrossColumns(d);
                        continue;
                    }
                    RotateRows(trans_, g_, d);
                    RotateRows(rNext_, r_, d);
                    // A second row transform on G^T supplies the right-hand J^T.
                    // This includes all interactions between distinct pivot pairs.
                    Gather(g_, trans_, transposeIdx_, 0, d * d);
                    RotateRows(trans_, g_, d);
                    Gather(g_, trans_, nextTransposeIdx_, 0, d * d);
                    Gather(r_, rNext_, nextRowIdx_, 0, d * d);
                } else {
                    if (crossOnly) {
                        PermuteCrossRows(g_, d);
                        PermuteCrossRows(r_, d);
                        Gather(tmp_, g_, nextTransposeIdx_, 0, d*d/2);
                        Copy(g_[d/2], tmp_, static_cast<uint64_t>(d/2), d,
                             {1,1,static_cast<uint8_t>(d/8),static_cast<uint8_t>(d/16)});
                        continue;
                    }
                    // Identity pivots still advance both schedule coordinates.
                    Gather(trans_, g_, transposeIdx_, 0, d * d);
                    Gather(g_, trans_, nextTransposeIdx_, 0, d * d);
                    Gather(rNext_, r_, nextRowIdx_, 0, d * d);
                    CopyRotationBuffer(r_, rNext_, d * d);
                }
            }
            // Summarize the activity accumulated across all local rounds.
            WholeReduceMax(params_[1024], params_[960], pairs, 1, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            VectorToScalar();
            const bool active = params_.GetValue(1024) > 0.0f;
            if (sweep == 0) initialActive = active;
            if (!active) break;
        }
        // Correct all R row lengths together: one reduction instruction with
        // d repeats, followed by a vector Newton step. No scalar row reads.
        Mul(trans_, r_, r_, d * d);
        WholeReduceSum(params_, trans_, d, d, 1, 1, d / 8);
        Muls(params_, params_, -0.5f, d);
        Adds(params_, params_, 1.5f, d);
        BroadcastRows(g_, params_, d, d);
        Mul(r_, r_, g_, d * d);
        Duplicate(params_[1024], initialActive ? 1.0f : 0.0f, 8);
        SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
        DataCopy(rotations[(static_cast<int64_t>(job) * rotationSlots + rotationSlot) * d * d], r_, d * d);
        DataCopy(flags[static_cast<int64_t>(job) * 8], params_[1024], 8);
        SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_);
        return initialActive;
    }

private:
    __aicore__ inline bool CrossActive(int32_t d, float tol,SparseGramRefinement* refinement = nullptr)
    {
        const int32_t n = d / 2;
        Gather(params_, g_, aIdx_, 0, n);
        Gather(params_[64], g_, bIdx_, 0, n);
        // Check every cross pair with the SAME threshold as RotationThreshold.
        // R has not been initialized; reuse it and existing coefficient/tile
        // scratch. The compact n-by-n result has no padding lanes to reduce.
        BroadcastRows(cos_, params_, n, d);
        Mul(tmp_, params_[64], cos_, static_cast<uint64_t>(n), n,
            {1, 1, 1, static_cast<uint8_t>(n / 8), 0, static_cast<uint8_t>(d / 8)});
        Abs(tmp_, tmp_, n * n); Sqrt(tmp_, tmp_, n * n);
        Muls(tmp_, tmp_, tol, n * n); Adds(tmp_, tmp_, 1e-30f, n * n);
        Abs(r_, g_[n], static_cast<uint64_t>(n), n,
            {1, 1, static_cast<uint8_t>(n / 8), static_cast<uint8_t>(d / 8)});
        // The fused entry consumes this exact threshold and |cross| before
        // either is overwritten by local Jacobi rounds.
        auto residual = refinement ? trans_ : r_;
        Sub(residual, r_, tmp_, n * n);
        ReduceMax(params_[128], residual, tmp2_, n * n, false);
        VectorToScalar();
        return params_.GetValue(128) > 0.0f;
    }
    __aicore__ inline void Prepare(int32_t d, bool crossOnly)
    {
        // Order prior scalar accesses to shared scratch before vector reuse.
        SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
        auto sequence = tmp_, next = tmp_[128];
        rotation_prepare::Templates(sequence, next, tmp2_, activeMask_, d, crossOnly);
        rotation_prepare::Pivots(aIdx_, bIdx_, cIdx_, sequence, tmp2_, d);
        rotation_prepare::Grids(r_, g_, sequence, tmp2_, d);
        Compare(identityMask_, g_, r_, CMPMODE::EQ, d * d);
        Muls(g_, g_, static_cast<float>(d * 4), d * d);
        Muls(r_, r_, 4.0f, d * d);
        Add(trans_, g_, r_, d * d);
        rotation_prepare::Indices(transposeIdx_, trans_, d * d);

        rotation_prepare::Grids(r_, g_, next, tmp2_, d);
        if (crossOnly) {
            // Only Q columns move in cross rounds. Each compact map row
            // addresses next[d/2:d] in the original d-column source row.
            Muls(g_, next[d/2], 4.0f, d/2);
            for (int32_t count = d/2; count < d*d/2; count *= 2)
                Adds(g_[count], g_, static_cast<float>(count * 8), count);
            rotation_prepare::Indices(nextTransposeIdx_, g_, d*d/2);
        } else {
            Muls(g_, g_, static_cast<float>(d * 4), d * d);
            Muls(r_, r_, 4.0f, d * d);
            Add(trans_, g_, r_, d * d);
            rotation_prepare::Indices(nextTransposeIdx_, trans_, d * d);
        }
        Muls(r_, r_, static_cast<float>(d), d * d);
        rotation_prepare::Columns(g_, sequence, d);
        Muls(g_, g_, 4.0f, d * d);
        Add(trans_, r_, g_, d * d);
        rotation_prepare::Indices(nextRowIdx_, trans_, d * d);
        prepared_ = true; preparedCrossOnly_ = crossOnly;
    }
    __aicore__ inline bool Angles(int32_t d, float tol, bool checkActive)
    {
        const int32_t n = d / 2;
        Gather(params_, g_, aIdx_, 0, n);
        Gather(params_[64], g_, bIdx_, 0, n);
        Gather(params_[128], g_, cIdx_, 0, n);
        RotationThreshold(params_, activeMask_, n, tol);
        if (checkActive) {
            WholeReduceMax(params_[1024], params_[896], n, 1, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            VectorToScalar();
            if (params_.GetValue(1024) == 0.0f) return false;
        }
        RotationCoefficients(params_, activeMask_, signMask_, n);
        if (checkActive) {
            // One 8-float block per row, reused across its d lanes.
            Brcb(cos_, params_[704], d/16, {1, 8});
            Brcb(sin_, params_[768], d/16, {1, 8});
            CopyRotationBuffer(cos_[d*4], cos_, d*4);
            CopyRotationBuffer(sin_[d*4], sin_, d*4);
            return true;
        }
        BroadcastRows(cos_, params_[704], n, d);
        BroadcastRows(sin_, params_[768], n, d);
        if (d == 64) {
            CopyRotationBuffer(cos_[2048], cos_, 2048);
            CopyRotationBuffer(sin_[2048], sin_, 2048);
        }
        return true;
    }
    __aicore__ inline void BroadcastRows(LocalTensor<float> dst, LocalTensor<float> src,
                                        int32_t rows, int32_t d)
    {
        Brcb(tmp_, src, rows / 8, {1, 8});
        if (d == 64) {
            Brcb(dst, tmp_, rows, {1, 8});
            return;
        }
        Brcb(broadcast_, tmp_, rows, {1, 8});
        // Broadcast to 64 columns, then compact to 32 columns for block16.
        Copy(dst, broadcast_, static_cast<uint64_t>(d), rows,
             {1, 1, static_cast<uint8_t>(d / 8), 8});
    }
    __aicore__ inline void RotateRows(LocalTensor<float> dst, LocalTensor<float> src, int32_t d)
    {
        // AIV: update the small Gram or accumulated R, never the input panel X.
        // Distinct source/destination matrices remove the trailing row copy,
        // and keep both original halves live until their last multiplication.
        const int32_t n = d * d / 2;
        if (d == 64) {
            // Pair both halves in the multiplies. The two products keep all
            // P/Q inputs live until the final independent Sub and Add.
            Mul(tmp_, src, cos_, 4096);
            Mul(tmp2_, src, sin_, 4096);
            Sub(dst, tmp_, tmp2_[2048], 2048);
            Add(dst[2048], tmp_[2048], tmp2_, 2048);
            return;
        }
        Mul(tmp_, src, cos_, n);
        Mul(tmp2_, src[n], sin_, n);
        Sub(dst, tmp_, tmp2_, n);
        Mul(tmp2_, src, sin_, n);
        Mul(dst[n], src[n], cos_, n);
        Add(dst[n], dst[n], tmp2_, n);
    }
    __aicore__ inline void VectorToScalar()
    { SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_); }

    // The two products preserve both input halves. Store the finished Q
    // rows directly in their next circle positions, avoiding a row Gather.
    __aicore__ inline void RotateCrossRows(LocalTensor<float> matrix, int d)
    {
        const int half=d*d/2;
        const BinaryRepeatParams br{1,1,0,static_cast<uint8_t>(d/8),static_cast<uint8_t>(d/8),1};
        Mul(tmp_, matrix, cos_, static_cast<uint64_t>(d), d, br);
        Mul(tmp2_, matrix, sin_, static_cast<uint64_t>(d), d, br);
        Sub(matrix, tmp_, tmp2_[half], half);
        Add(matrix[half], tmp_[half+d], tmp2_[d], half-d);
        Add(matrix[d*d-d], tmp_[half], tmp2_, d);
    }
    __aicore__ inline void RotateCrossColumns(int d)
    {
        // Right J^T, with coefficients shared by all rows. Row permutation
        // commutes with this transform; no Gram transpose is necessary.
        const auto stride=static_cast<uint8_t>(d/8);
        const uint64_t mask=d/2;
        const BinaryRepeatParams columns{1, 1, 1, stride, stride, 0};
        const BinaryRepeatParams tiles{1, 1, 1, stride, stride, stride};
        Mul(tmp_, g_, params_[704], mask, d, columns);
        Mul(tmp2_, g_[d/2], params_[768], mask, d, columns);
        Sub(tmp_, tmp_, tmp2_, mask, d, tiles);
        Mul(tmp2_, g_, params_[768], mask, d, columns);
        Mul(tmp_[d/2], g_[d/2], params_[704], mask, d, columns);
        Add(tmp_[d/2], tmp_[d/2], tmp2_, mask, d, tiles);
        // Gather only the moving half; P columns retain their coordinates.
        Gather(tmp2_, tmp_, nextTransposeIdx_, 0, d*d/2);
        Copy(g_, tmp_, mask, d, {1, 1, stride, stride});
        Copy(g_[d/2], tmp2_, mask, d, {1, 1, stride, static_cast<uint8_t>(d/16)});
    }
    __aicore__ inline void PermuteCrossRows(LocalTensor<float> matrix, int d)
    {
        const int half=d*d/2;
        CopyRotationBuffer(tmp_, matrix[half], half);
        CopyRotationBuffer(matrix[half], tmp_[d], half-d);
        CopyRotationBuffer(matrix[d*d-d], tmp_, d);
    }

    TBuf<TPosition::VECCALC> buf_;
    LocalTensor<float> g_, r_, trans_, rNext_, tmp_, tmp2_, cos_, sin_, broadcast_, params_;
    LocalTensor<uint32_t> transposeIdx_, nextTransposeIdx_, nextRowIdx_, aIdx_, bIdx_, cIdx_;
    LocalTensor<uint8_t> identityMask_, activeMask_, signMask_;
    int32_t m2v_, v2m2_, v2s_, s2v_, v2m3_, m3v_;
    bool prepared_, preparedCrossOnly_;
};

// Only one Init branch allocates UB in this kernel invocation.
class BlockRotation {
public:
    __aicore__ inline void Init(TPipe* pipe, int32_t d)
    {
        large_ = d == 128;
        if (large_) largeSolver_.Init(pipe);
        else smallSolver_.Init(pipe, d);
    }
    __aicore__ inline LocalTensor<float> Scratch()
    { return large_ ? largeSolver_.Scratch() : smallSolver_.Scratch(); }
    __aicore__ inline bool Run(GlobalTensor<float> gram, GlobalTensor<float> rotations,
                               GlobalTensor<float> flags, int32_t job, int32_t d,
                               int32_t sweeps, float tol, bool crossOnly, bool requireIdentity = true,
                               int32_t rotationSlot = 0, int32_t rotationSlots = 1,
                               SparseGramRefinement* refinement = nullptr,int blockA = 0,int blockB = 0)
    {
        if (large_) return largeSolver_.Run(gram, rotations, flags, job, sweeps, tol, crossOnly,
                                             requireIdentity, rotationSlot, rotationSlots,refinement,blockA,blockB);
        return smallSolver_.Run(gram, rotations, flags, job, d, sweeps, tol, crossOnly,
                                 requireIdentity, rotationSlot, rotationSlots,refinement,blockA,blockB);
    }
private:
    BlockRotationSmall smallSolver_;
    BlockRotation128 largeSolver_;
    bool large_;
};
}
