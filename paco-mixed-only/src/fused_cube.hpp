#pragma once
#include "fused_common.hpp"
#include "paco_gemm.hpp"

namespace blocked_jacobi {
#ifdef __DAV_C220_CUBE__
template<typename T>
class FusedCube {
public:
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR matrix, GM_ADDR panels,
        GM_ADDR gram, GM_ADDR rotations, GM_ADDR q, GM_ADDR qpanels,
        int block, int nb, int cp, bool computeU, bool gramL0c,
        GM_ADDR accum, bool accumulateR = false, int groups = 0, bool balanceHalf = false)
    {
        balanceHalf_ = balanceHalf;
        block_ = block; nb_ = nb; cp_ = cp;
        groups_ = groups ? groups : GetBlockNum();
        accum_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(accum));
        d_ = 2 * block; np_ = nb / 2; rp_ = nb * block;
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(matrix));
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(panels));
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gram));
        r_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rotations));
        computeU_ = computeU; gramL0c_ = gramL0c;
        accumulateR_ = accumulateR;
        if (computeU_) {
            q_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(q));
            qx_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qpanels));
        }
        mm_.Init(pipe);
        fixs_ = pipe->FetchEventID(HardEvent::FIX_S);
        sm2_ = pipe->FetchEventID(HardEvent::S_MTE2);
    }

    __aicore__ inline void AcquireInputs()
    { SetFlag<HardEvent::S_MTE2>(sm2_); WaitFlag<HardEvent::S_MTE2>(sm2_); }

    __aicore__ inline void ReleaseOutputs()
    { SetFlag<HardEvent::FIX_S>(fixs_); WaitFlag<HardEvent::FIX_S>(fixs_); }

    __aicore__ inline void GramJob(PairTask task, int scratch, int plane, bool cross)
    {
        AcquireInputs();
        const int m = task.job / np_;
        auto b = b_[static_cast<int64_t>(m) * rp_ * cp_];
        auto g = g_[static_cast<int64_t>(scratch) * d_ * d_];
        mm_.SetMatrix(b, b, g, d_, cp_);
        mm_.SetPairedGramRows(block_, task.a * block_, task.b * block_);
        if (gramL0c_) {
            // GlobalTensor g starts at the worker's private slot.
            const int offset=plane ? plane-scratch*d_*d_ : 0;
            mm_.ProcessResidentPairedGram(d_, cp_, offset, cross);
        } else {
            for (int k = 0; k < cp_; k += 128) {
                const int nk = cp_ - k < 128 ? cp_ - k : 128;
                mm_.Process(k, k, 0, d_, d_, nk, true, k > 0);
            }
        }
        ReleaseOutputs();
    }

    __aicore__ inline void ApplyJob(int job, int round)
    {
        AcquireInputs();
        ApplyMatrixJob(job, round, b_, x_, cp_);
        ReleaseOutputs();
    }

    __aicore__ inline bool ComputesQ() { return computeU_; }

    __aicore__ inline void ApplyBJob(PairTask task, PairScratch scratch)
    {
        AcquireInputs();
        const int m = task.job / np_;
        auto b = b_[static_cast<int64_t>(m) * rp_ * cp_];
        const int slots=accumulateR_ ? 4 : computeU_ ? 2 : 1;
        const int slot=accumulateR_ ? task.round & 3 : computeU_ ? scratch.phase & 1 : 0;
        auto r = r_[(static_cast<int64_t>(scratch.index) * slots + slot) * (balanceHalf_ ? 2 : 1) * d_ * d_];
        mm_.SetMatrix(r, b, b, cp_, d_);
        // A full paired column tile reaches L1 before either output block
        // is stored, so in-place B rotation never rereads overwritten rows.
        mm_.SetPairedRows(block_, task.a * block_, task.b * block_);
        mm_.ProcessResidentPairedRotation(d_, cp_);
        ReleaseOutputs();
    }

    __aicore__ inline void ApplyBQJob(PairTask task, PairScratch scratch)
    {
        if (balanceHalf_) {
            ApplyBJob(task, scratch);
            UpdateQJob(task, scratch);
            return;
        }
        AcquireInputs();
        const int m = task.job / np_;
        const int row0 = task.a * block_, row1 = task.b * block_;
        auto b = b_[static_cast<int64_t>(m) * rp_ * cp_];
        auto q = q_[static_cast<int64_t>(m) * rp_ * rp_];
        const int slot = scratch.phase & 1;
        auto r = r_[(static_cast<int64_t>(scratch.index) * 2 + slot) * d_ * d_];
        mm_.ProcessResidentPairedRotationBQ(r, b, q, block_, row0, row1, d_, cp_, rp_);
        ReleaseOutputs();
    }

    __aicore__ inline void UpdateQJob(PairTask task, PairScratch scratch)
    {
        AcquireInputs();
        const int m = task.job / np_;
        const int row0 = task.a * block_, row1 = task.b * block_;
        const int64_t rotation = static_cast<int64_t>(scratch.index) * 2 + (scratch.phase & 1);
        auto r = r_[(balanceHalf_ ? 2 * rotation + 1 : rotation) * d_ * d_];
        auto q = q_[static_cast<int64_t>(m) * rp_ * rp_];
        mm_.SetMatrix(r, q, q, rp_, d_);
        mm_.SetPairedRows(block_, row0, row1);
        mm_.ProcessResidentPairedRotation(d_, rp_);
        ReleaseOutputs();
    }

    // Only Q is delayed. The B/Gram path uses exactly its original R and
    // circle order. For output pair (a,b) of round r+1, find the two round-r
    // pairs containing a and b. S0=R2[:,0:block]*R1a[a-half,:],
    // S1=R2[:,block:d]*R1b[b-half,:], then Qdst[a,b]=[S0 S1]*Qsrc.
    __aicore__ inline void UpdateAccumulatedQJob(int job, int firstRound, int sweep) {
        if constexpr (sizeof(T) == sizeof(float)) {
        AcquireInputs();
        const int m=job/np_, pair=job%np_, stage=firstRound/2;
        const int last=firstRound+1<nb_-1 ? firstRound+1 : firstRound;
        const int parity=(sweep*np_+stage)&1;
        const int64_t base=static_cast<int64_t>(m)*rp_*rp_;
        auto src=parity ? qx_[base] : q_[base];
        auto dst=parity ? q_[base] : qx_[base];
        const int a=PairBlock(pair,0,last, nb_), b=PairBlock(pair,1,last, nb_);
        auto r2=r_[(static_cast<int64_t>(job)*4+(last&3))*d_*d_];
        if (last==firstRound) {
            mm_.SetMatrix(r2,src,dst,rp_,d_);
            mm_.SetPairedRows(block_,a*block_,b*block_);
            mm_.ProcessResidentPairedRotation(d_,rp_);
        } else {
            auto s=accum_[static_cast<int64_t>(job)*2*d_*d_];
            int rows[4];
            for (int half=0; half<2; ++half) {
                const int coord=PairCoordinate(half==0 ? a : b,firstRound,nb_);
                const int previousJob=m*np_+coord/2;
                auto r1=r_[(static_cast<int64_t>(previousJob)*4+(firstRound&3))*d_*d_];
                // Each compact product has row stride d on both operands
                // and destination. Original GEMM Process is unchanged.
                mm_.SetMatrix(r2,r1,s[half*d_*d_],d_,block_,d_);
                mm_.Process(half*block_,(coord&1)*block_*d_,0,d_,d_,block_,false,false);
                rows[2*half]=PairBlock(coord/2,0,firstRound, nb_)*block_;
                rows[2*half+1]=PairBlock(coord/2,1,firstRound, nb_)*block_;
            }
            ReleaseOutputs(); AcquireInputs();
            mm_.SetMatrix(s,src,dst,rp_,2*d_);
            mm_.ProcessComposedPairedRotation(block_,rows,a*block_,b*block_,rp_);
        }
        ReleaseOutputs();
        }
    }

    __aicore__ inline void ApplyMatrixJob(int job, int round,
        GlobalTensor<T> matrix, GlobalTensor<T> panels, int width,
        int rotationSlot = 0, int rotationSlots = 1)
    {
        const int m = job / np_, pair = job % np_;
        auto r = r_[(static_cast<int64_t>(job) * rotationSlots + rotationSlot) * d_ * d_];
        auto x = panels[static_cast<int64_t>(job) * d_ * width];
        auto b = matrix[static_cast<int64_t>(m) * rp_ * width];
        mm_.SetMatrix(r, x, b, width, d_);
        for (int half = 0; half < 2; ++half) {
            const int rb = PairBlock(pair, half, round, nb_);
            for (int col = 0; col < width; col += 128) {
                const int nc = width - col < 128 ? width - col : 128;
                mm_.Process(half * block_ * d_, col, rb * block_ * width + col,
                            block_, nc, d_, false, false);
            }
        }
    }

    __aicore__ inline void Gram(int begin, int end)
    {
        for (int local = GetBlockIdx(); local < end - begin; local += groups_) {
            const int job = begin + local;
            auto x = x_[static_cast<int64_t>(job) * d_ * cp_];
            auto g = g_[static_cast<int64_t>(job) * d_ * d_];
            mm_.SetMatrix(x, x, g, d_, cp_);
            // One AIC owns this Gram. Queue events protect buffer reuse and
            // M -> FIX dependencies; the phase barrier publishes G to AIVs.
            if (gramL0c_) {
                // Packed panels have adjacent row halves. Reuse the same
                // single-input path and publish once after the full K sum.
                mm_.SetPairedGramRows(block_, 0, block_);
                mm_.ProcessResidentPairedGram(d_, cp_);
            } else {
                // AtomicAdd sums independent 128-column partial results.
                for (int k = 0; k < cp_; k += 128) {
                    const int nk = cp_ - k < 128 ? cp_ - k : 128;
                    mm_.Process(k, k, 0, d_, d_, nk, true, k > 0);
                }
            }
        }
    }

    __aicore__ inline void Apply(int begin, int end, int round)
    {
        ApplyMatrix(begin, end, round, b_, x_, cp_);
        if (computeU_) ApplyMatrix(begin, end, round, q_, qx_, rp_);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ApplyMatrix(int begin, int end, int round,
        GlobalTensor<T> matrix, GlobalTensor<T> panels, int width)
    {
        const int nt = (width + 127) / 128;
        for (int task = GetBlockIdx(); task < (end - begin) * 2 * nt; task += groups_) {
            const int job = begin + task / (2 * nt);
            const int half = (task / nt) % 2, col = (task % nt) * 128;
            const int m = job / np_, pair = job % np_;
            const int rb = PairBlock(pair, half, round, nb_);
            auto r = r_[static_cast<int64_t>(job) * d_ * d_];
            auto x = panels[static_cast<int64_t>(job) * d_ * width];
            auto b = matrix[static_cast<int64_t>(m) * rp_ * width];
            mm_.SetMatrix(r, x, b, width, d_);
            const int nc = width - col < 128 ? width - col : 128;
            mm_.Process(half * block_ * d_, col, rb * block_ * width + col,
                        block_, nc, d_, false, false);
        }
    }

private:
    MatmulCustom<T, T, float> mm_;
    GlobalTensor<T> b_, x_, r_, q_, qx_;
    GlobalTensor<float> g_, accum_;
    bool balanceHalf_ = false;
    bool computeU_, gramL0c_, accumulateR_;
    int block_, nb_, cp_, d_, np_, rp_, groups_;
    int fixs_, sm2_;
};
#endif
}
