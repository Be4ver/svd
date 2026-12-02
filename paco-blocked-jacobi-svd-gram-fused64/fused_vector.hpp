#pragma once
#include "fused_common.hpp"
#include "block_rotation.hpp"
#include "sparse_gram_refinement.hpp"
#ifndef SVD_ENABLE_GRAM_REFINEMENT
#define SVD_ENABLE_GRAM_REFINEMENT 1
#endif

namespace blocked_jacobi {
#ifdef __DAV_C220_VEC__
class FusedVector {
public:
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR input, GM_ADDR matrix, GM_ADDR panels,
        GM_ADDR gram, GM_ADDR rotations, GM_ADDR flags, GM_ADDR scales, GM_ADDR status,
        GM_ADDR bout, GM_ADDR sigma, GM_ADDR vt, GM_ADDR identity, GM_ADDR q, GM_ADDR qpanels,
        GM_ADDR qout, GM_ADDR qorder, int rows, int cols, int batch, int block, bool computeU,
        bool accumulateR = false, int workers = 0)
    {
        rows_ = rows; cols_ = cols; batch_ = batch; block_ = block;
        nb_ = ((rows + block - 1) / block + 1) / 2 * 2;
        if (nb_ < 2) nb_ = 2;
        rp_ = nb_ * block; cp_ = (cols + 31) / 32 * 32;
        d_ = 2 * block; np_ = nb_ / 2;
        cid_ = GetBlockIdx(); cores_ = workers ? workers : GetBlockNum() * 2;
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matrix));
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(panels));
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gram));
        r_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rotations));
        f_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(flags));
        scales_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
        status_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status));
        bout_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bout));
        sigma_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
        vt_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vt));
        computeU_ = computeU;
        accumulateR_ = accumulateR;
        if (computeU_) {
            identity_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(identity));
            q_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q));
            qx_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qpanels));
            qout_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qout));
            qorder_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(qorder));
        }
        rotation_.Init(pipe, d_);
        // Pre/postprocessing reuses the eigensolver storage between calls to
        // Parameters(). At <=4096 preserve the original layout. Larger rows
        // need only a 32-float reduction result, and Q DMA can reuse the dead
        // input row. The largest layout is (2*8192+48+3*8192)*4 = 164032 B.
        const int ra = (rows_ + 7) / 8 * 8;
        row_ = rotation_.Scratch(); work_ = row_[cp_]; temp_ = row_[2 * cp_];
        const bool large = cp_ > 4096 || rp_ > 4096;
        const int normOffset = large ? 2 * cp_ + 48 : 3 * cp_;
        // ctrl is used during sweeps: unlike norms/sort it must stay below
        // the immutable rotation maps at 128 KiB, for every block size.
        const int controlOffset = large ? 2 * cp_ + 32 : normOffset + 3 * ra;
        norms_ = row_[normOffset]; sorted_ = norms_[ra];
        perm_ = row_.ReinterpretCast<int32_t>()[normOffset + 2 * ra];
        ctrl_ = row_.ReinterpretCast<int32_t>()[controlOffset];
        scaleBuf_ = row_[controlOffset + 8];
        // Q DMA runs before norms are formed or after sigma/Vt/Q_order are
        // committed. Large rows can therefore reuse the dead row workspace;
        // preserve the separate DMA row for the old small-shape layout.
        qrow_ = large ? row_ : row_[3 * cp_ + 3 * ra + 16];
        m2s_ = pipe->FetchEventID(HardEvent::MTE2_S);
        m2v_ = pipe->FetchEventID(HardEvent::MTE2_V);
        v2s_ = pipe->FetchEventID(HardEvent::V_S);
        s2v_ = pipe->FetchEventID(HardEvent::S_V);
        v2m3_ = pipe->FetchEventID(HardEvent::V_MTE3);
        s2m3_ = pipe->FetchEventID(HardEvent::S_MTE3);
        m3s_ = pipe->FetchEventID(HardEvent::MTE3_S);
        m3v_ = pipe->FetchEventID(HardEvent::MTE3_V);
        m3m2_ = pipe->FetchEventID(HardEvent::MTE3_MTE2);
        v2m2_ = pipe->FetchEventID(HardEvent::V_MTE2);
        s2m2_ = pipe->FetchEventID(HardEvent::S_MTE2);
        if (SVD_ENABLE_GRAM_REFINEMENT || SVD_PROFILE_GRAM_REFINEMENT) refinement_.Init(b_,g_,row_,cp_,rp_,nb_,
            {m2s_,m2v_,v2s_,s2v_,s2m3_,m3s_,m3m2_,v2m2_,s2m2_},np_,block_);
#if SVD_PROFILE_GRAM_REFINEMENT
        solverCalls_=solverTicks_=0;
#endif
        for (int slot = 0; slot < 2; ++slot) {
            packReady_[slot] = pipe->FetchEventID(HardEvent::MTE2_MTE3);
            packFree_[slot] = pipe->FetchEventID(HardEvent::MTE3_MTE2);
            copyReady_[slot] = pipe->FetchEventID(HardEvent::MTE2_V);
            copyOutput_[slot] = pipe->FetchEventID(HardEvent::V_MTE3);
        }
    }

    __aicore__ inline void Initialize()
    {
        for (int m = cid_; m < batch_; m += cores_) {
            float scale = 0.0f;
            for (int i = 0; i < rows_; ++i) {
                LoadRaw(m, i);
                Abs(work_, row_, cp_);
                ReduceMax(temp_, work_, row_, cp_, false);
                V2S();
                const float value = temp_.GetValue(0);
                if (value > scale) scale = value;
            }
            if (scale == 0.0f) scale = 1.0f;
            scaleBuf_.SetValue(0, scale);
            S2M3(); DataCopy(scales_[m * 8], scaleBuf_, 8); M3S();
            // Two powers-of-two stages keep the reciprocal representable.
            const float pre = scale < 1e-20f ? 18446744073709551616.0f :
                              (scale > 1e20f ? 5.421010862427522e-20f : 1.0f);
            const float inverse = 1.0f / (scale * pre);
            if (cols_ == cp_ && rows_ == rp_) {
                ScaleRowsAligned(a_, b_, static_cast<int64_t>(m) * rows_ * cp_,
                    static_cast<int64_t>(m) * rp_ * cp_, rows_, pre, inverse, true);
            } else for (int i = 0; i < rp_; ++i) {
                if (i < rows_) LoadRaw(m, i);
                else { S2V(); Duplicate(row_, 0.0f, cp_); }
                Muls(row_, row_, pre, cp_);
                Muls(row_, row_, inverse, cp_);
                Store(b_, (static_cast<int64_t>(m) * rp_ + i) * cp_, cp_);
            }
            if (computeU_) {
                // Reset from the immutable uploaded identity on every launch.
                // Q is never scaled: only the same orthogonal R acts on B/Q.
                for (int i = 0; i < rp_; ++i)
                    CopyQRow(identity_, static_cast<int64_t>(i) * rp_, q_,
                        (static_cast<int64_t>(m) * rp_ + i) * rp_, rp_);
            }
        }
    }

    __aicore__ inline void Pack(int round)
    {
        PackMatrix(round, b_, x_, cp_);
        if (computeU_) PackMatrix(round, q_, qx_, rp_);
    }

    __aicore__ inline void PackMatrix(int round,
        GlobalTensor<float> matrix, GlobalTensor<float> panels, int width)
    {
        const int packRows = width > 4096 ? 2 : 4;
        // Reuse the eigensolver's first 128 KiB as two DMA buffers.
        // All supported blocks are multiples of four, so a tile never crosses
        // a block boundary. No vector arithmetic is needed for this GM copy.
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        for (int slot = 0; slot < 2; ++slot)
            SetFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
        int slot = 0;
        for (int task = cid_; task < batch_ * rp_ / packRows; task += cores_, slot ^= 1) {
            const int row = task * packRows;
            const int job = row / d_, i = row % d_, m = job / np_, pair = job % np_;
            const int rb = PairBlock(pair, i / block_, round, nb_);
            auto buffer = row_[slot * packRows * width];
            WaitFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
            DataCopy(buffer,
                matrix[(static_cast<int64_t>(m) * rp_ + rb * block_ + i % block_) * width],
                packRows * width);
            SetFlag<HardEvent::MTE2_MTE3>(packReady_[slot]);
            WaitFlag<HardEvent::MTE2_MTE3>(packReady_[slot]);
            DataCopy(panels[static_cast<int64_t>(row) * width], buffer, packRows * width);
            SetFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
        }
        // Balance both flags even on idle cores; drain before reusing G/R.
        for (int buffer = 0; buffer < 2; ++buffer)
            WaitFlag<HardEvent::MTE3_MTE2>(packFree_[buffer]);
    }

    __aicore__ inline bool Parameters(int begin, int end, int localSweeps, float tol, bool crossOnly)
    {
        M3M2();
        bool active = false;
        for (int job = begin + cid_; job < end; job += cores_)
            if (rotation_.Run(g_, r_, f_, job, d_, localSweeps, tol, crossOnly)) active = true;
        return active;
    }

    __aicore__ inline void AcquireInputs()
    { SetFlag<HardEvent::S_MTE2>(s2m2_); WaitFlag<HardEvent::S_MTE2>(s2m2_); }

    __aicore__ inline void ReleaseOutputs() { M3S(); }

    __aicore__ inline void PackJob(int job, int round)
    {
        AcquireInputs();
        PackMatrixJob(job, round, b_, x_, cp_);
        ReleaseOutputs();
    }

    __aicore__ inline void PackMatrixJob(int job, int round,
        GlobalTensor<float> matrix, GlobalTensor<float> panels, int width)
    {
        const int packRows = width > 4096 ? 2 : 4;
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        for (int slot = 0; slot < 2; ++slot)
            SetFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
        const int m = job / np_, pair = job % np_;
        int slot = 0;
        for (int i = 0; i < d_; i += packRows, slot ^= 1) {
            const int rb = PairBlock(pair, i / block_, round, nb_);
            auto buffer = row_[slot * packRows * width];
            WaitFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
            DataCopy(buffer, matrix[(static_cast<int64_t>(m) * rp_ + rb * block_ + i % block_) * width], packRows * width);
            SetFlag<HardEvent::MTE2_MTE3>(packReady_[slot]);
            WaitFlag<HardEvent::MTE2_MTE3>(packReady_[slot]);
            DataCopy(panels[(static_cast<int64_t>(job) * d_ + i) * width], buffer, packRows * width);
            SetFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
        }
        for (int slot = 0; slot < 2; ++slot)
            WaitFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
    }

    __aicore__ inline bool ParametersJob(int job, int localSweeps, float tol, bool crossOnly, int epoch,
                                        bool requireIdentity = false)
    {
        AcquireInputs();
        const int slots = accumulateR_ ? 4 : computeU_ ? 2 : 1;
        const int slot = accumulateR_ ? (epoch % (nb_ - 1)) & 3 : computeU_ ? epoch & 1 : 0;
        const bool fused = SVD_ENABLE_GRAM_REFINEMENT && SVD_FUSE_GRAM_REFINEMENT &&
            (block_!=64 || cp_>=1024) && crossOnly && !accumulateR_;
        const int round=epoch%(nb_-1), pair=job%np_;
#if SVD_PROFILE_GRAM_REFINEMENT
        uint64_t start=GetSystemCycle(),refineBefore=refinement_.TotalTicks(); ++solverCalls_;
#endif
        bool active = rotation_.Run(g_, r_, f_, job, d_, localSweeps, tol, crossOnly,
            requireIdentity || accumulateR_, slot, slots, fused ? &refinement_ : nullptr,
            fused ? PairBlock(pair,0,round,nb_) : 0,fused ? PairBlock(pair,1,round,nb_) : 0);
#if SVD_PROFILE_GRAM_REFINEMENT
        ReleaseOutputs();
        solverTicks_+=GetSystemCycle()-start-(refinement_.TotalTicks()-refineBefore);
#endif
        if (SVD_ENABLE_GRAM_REFINEMENT && !fused && active && crossOnly && !accumulateR_) {
            if (refinement_.Run(job,PairBlock(pair,0,round,nb_),PairBlock(pair,1,round,nb_),tol)) {
#if SVD_PROFILE_GRAM_REFINEMENT
                start=GetSystemCycle(); ++solverCalls_;
#endif
                active=rotation_.Run(g_,r_,f_,job,d_,localSweeps,tol,crossOnly,
                                     requireIdentity,slot,slots);
#if SVD_PROFILE_GRAM_REFINEMENT
                ReleaseOutputs();
                solverTicks_+=GetSystemCycle()-start;
#endif
            }
        }
        ReleaseOutputs();
        return active;
    }

    __aicore__ inline void PublishActive(bool active, int sweep)
    {
        ctrl_.SetValue(0, active ? 1 : 0);
        ctrl_.SetValue(1, sweep);
#if SVD_PROFILE_GRAM_REFINEMENT
        const uint64_t values[6]={refinement_.Calls(),refinement_.Dots(),refinement_.TotalTicks(),
            refinement_.DotTicks(),solverCalls_,solverTicks_};
        for(int i=0;i<6;++i) ctrl_.SetValue(i+2,static_cast<int32_t>(
            values[i]>=0xffffffffULL ? 0xffffffffU : static_cast<uint32_t>(values[i])));
#endif
        S2M3(); DataCopy(status_[cid_ * 8], ctrl_, 8); M3S();
    }

    __aicore__ inline void ReduceConvergence(int sweeps)
    {
        if (cid_ != 0) return;
        bool active = false;
        for (int core = 0; core < cores_; ++core) {
            // Each AIV publishes its active bit and epoch in one 32B DMA.
            // MTE2 observes GM directly. No whole-device barrier is needed
            // before this reduction; the following barrier also drains AIC Q.
            do { DataCopy(ctrl_, status_[core * 8], 8); M2S(); }
            while (ctrl_.GetValue(1) != sweeps);
            if (ctrl_.GetValue(0) != 0) active = true;
        }
        ctrl_.SetValue(0, sweeps); ctrl_.SetValue(1, active ? 0 : 1);
        ctrl_.SetValue(2, 0);
        S2M3(); DataCopy(status_[cores_ * 8], ctrl_, 8); M3S();
    }

    __aicore__ inline bool Converged()
    {
        DataCopy(ctrl_, status_[cores_ * 8], 8); M2S();
        return ctrl_.GetValue(1) != 0;
    }

    __aicore__ inline void SelectAccumulatedQ(int completedSweeps)
    {
        if ((completedSweeps * (nb_ / 2)) & 1) q_ = qx_;
    }

    __aicore__ inline int CompletedSweeps()
    {
        DataCopy(ctrl_, status_[cores_ * 8], 8); M2S();
        return ctrl_.GetValue(0);
    }

    __aicore__ inline void Finalize()
    {
        const int rank = rows_ < cols_ ? rows_ : cols_;
        for (int m = cid_; m < batch_; m += cores_) {
            DataCopy(scaleBuf_, scales_[m * 8], 8); M2S();
            const float scale = scaleBuf_.GetValue(0);
            for (int i = 0; i < rows_; ++i) {
                Load(b_, (static_cast<int64_t>(m) * rp_ + i) * cp_);
                Mul(work_, row_, row_, cp_);
                ReduceSum(temp_, work_, row_, cp_);
                V2S();
                const float v = temp_.GetValue(0);
                norms_.SetValue(i, sqrt(v > 0 ? v : 0.0f));
                perm_.SetValue(i, i);
            }
            // Min-heap sort gives descending indices in O(rows*log(rows)).
            // B_rot preserves the unsorted row order.
            for (int root = rows_ / 2 - 1; root >= 0; --root) SiftDown(root, rows_);
            for (int end = rows_ - 1; end > 0; --end) {
                const int saved = perm_.GetValue(0);
                perm_.SetValue(0, perm_.GetValue(end)); perm_.SetValue(end, saved);
                SiftDown(0, end);
            }
            const float largest = norms_.GetValue(perm_.GetValue(0));
            for (int k = 0; k < rank; ++k) {
                const int i = perm_.GetValue(k);
                const float norm = norms_.GetValue(i);
                sorted_.SetValue(k, norm * scale);
                Load(b_, (static_cast<int64_t>(m) * rp_ + i) * cp_);
                if (norm > 1e-6f * (largest > 1e-30f ? largest : 1e-30f))
                    Muls(row_, row_, 1.0f / norm, cp_);
                else Duplicate(row_, 0.0f, cp_);
                Store(vt_, (static_cast<int64_t>(m) * rank + k) * cols_, cols_);
            }
            S2M3();
            DataCopyExtParams out{1, static_cast<uint32_t>(rank * sizeof(float)), 0, 0, 0};
            DataCopyPad(sigma_[static_cast<int64_t>(m) * rank], sorted_, out); M3S();
            if (cols_ == cp_) {
                ScaleRowsAligned(b_, bout_, static_cast<int64_t>(m) * rp_ * cp_,
                    static_cast<int64_t>(m) * rows_ * cp_, rows_, 1.0f, scale, false);
            } else for (int i = 0; i < rows_; ++i) {
                Load(b_, (static_cast<int64_t>(m) * rp_ + i) * cp_);
                Muls(row_, row_, scale, cp_);
                Store(bout_, (static_cast<int64_t>(m) * rows_ + i) * cols_, cols_);
            }
            if (computeU_) {
                // Q itself keeps B_rot's original row order.
                S2M3();
                DataCopyExtParams indices{1, static_cast<uint32_t>(rank * sizeof(int32_t)), 0, 0, 0};
                DataCopyPad(qorder_[static_cast<int64_t>(m) * rank], perm_, indices); M3S();
                for (int i = 0; i < rows_; ++i)
                    CopyQRow(q_, (static_cast<int64_t>(m) * rp_ + i) * rp_, qout_,
                        (static_cast<int64_t>(m) * rows_ + i) * rows_, rows_);
            }
        }
        if (cid_ == 0) {
            DataCopy(ctrl_, status_[cores_ * 8], 8); M2S();
            ctrl_.SetValue(2, kDone);
            S2M3(); DataCopy(status_[cores_ * 8], ctrl_, 8); M3S();
        }
    }

private:
    __aicore__ inline void CopyQRow(GlobalTensor<float> src, int64_t srcOffset,
        GlobalTensor<float> dst, int64_t dstOffset, int count)
    {
        M3M2(); DataCopy(qrow_, src[srcOffset], rp_); M2V();
        V2M3();
        DataCopyExtParams out{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        DataCopyPad(dst[dstOffset], qrow_, out); M3V();
    }

    __aicore__ inline void ScaleRowsAligned(GlobalTensor<float> src, GlobalTensor<float> dst,
        int64_t srcOffset, int64_t dstOffset, int count, float pre, float scale, bool twoStage)
    {
        // Two rows of the existing scratch, with no additional UB allocation.
        // Free(slot): MTE3 has finished reading it before MTE2 overwrites it.
        // Ready(slot): MTE2 -> Vector; Output(slot): Vector -> MTE3.
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        for (int slot = 0; slot < 2; ++slot)
            SetFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
        for (int i = 0; i < count; ++i) {
            const int slot = i & 1;
            auto buffer = row_[slot * cp_];
            WaitFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
            DataCopy(buffer, src[srcOffset + static_cast<int64_t>(i) * cp_], cp_);
            SetFlag<HardEvent::MTE2_V>(copyReady_[slot]);
            WaitFlag<HardEvent::MTE2_V>(copyReady_[slot]);
            if (twoStage) Muls(buffer, buffer, pre, cp_);
            Muls(buffer, buffer, scale, cp_);
            SetFlag<HardEvent::V_MTE3>(copyOutput_[slot]);
            WaitFlag<HardEvent::V_MTE3>(copyOutput_[slot]);
            DataCopy(dst[dstOffset + static_cast<int64_t>(i) * cp_], buffer, cp_);
            SetFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
        }
        for (int slot = 0; slot < 2; ++slot)
            WaitFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
        M3V(); M3S();
    }
    __aicore__ inline void SiftDown(int root, int count)
    {
        const int saved = perm_.GetValue(root);
        const float value = norms_.GetValue(saved);
        while (2 * root + 1 < count) {
            int child = 2 * root + 1;
            if (child + 1 < count && norms_.GetValue(perm_.GetValue(child + 1)) < norms_.GetValue(perm_.GetValue(child))) ++child;
            const int next = perm_.GetValue(child);
            if (norms_.GetValue(next) >= value) break;
            perm_.SetValue(root, next); root = child;
        }
        perm_.SetValue(root, saved);
    }
    __aicore__ inline void LoadRaw(int m, int i)
    {
        M3M2();
        S2V(); Duplicate(row_, 0.0f, cp_);
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        // The full destination row was zeroed, including padding beyond 32B.
        DataCopyExtParams in{1, static_cast<uint32_t>(cols_ * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{true, 0, static_cast<uint8_t>((8 - cols_ % 8) % 8), 0};
        DataCopyPad(row_, a_[(static_cast<int64_t>(m) * rows_ + i) * cols_], in, pad);
        M2V();
    }
    __aicore__ inline void Load(GlobalTensor<float> src, int64_t offset)
    { M3M2(); DataCopy(row_, src[offset], cp_); M2V(); }
    __aicore__ inline void Store(GlobalTensor<float> dst, int64_t offset, int count)
    {
        V2M3();
        DataCopyExtParams out{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        DataCopyPad(dst[offset], row_, out); M3V();
    }
    __aicore__ inline void M2S() { SetFlag<HardEvent::MTE2_S>(m2s_); WaitFlag<HardEvent::MTE2_S>(m2s_); }
    __aicore__ inline void M2V() { SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_); }
    __aicore__ inline void V2S() { SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_); }
    __aicore__ inline void S2V() { SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_); }
    __aicore__ inline void V2M3() { SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_); }
    __aicore__ inline void S2M3() { SetFlag<HardEvent::S_MTE3>(s2m3_); WaitFlag<HardEvent::S_MTE3>(s2m3_); }
    __aicore__ inline void M3S() { SetFlag<HardEvent::MTE3_S>(m3s_); WaitFlag<HardEvent::MTE3_S>(m3s_); }
    __aicore__ inline void M3V() { SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_); }
    __aicore__ inline void M3M2() { SetFlag<HardEvent::MTE3_MTE2>(m3m2_); WaitFlag<HardEvent::MTE3_MTE2>(m3m2_); }
    GlobalTensor<float> a_, b_, x_, g_, r_, f_, scales_, bout_, sigma_, vt_;
    GlobalTensor<float> identity_, q_, qx_, qout_;
    GlobalTensor<int32_t> status_, qorder_;
    bool computeU_, accumulateR_;
    LocalTensor<float> row_, work_, temp_, norms_, sorted_, scaleBuf_, qrow_;
    LocalTensor<int32_t> perm_, ctrl_;
    BlockRotation rotation_;
    SparseGramRefinement refinement_;
    int rows_, cols_, batch_, block_, nb_, rp_, cp_, d_, np_, cid_, cores_;
    int m2s_, m2v_, v2s_, s2v_, v2m3_, s2m3_, m3s_, m3v_, m3m2_, v2m2_, s2m2_;
    int packReady_[2], packFree_[2];
    int copyReady_[2], copyOutput_[2];
#if SVD_PROFILE_GRAM_REFINEMENT
    uint64_t solverCalls_,solverTicks_;
#endif
};
#endif
}
