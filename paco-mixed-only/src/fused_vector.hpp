#pragma once
#include "fused_common.hpp"
#include "block_rotation.hpp"
#include "fused_vector_partition.hpp"
#include "sparse_gram_refinement.hpp"
#include "sort_partition.hpp"
#include "small_vt_policy.hpp"
#include "mixed_stage1_stop.hpp"
#include "rank_output_policy.hpp"
#ifndef SVD_ENABLE_GRAM_REFINEMENT
#define SVD_ENABLE_GRAM_REFINEMENT 1
#endif

namespace blocked_jacobi {
#ifdef __DAV_C220_VEC__
template<typename T>
class FusedVector {
public:
    __aicore__ inline void Init(TPipe* pipe, GM_ADDR input, GM_ADDR matrix, GM_ADDR panels,
        GM_ADDR gram, GM_ADDR rotations, GM_ADDR flags, GM_ADDR scales, GM_ADDR status,
        GM_ADDR bout, GM_ADDR sigma, GM_ADDR vt, GM_ADDR identity, GM_ADDR q, GM_ADDR qpanels,
        GM_ADDR qout, GM_ADDR qorder, int rows, int cols, int batch, int block, bool computeU,
        bool accumulateR = false, int workers = 0, int prepostWorkers = 0,
        bool preserveSmallVt = false, bool balanceHalf = false, bool reuseOutputNorms = false)
    {
        rows_ = rows; cols_ = cols; batch_ = batch; block_ = block;
        nb_ = ((rows + block - 1) / block + 1) / 2 * 2;
        if (nb_ < 2) nb_ = 2;
        rp_ = nb_ * block; cp_ = (cols + 31) / 32 * 32;
        d_ = 2 * block; np_ = nb_ / 2;
        cid_ = GetBlockIdx(); cores_ = workers ? workers : GetBlockNum() * 2;
        prepostCores_ = prepostWorkers ? prepostWorkers : cores_;
        a_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        b_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(matrix));
        x_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(panels));
        g_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(gram));
        r_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(rotations));
        sortScratch_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rotations));
        f_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(flags));
        scales_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scales));
        status_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status));
        bout_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bout));
        sigma_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
        computeVt_ = vt != nullptr;
        reuseOutputNorms_ = SVD_REUSE_OUTPUT_NORMS && reuseOutputNorms;
        if (computeVt_) vt_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(vt));
        computeU_ = computeU;
        accumulateR_ = accumulateR;
        balanceHalf_ = balanceHalf;
        preserveSmallVt_ = preserveSmallVt || balanceHalf;
        packedR_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rotations));
        hasInitQ_ = computeU && sizeof(T)==sizeof(float) && identity!=nullptr;
        if(hasInitQ_) initQ_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(identity));
        if (computeU_) {
            q_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(q));
            qx_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(qpanels));
            qout_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qout));
        }
        // When U/order is requested, publish the compact order output. With
        // computeU disabled, sigma is dead until FinalizeRankOutputs and can
        // hold the temporary permutation without a second rank-sized buffer.
        qorder_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(computeU ? qorder : sigma));
        rotation_.Init(pipe, d_);
        // Pre/postprocessing reuses the eigensolver storage between calls to
        // Parameters(). At <=4096 preserve the original layout. Larger rows
        // need only a 32-float reduction result, and Q DMA can reuse the dead
        // input row. The largest layout is (2*8192+48+3*8192)*4 = 164032 B.
        // Large square support is opt-in. Norm output and rank positions
        // have identical lane ownership. Each of the three records needs
        // ceil(N/40) entries, padded to eight, instead of N. The scalar
        // heap sort temporarily borrows the two dead input rows.
        const int ra = CompactRanks() ? ((rows_+39)/40+7)/8*8 : (rows_ + 7) / 8 * 8;
        ra_ = ra;
        row_ = rotation_.Scratch(); work_ = row_[cp_]; temp_ = row_[2 * cp_];
        const bool large = cp_ > 4096 || rp_ > 4096 || CompactRanks();
        const int normOffset = large ? 2 * cp_ + 48 : 3 * cp_;
        // ctrl is used during sweeps: unlike norms/sort it must stay below
        // the immutable rotation maps. Beyond 8192 the host requires
        // block64, whose first persistent map is at float 43200. Even
        // at N=16384 the controls end at float 32816 and the three
        // lane records end at float 34064, below this map.
        const int controlOffset = large ? 2 * cp_ + 32 : normOffset + 3 * ra;
        norms_ = row_[normOffset]; sorted_ = norms_[ra];
        perm_ = row_.ReinterpretCast<int32_t>()[normOffset + 2 * ra];
        ctrl_ = row_.ReinterpretCast<int32_t>()[controlOffset];
        scaleBuf_ = row_[controlOffset + 8];
        // Q DMA runs before norms are formed or after sigma/Vt/Q_order are
        // committed. Large rows can therefore reuse the dead row workspace;
        // preserve the separate DMA row for the old small-shape layout.
        qrow_ = large ? row_ : row_[3 * cp_ + 3 * ra + 16];
        qrowT_ = qrow_.template ReinterpretCast<T>();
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
        if constexpr (sizeof(T) == sizeof(float)) {
            if (SVD_ENABLE_GRAM_REFINEMENT || SVD_PROFILE_GRAM_REFINEMENT) refinement_.Init(b_,g_,row_,cp_,rp_,
                {m2s_,m2v_,v2s_,s2v_,s2m3_,m3s_,m3m2_,v2m2_,s2m2_},block_);
        }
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

    __aicore__ inline void InitializeScalePartials()
    {
        const AivRange rows = MakeAivRange(rows_, cid_, prepostCores_);
        for (int m = 0; m < batch_; ++m) {
            float scale = 0.0f;
            for (int i = rows.begin; i < rows.end; ++i) {
                LoadRaw(m, i);
                Abs(work_, row_, cp_);
                ReduceMax(temp_, work_, row_, cp_, false);
                V2S();
                const float value = temp_.GetValue(0);
                if (value > scale) scale = value;
            }
            const int64_t base = static_cast<int64_t>(m) * (prepostCores_ + 1) * 8;
            scaleBuf_.SetValue(0, scale);
            S2M3(); DataCopy(scales_[base + static_cast<int64_t>(cid_) * 8], scaleBuf_, 8); M3S();
        }
    }

    // v1: one additional 32-byte record per row block, published by its
    // unique owner before the existing initialization barrier. Immutable
    // until FinalizeOutputs completes; each matrix has its own range.
    __aicore__ inline int ScaleIndex(int block) const {
        return (batch_ * (prepostCores_ + 1) + block) * 8;
    }
    __aicore__ inline float ReadScale(int block) {
        M3M2();
        SetFlag<HardEvent::S_MTE2>(s2m2_); WaitFlag<HardEvent::S_MTE2>(s2m2_);
        DataCopy(scaleBuf_, scales_[ScaleIndex(block)], 8);
        M2S();
        return scaleBuf_.GetValue(0);
    }
    __aicore__ inline void BalanceRows(int m, float pre, float inverse) {
        for (int block = cid_; block < nb_; block += prepostCores_) {
            const int first = block * block_, end = first + block_;
            float peak = 0.0f;
            for (int i = first; i < end && i < rows_; ++i) {
                LoadRaw(m, i);
                Abs(work_, row_, cp_);
                ReduceMax(temp_, work_, row_, cp_, false);
                V2S();
                const float value = temp_.GetValue(0);
                if (value > peak) peak = value;
            }
            const float relative = (peak * pre) * inverse;
            // Small blocks need extra range for tiny D^-1 R D corrections.
            // Initial half magnitudes are bounded by 64. With only a global
            // gain, the relative scale of two blocks would stay unchanged.
            const float floor = relative > 1e-12f ? relative : 1e-12f;
            const float bias = sqrt(sqrt(floor));
            const float weight = floor * (bias > 0.015625f ? bias : 0.015625f);
            scaleBuf_.SetValue(0, weight);
            S2M3(); DataCopy(scales_[ScaleIndex(m*nb_ + block)], scaleBuf_, 8); M3S();
            for (int i = first; i < end; ++i) {
                if (i < rows_) LoadRaw(m, i);
                else { S2V(); Duplicate(row_, 0.0f, cp_); }
                Muls(row_, row_, pre, cp_);
                Muls(row_, row_, inverse, cp_);
                Muls(row_, row_, 1.0f / weight, cp_);
                StoreMatrix(b_, (static_cast<int64_t>(m) * rp_ + i) * cp_, cp_);
            }
        }
    }

    __aicore__ inline void Initialize()
    {
        const AivRange rows = MakeAivRange(rp_, cid_, prepostCores_);
        for (int m = 0; m < batch_; ++m) {
            const int64_t base = static_cast<int64_t>(m) * (prepostCores_ + 1) * 8;
            float scale = 0.0f;
            for (int endpoint = 0; endpoint < prepostCores_; ++endpoint) {
                DataCopy(scaleBuf_, scales_[base + static_cast<int64_t>(endpoint) * 8], 8); M2S();
                const float partial = scaleBuf_.GetValue(0);
                if (partial > scale) scale = partial;
            }
            if (scale == 0.0f) scale = 1.0f;
            if (cid_ == 0) {
                scaleBuf_.SetValue(0, scale);
                S2M3(); DataCopy(scales_[base + static_cast<int64_t>(prepostCores_) * 8], scaleBuf_, 8); M3S();
            }
            // Two powers-of-two stages keep the reciprocal representable.
            const float pre = scale < 1e-20f ? 18446744073709551616.0f :
                              (scale > 1e20f ? 5.421010862427522e-20f : 1.0f);
            const float inverse = 1.0f / (scale * pre);
            const int count = rows.end - rows.begin;
            if (balanceHalf_) BalanceRows(m, pre, inverse);
            else if (cols_ == cp_ && rows_ == rp_) {
                if (count > 0)
                    InitializeScaledRows(a_, b_, static_cast<int64_t>(m) * rows_ * cp_ +
                        static_cast<int64_t>(rows.begin) * cp_,
                        static_cast<int64_t>(m) * rp_ * cp_ + static_cast<int64_t>(rows.begin) * cp_,
                        count, pre, inverse);
            } else for (int i = rows.begin; i < rows.end; ++i) {
                if (i < rows_) LoadRaw(m, i);
                else { S2V(); Duplicate(row_, 0.0f, cp_); }
                Muls(row_, row_, pre, cp_);
                Muls(row_, row_, inverse, cp_);
                StoreMatrix(b_, (static_cast<int64_t>(m) * rp_ + i) * cp_, cp_);
            }
            if (computeU_) {
                // Construct each identity row directly in UB; the host no
                // longer uploads or streams an rp-by-rp identity through GM.
                for (int i = rows.begin; i < rows.end; ++i) {
                    S2V(); Duplicate(qrowT_, static_cast<T>(0.0f), rp_);
                    V2S();
                    if constexpr (sizeof(T)==sizeof(float)) {
                        if(hasInitQ_ && i<rows_) {
                            // Q0 is unscaled. Only the B input above is normalized.
                            // Duplicate keeps every padding column zero; padding
                            // rows retain their identity diagonal below.
                            SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
                            DataCopyExtParams in{1,static_cast<uint32_t>(rows_*sizeof(float)),0,0,0};
                            DataCopyPadExtParams<float> pad{true,0,static_cast<uint8_t>((8-rows_%8)%8),0};
                            DataCopyPad(qrow_,initQ_[(static_cast<int64_t>(m)*rows_+i)*rows_],in,pad);
                            M2V();
                        } else qrowT_.SetValue(i,static_cast<T>(1.0f));
                    } else qrowT_.SetValue(i,static_cast<T>(1.0f));
                    V2M3();
                    S2M3(); DataCopy(q_[(static_cast<int64_t>(m) * rp_ + i) * rp_], qrowT_, rp_); M3S();
                }
            }
        }
    }

    __aicore__ inline void Pack(int round)
    {
        PackMatrix(round, b_, x_, cp_);
        if (computeU_) PackMatrix(round, q_, qx_, rp_);
    }

    __aicore__ inline void PackMatrix(int round,
        GlobalTensor<T> matrix, GlobalTensor<T> panels, int width)
    {
        const int packRows = width > 8192 ? 1 : width > 4096 ? 2 : 4;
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
            auto buffer = row_.template ReinterpretCast<T>()[slot * packRows * width];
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
            if (rotation_.Run(g_, r_, f_, job, d_, localSweeps, tol, crossOnly)) {
                active = true;
                if(mixedStage1Stop_) ++sweepActivePairs_;
            }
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
        GlobalTensor<T> matrix, GlobalTensor<T> panels, int width)
    {
        const int packRows = width > 8192 ? 1 : width > 4096 ? 2 : 4;
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        for (int slot = 0; slot < 2; ++slot)
            SetFlag<HardEvent::MTE3_MTE2>(packFree_[slot]);
        const int m = job / np_, pair = job % np_;
        int slot = 0;
        for (int i = 0; i < d_; i += packRows, slot ^= 1) {
            const int rb = PairBlock(pair, i / block_, round, nb_);
            auto buffer = row_.template ReinterpretCast<T>()[slot * packRows * width];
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

    __aicore__ inline bool ParametersJob(PairTask task, int localSweeps, float tol, bool crossOnly, int epoch,
                                          PairScratch scratch, int diagonalPlane, bool requireIdentity = false)
    {
        AcquireInputs();
        const int slots = accumulateR_ ? 4 : computeU_ ? 2 : 1;
        const int slot = accumulateR_ ? task.round & 3 : computeU_ ? scratch.phase & 1 : 0;
        const int job=task.job;
        if constexpr (sizeof(T) == sizeof(float)) {
            if (SVD_ENABLE_GRAM_REFINEMENT) refinement_.SelectMatrix(job / np_);
        }
        bool fused = false;
        if constexpr (sizeof(T) == sizeof(float))
            fused = SVD_ENABLE_GRAM_REFINEMENT && SVD_FUSE_GRAM_REFINEMENT &&
                (block_!=64 || cp_>=1024) && (crossOnly || epoch>0) && !accumulateR_;
#if SVD_PROFILE_GRAM_REFINEMENT
        uint64_t start=GetSystemCycle(),refineBefore=refinement_.TotalTicks(); ++solverCalls_;
#endif
        bool active;
        if (balanceHalf_) {
            const int base = (job / np_) * nb_;
            HalfBalance scales{ReadScale(base + task.a),ReadScale(base + task.b)};
            active = rotation_.Run(g_, packedR_, f_, scratch.index, d_, localSweeps, tol, crossOnly,
                                   requireIdentity, slot, slots, nullptr, 0, 0, scales);
        } else active = rotation_.Run(g_, r_, f_, scratch.index, d_, localSweeps, tol, crossOnly,
            requireIdentity || accumulateR_, slot, slots, fused ? &refinement_ : nullptr,
            fused ? task.a : 0,fused ? task.b : 0,
            {0.0f,0.0f},diagonalPlane);
#if SVD_PROFILE_GRAM_REFINEMENT
        ReleaseOutputs();
        solverTicks_+=GetSystemCycle()-start-(refinement_.TotalTicks()-refineBefore);
#endif
        if constexpr (sizeof(T) == sizeof(float)) if (SVD_ENABLE_GRAM_REFINEMENT && !fused && active && crossOnly && !accumulateR_) {
            if (refinement_.Run(scratch.index,task.a,task.b,tol)) {
#if SVD_PROFILE_GRAM_REFINEMENT
                start=GetSystemCycle(); ++solverCalls_;
#endif
                active=rotation_.Run(g_,r_,f_,scratch.index,d_,localSweeps,tol,crossOnly,
                                     requireIdentity,slot,slots);
#if SVD_PROFILE_GRAM_REFINEMENT
                ReleaseOutputs();
                solverTicks_+=GetSystemCycle()-start;
#endif
            }
        }
        ReleaseOutputs();
        if(mixedStage1Stop_ && active) ++sweepActivePairs_;
        return active;
    }

    __aicore__ inline void BeginMixedStage1Sweep(bool enabled) {
        mixedStage1Stop_=enabled;
        if(enabled) sweepActivePairs_=0;
    }

    __aicore__ inline bool MixedStage1Stopped() {
        if(!mixedStage1Stop_) return false;
        DataCopy(ctrl_,status_[cores_*8],8); M2S();
        return ctrl_.GetValue(5)!=0;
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
        if(mixedStage1Stop_) ctrl_.SetValue(3,sweepActivePairs_);
        S2M3(); DataCopy(status_[cid_ * 8], ctrl_, 8); M3S();
    }

    __aicore__ inline void ReduceConvergence(int sweeps)
    {
        // The sweep number restarts on every solve and every precision
        // change. An old matching epoch is not proof of a fresh result.
        // Join the 40 AIV publishers, then load the entire array once into
        // the inactive Gram tile. Its first 1024 words are always scratch.
        CrossCoreSetFlag<0,PIPE_MTE3>(0);
        CrossCoreWaitFlag(0);
        if (cid_ != 0) return;
        auto reports=row_.ReinterpretCast<int32_t>();
        PipeBarrier<PIPE_ALL>();
        DataCopy(reports,status_,cores_*8);
        M2S();
        bool active=false;
        int activePairs=0;
        for(int core=0;core<cores_;++core) {
            if(reports.GetValue(core*8)!=0) active=true;
            if(mixedStage1Stop_) activePairs+=reports.GetValue(core*8+3);
        }
        // ctrl_ may overlap the dead reports on the shortest matrices.
        PipeBarrier<PIPE_ALL>();
        ctrl_.SetValue(0, sweeps); ctrl_.SetValue(1, active ? 0 : 1);
        ctrl_.SetValue(2, 0);
        if(mixedStage1Stop_) {
            const bool stop=stage1StopPolicy_.Observe(sweeps,activePairs,batch_*np_*(nb_-1));
            ctrl_.SetValue(3,activePairs); ctrl_.SetValue(4,stage1StopPolicy_.stale);
            ctrl_.SetValue(5,stop?1:0); ctrl_.SetValue(6,stage1StopPolicy_.best);
        }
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

    // FP16 storage gradually perturbs the length of accumulated Q rows.
    // Before sorting, scale both Q_i and B_i by the same positive reciprocal
    // norm. This retains B = Q A and cannot change a normalized row direction.
    // This pass precedes all UB sort/norm records and reuses dead solver UB.
    __aicore__ inline void NormalizeHalfFactors(const AivRange& range) {
        auto packed = row_[rp_].template ReinterpretCast<T>();
        auto sum = row_[2*rp_];
        for (int task=range.begin; task<range.end; ++task) {
            const int m=task/rows_, row=task%rows_;
            const int physical=m*rp_+row;
            M3M2();
            SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
            DataCopy(packed,q_[static_cast<int64_t>(physical)*rp_],rp_);
            M2V();
            Cast(row_,packed,RoundMode::CAST_NONE,rp_);
            Mul(row_[rp_],row_,row_,rp_);
            ReduceSum(sum,row_[rp_],sum[16],rp_);
            V2S();
            const float norm2=sum.GetValue(0);
            const float gain=norm2>0.0f ? 1.0f/sqrt(norm2) : 1.0f;
            sum.SetValue(0,gain);
            S2M3();
            DataCopy(scales_[ScaleIndex(batch_*nb_+physical)],sum,8);
            M3S();
            S2V();
            Muls(row_,row_,gain,rp_);
            Store(qout_,static_cast<int64_t>(task)*rows_,rows_);
        }
    }

    __aicore__ inline void FinalizeNorms()
    {
        // Each AIV owns a contiguous range of batch*rows norm records. It
        // accumulates at most ra_ values in UB, then publishes one contiguous
        // MTE3 write into the B-output buffer, whose payload is dead until the
        // named FINALIZE_NORMS phase completes.
        const int64_t total = static_cast<int64_t>(batch_) * rows_;
        const AivRange range = MakeAivRange(static_cast<int>(total), cid_, prepostCores_);
        if constexpr (sizeof(T)==sizeof(half)) {
            if (balanceHalf_ && computeU_) NormalizeHalfFactors(range);
        }
        for (int begin = range.begin; begin < range.end; begin += ra_) {
            const int count = range.end - begin < ra_ ? range.end - begin : ra_;
            for (int offset = 0; offset < count; ++offset) {
                const int task = begin + offset;
                const int m = task / rows_;
                const int row = task - m * rows_;
                LoadMatrix(b_, (static_cast<int64_t>(m) * rp_ + row) * cp_);
                Mul(work_, row_, row_, cp_);
                ReduceSum(temp_, work_, row_, cp_);
                V2S();
                const float value = temp_.GetValue(0);
                norms_.SetValue(offset, sqrt(value > 0.0f ? value : 0.0f));
            }
            S2M3();
            DataCopyExtParams bytes{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
            DataCopyPad(bout_[begin], norms_, bytes);
            M3S();
        }
    }

    __aicore__ inline void FinalizeSort()
    {
        const int rank = rows_ < cols_ ? rows_ : cols_;
        const int64_t scaleStride = static_cast<int64_t>(prepostCores_ + 1) * 8;
        for (int m = cid_; m < batch_; m += prepostCores_) {
            float largest = 0.0f;
            const auto localNorms=norms_;
            const auto localPermutation=perm_;
            if (CompactRanks()) {
                // All final norms have been published. No GEMM, copy or
                // reduction still owns these two UB rows at FINALIZE_SORT.
                norms_=row_;
                perm_=work_.template ReinterpretCast<int32_t>();
            }
            if (rows_ <= 2048 || CompactRanks()) {
                DataCopyExtParams normBytes{1, static_cast<uint32_t>(rows_ * sizeof(float)), 0, 0, 0};
                DataCopyPadExtParams<float> normPad{
                    true, 0, static_cast<uint8_t>((8 - rows_ % 8) % 8), 0};
                DataCopyPad(norms_, bout_[static_cast<int64_t>(m) * rows_], normBytes, normPad);
                M2S();
                for (int i = 0; i < rows_; ++i) perm_.SetValue(i, i);
                for (int root = rows_ / 2 - 1; root >= 0; --root) SiftDown(root, rows_);
                for (int end = rows_ - 1; end > 0; --end) {
                    const int saved = perm_.GetValue(0);
                    perm_.SetValue(0, perm_.GetValue(end));
                    perm_.SetValue(end, saved);
                    SiftDown(0, end);
                }
                DataCopyExtParams indexBytes{1, static_cast<uint32_t>(rank * sizeof(int32_t)), 0, 0, 0};
                S2M3();
                DataCopyPad(qorder_[static_cast<int64_t>(m) * rank], perm_, indexBytes);
                M3S();
                largest = norms_.GetValue(perm_.GetValue(0));
                if(CompactRanks()) {
                    norms_=localNorms;
                    perm_=localPermutation;
                }
            } else {
                const SortPartitionPlan plan = MakeSortPartitionPlan(rows_);
                auto sortValues = row_;
                auto sortIndices = row_.ReinterpretCast<uint32_t>()[2048];
                auto sortRecords = row_[4096];
                auto sortScratch = row_[8192];
                auto extractedValues = row_[40960];
                auto extractedIndices = row_.ReinterpretCast<uint32_t>()[40992];
                bool sortAscending = false;
                for (int i = 0; i < 32; ++i) {
                    sortValues.SetValue(i, static_cast<float>(i));
                    sortIndices.SetValue(i, static_cast<uint32_t>(i));
                }
                S2V();
                Sort<float, false>(sortRecords, sortValues, sortIndices, sortScratch, 1);
                Extract<float>(extractedValues, extractedIndices, sortRecords, 1);
                V2S();
                sortAscending = extractedValues.GetValue(0) < extractedValues.GetValue(31);
                const float sign = sortAscending ? -1.0f : 1.0f;
                const float padValue = sortAscending ? 3.402823466e+38f : -3.402823466e+38f;
                const int64_t matrixScratch = static_cast<int64_t>(m) * np_ * d_ * d_;
                for (int run = 0; run < plan.runCount; ++run) {
                    const SortRun part = plan.runs[run];
                    SetFlag<HardEvent::MTE3_MTE2>(m3m2_);
                    WaitFlag<HardEvent::MTE3_MTE2>(m3m2_);
                    if (part.validCount > 0) {
                        DataCopyExtParams in{1, static_cast<uint32_t>(part.validCount * sizeof(float)), 0, 0, 0};
                        DataCopyPadExtParams<float> pad{true, 0,
                            static_cast<uint8_t>((8 - part.validCount % 8) % 8), 0};
                        DataCopyPad(sortValues, bout_[static_cast<int64_t>(m) * rows_ + part.begin], in, pad);
                        M2V();
                        if (sign < 0.0f) Muls(sortValues, sortValues, sign, part.validCount);
                    }
                    for (int i = 0; i < part.paddedCount; ++i) {
                        sortIndices.SetValue(i, i < part.validCount ?
                            static_cast<uint32_t>(part.begin + i) : 0u);
                        if (i >= part.validCount) sortValues.SetValue(i, padValue);
                    }
                    S2V();
                    Sort<float, true>(sortRecords, sortValues, sortIndices, sortScratch,
                                      part.paddedCount / 32);
                    V2M3();
                    DataCopy(sortScratch_[matrixScratch + GetSortOffset<float>(part.begin)], sortRecords,
                             GetSortLen<float>(part.paddedCount));
                    M3S();
                }
                LocalTensor<float> sortedRecords = sortRecords;
                if (plan.runCount > 1) {
                    auto mergeInput = row_;
                    auto mergeOutput = row_[2 * plan.paddedCount];
                    SetFlag<HardEvent::MTE3_MTE2>(m3m2_);
                    WaitFlag<HardEvent::MTE3_MTE2>(m3m2_);
                    for (int run = 0; run < plan.runCount; ++run) {
                        const SortRun part = plan.runs[run];
                        DataCopy(mergeInput[GetSortOffset<float>(part.begin)],
                            sortScratch_[matrixScratch + GetSortOffset<float>(part.begin)],
                            GetSortLen<float>(part.paddedCount));
                    }
                    M2V();
                    LocalTensor<float> src0 = mergeInput[GetSortOffset<float>(plan.runs[0].begin)];
                    LocalTensor<float> src1 = mergeInput[GetSortOffset<float>(plan.runs[1].begin)];
                    LocalTensor<float> src2 = plan.runCount > 2 ?
                        mergeInput[GetSortOffset<float>(plan.runs[2].begin)] : mergeInput;
                    LocalTensor<float> src3 = plan.runCount > 3 ?
                        mergeInput[GetSortOffset<float>(plan.runs[3].begin)] : mergeInput;
                    MrgSortSrcList<float> mergeList(src0, src1, src2, src3);
                    uint16_t runCounts[4] = {0, 0, 0, 0};
                    for (int run = 0; run < plan.runCount; ++run)
                        runCounts[run] = static_cast<uint16_t>(plan.runs[run].paddedCount);
                    uint32_t mergedCounts[4] = {0, 0, 0, 0};
                    const uint16_t validMask = plan.runCount == 2 ? 3 : plan.runCount == 3 ? 7 : 15;
                    MrgSort<float, false>(mergeOutput, mergeList, runCounts, mergedCounts, validMask, 1);
                    sortedRecords = mergeOutput;
                }
                DataCopyExtParams indexBytes{1, static_cast<uint32_t>(sizeof(int32_t) * 32), 0, 0, 0};
                for (int base = 0; base < rank; base += 32) {
                    const int count = rank - base < 32 ? rank - base : 32;
                    Extract<float>(extractedValues, extractedIndices,
                        sortedRecords[GetSortOffset<float>(base)], 1);
                    V2S();
                    if (base == 0)
                        largest = sortAscending ? -extractedValues.GetValue(0) : extractedValues.GetValue(0);
                    V2M3();
                    DataCopyExtParams out{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
                    DataCopyPad(qorder_[static_cast<int64_t>(m) * rank + base],
                        extractedIndices.ReinterpretCast<int32_t>(), out);
                    M3S();
                }
            }
            const int64_t scaleBase = static_cast<int64_t>(m) * scaleStride +
                                      static_cast<int64_t>(prepostCores_) * 8;
            DataCopy(scaleBuf_, scales_[scaleBase], 8);
            M2S();
            scaleBuf_.SetValue(1, largest);
            S2M3();
            DataCopy(scales_[scaleBase], scaleBuf_, 8);
            M3S();
        }
    }

    // Mixed, batch one. FINALIZE_NORMS published unscaled norms at the
    // start of B_out. They remain read-only for all 40 AIVs until return.
    // Each AIV first copies its own rank permutation (possibly stored in
    // sigma), then overwrites exactly those sigma positions in one DMA.
    __aicore__ inline void FinalizeFromNorms()
    {
        const int rank=rows_<cols_ ? rows_ : cols_;
        const AivRange pos=MakeAivRange(rank,cid_,prepostCores_);
        const int count=pos.end-pos.begin;
        if(count<=0) return;
        DataCopyExtParams rankBytes{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyExtParams normBytes{1,static_cast<uint32_t>(rows_*4),0,0,0};
        M3M2();
        SetFlag<HardEvent::S_MTE2>(s2m2_); WaitFlag<HardEvent::S_MTE2>(s2m2_);
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        DataCopyPad(perm_,qorder_[pos.begin],rankBytes,DataCopyPadExtParams<int32_t>{false,0,0,0});
        // On the tiled path the source vector borrows the input row up
        // to the first B load. Gather only the norms requested by this AIV.
        auto allNorms=CompactRanks()?row_:norms_;
        DataCopyPad(allNorms,bout_[0],normBytes,DataCopyPadExtParams<float>{false,0,0,0});
        DataCopy(scaleBuf_,scales_[prepostCores_*8],8);
        M2S();
        const float scale=scaleBuf_.GetValue(0);
        const float largest=scaleBuf_.GetValue(1);
        if(CompactRanks()) {
            for(int i=0;i<count;++i) norms_.SetValue(i,allNorms.GetValue(perm_.GetValue(i)));
            SetFlag<HardEvent::S_MTE2>(s2m2_); WaitFlag<HardEvent::S_MTE2>(s2m2_);
            S2V();
        }
        for(int i=0;i<count;++i) {
            const int row=perm_.GetValue(i);
            const float norm=norms_.GetValue(CompactRanks()?i:row);
            sorted_.SetValue(i,norm*scale);
            if(computeVt_) {
                if(ShouldNormalizeSmallVt(norm,largest,preserveSmallVt_)) {
                    LoadMatrix(b_,static_cast<int64_t>(row)*cp_);
                    Muls(row_,row_,1.0f/norm,cp_);
                } else {
                    Duplicate(row_,0.0f,cp_);
                }
                Store(vt_,static_cast<int64_t>(pos.begin+i)*cols_,cols_);
            }
        }
        S2M3();
        DataCopyPad(sigma_[pos.begin],sorted_,rankBytes);
        M3S();
    }

    __aicore__ inline void FinalizeRankOutputs()
    {
        if(reuseOutputNorms_) { FinalizeFromNorms(); return; }
        const int rank = rows_ < cols_ ? rows_ : cols_;
        const AivRange positions = MakeAivRange(rank, cid_, prepostCores_);
        const int count = positions.end - positions.begin;
        if (count <= 0) return;
        const int64_t scaleStride = static_cast<int64_t>(prepostCores_ + 1) * 8;
        DataCopyExtParams indexBytes{1, static_cast<uint32_t>(count * sizeof(int32_t)), 0, 0, 0};
        DataCopyPadExtParams<int32_t> indexPad{
            true, 0, static_cast<uint8_t>((8 - count % 8) % 8), 0};
        DataCopyExtParams scalarBytes{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        for (int m = 0; m < batch_; ++m) {
            const int64_t base = static_cast<int64_t>(m) * rank + positions.begin;
            M3M2();
            DataCopyPad(perm_, qorder_[base], indexBytes, indexPad);
            M2S();
            const int64_t scaleBase = static_cast<int64_t>(m) * scaleStride +
                                      static_cast<int64_t>(prepostCores_) * 8;
            DataCopy(scaleBuf_, scales_[scaleBase], 8);
            M2S();
            const float scale = scaleBuf_.GetValue(0);
            const float largest = scaleBuf_.GetValue(1);
            // Full-rank refinement must retain nonzero directions at kappa
            // 1e6. Keep the historical cutoff for legacy precision modes.
            for (int offset = 0; offset < count; ++offset) {
                const int k = positions.begin + offset;
                const int row = perm_.GetValue(offset);
                LoadMatrix(b_, (static_cast<int64_t>(m) * rp_ + row) * cp_);
                Mul(work_, row_, row_, cp_);
                ReduceSum(temp_, work_, row_, cp_);
                V2S();
                const float value = temp_.GetValue(0);
                const float norm = sqrt(value > 0.0f ? value : 0.0f);
                if (computeVt_) {
                    if (ShouldNormalizeSmallVt(norm, largest, preserveSmallVt_))
                        Muls(row_, row_, 1.0f / norm, cp_);
                    else Duplicate(row_, 0.0f, cp_);
                    Store(vt_, (static_cast<int64_t>(m) * rank + k) * cols_, cols_);
                }
                scaleBuf_.SetValue(0, norm * scale);
                S2M3();
                DataCopyPad(sigma_[static_cast<int64_t>(m) * rank + k], scaleBuf_, scalarBytes);
                M3S();
            }
        }
    }

    __aicore__ inline void FinalizeRows(bool discardB)
    {
        const AivRange rows = MakeAivRange(rows_, cid_, prepostCores_);
        const int count = rows.end - rows.begin;
        const int64_t scaleStride = static_cast<int64_t>(prepostCores_ + 1) * 8;
        for (int m = 0; m < batch_; ++m) {
            const int64_t scaleBase = static_cast<int64_t>(m) * scaleStride +
                                      static_cast<int64_t>(prepostCores_) * 8;
            DataCopy(scaleBuf_, scales_[scaleBase], 8);
            M2S();
            const float scale = scaleBuf_.GetValue(0);
            if (discardB || !computeVt_ || reuseOutputNorms_) {
                // No B_rot. Leave the norm prefix untouched while peers read it.
            } else if (cols_ == cp_) {
                if (count > 0)
                    ScaleMatrixToFloatAligned(b_, bout_, static_cast<int64_t>(m) * rp_ * cp_ +
                        static_cast<int64_t>(rows.begin) * cp_,
                        static_cast<int64_t>(m) * rows_ * cp_ +
                        static_cast<int64_t>(rows.begin) * cp_, count, scale);
            } else for (int row = rows.begin; row < rows.end; ++row) {
                LoadMatrix(b_, (static_cast<int64_t>(m) * rp_ + row) * cp_);
                Muls(row_, row_, scale, cp_);
                Store(bout_, (static_cast<int64_t>(m) * rows_ + row) * cols_, cols_);
            }
            if (computeU_ && !balanceHalf_)
                for (int row = rows.begin; row < rows.end; ++row)
                    CopyQRow(q_, (static_cast<int64_t>(m) * rp_ + row) * rp_, qout_,
                        (static_cast<int64_t>(m) * rows_ + row) * rows_, rows_);
        }
        if (cid_ == 0) {
            DataCopy(ctrl_, status_[cores_ * 8], 8);
            M2S();
            ctrl_.SetValue(2, kDone);
            S2M3();
            DataCopy(status_[cores_ * 8], ctrl_, 8);
            M3S();
        }
    }

    __aicore__ inline void FinalizeOutputs(bool discardB)
    {
        FinalizeRankOutputs();
        FinalizeRows(discardB);
    }

private:
    __aicore__ inline void CopyQRow(GlobalTensor<T> src, int64_t srcOffset,
        GlobalTensor<float> dst, int64_t dstOffset, int count)
    {
        DataCopyExtParams out{1, static_cast<uint32_t>(count * sizeof(float)), 0, 0, 0};
        M3M2();
        if constexpr (sizeof(T) == sizeof(float)) {
            DataCopy(qrow_, src[srcOffset], rp_);
            M2V();
            V2M3();
            DataCopyPad(dst[dstOffset], qrow_, out);
        } else {
            auto packedQ = qrow_.ReinterpretCast<T>();
            DataCopy(packedQ, src[srcOffset], rp_);
            M2V();
            auto unpackedQ = qrow_[rp_];
            Cast(unpackedQ, packedQ, RoundMode::CAST_NONE, rp_);
            V2M3();
            DataCopyPad(dst[dstOffset], unpackedQ, out);
        }
        M3V();
    }
    __aicore__ inline void InitializeScaledRows(GlobalTensor<float> src, GlobalTensor<T> dst,
        int64_t srcOffset, int64_t dstOffset, int count, float pre, float scale)
    {
        if constexpr (sizeof(T) == sizeof(float)) {
            ScaleRowsAligned(src, dst, srcOffset, dstOffset, count, pre, scale, true);
        } else {
            for (int i = 0; i < count; ++i) {
                Load(src, srcOffset + static_cast<int64_t>(i) * cp_);
                Muls(row_, row_, pre, cp_); Muls(row_, row_, scale, cp_);
                StoreMatrix(dst, dstOffset + static_cast<int64_t>(i) * cp_, cp_);
            }
        }
    }
    __aicore__ inline void ScaleMatrixToFloatAligned(GlobalTensor<T> src, GlobalTensor<float> dst,
        int64_t srcOffset, int64_t dstOffset, int count, float scale)
    {
        if constexpr (sizeof(T) == sizeof(float)) {
            ScaleRowsAligned(src, dst, srcOffset, dstOffset, count, 1.0f, scale, false);
        } else {
            for (int i = 0; i < count; ++i) {
                LoadMatrix(src, srcOffset + static_cast<int64_t>(i) * cp_);
                Muls(row_, row_, scale, cp_);
                Store(dst, dstOffset + static_cast<int64_t>(i) * cp_, cp_);
            }
        }
    }
    __aicore__ inline void LoadMatrix(GlobalTensor<T> src, int64_t offset)
    {
        if constexpr (sizeof(T) == sizeof(float)) Load(src, offset);
        else {
            M3M2(); auto packed = work_.template ReinterpretCast<T>();
            DataCopy(packed, src[offset], cp_); M2V();
            Cast(row_, packed, RoundMode::CAST_NONE, cp_);
            if (balanceHalf_) {
                const int physical = static_cast<int>(offset / cp_);
                float weight = ReadScale(physical / block_);
                if (computeU_) weight *= ReadScale(batch_*nb_ + physical);
                Muls(row_, row_, weight, cp_);
            }
        }
    }
    __aicore__ inline void StoreMatrix(GlobalTensor<T> dst, int64_t offset, int count)
    {
        if constexpr (sizeof(T) == sizeof(float)) Store(dst, offset, count);
        else {
            auto packed = work_.template ReinterpretCast<T>();
            Cast(packed, row_, RoundMode::CAST_RINT, count); V2M3();
            DataCopyExtParams out{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
            DataCopyPad(dst[offset], packed, out); M3V();
        }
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
    __aicore__ inline bool CompactRanks() const {
#if SVD_TILED_SQUARE
        return reuseOutputNorms_ && batch_==1 && prepostCores_==40 &&
               rows_==cols_ && rows_==rp_ && rows_==cp_;
#else
        return false;
#endif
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
    GlobalTensor<float> a_, g_, f_, scales_, bout_, sigma_, vt_, qout_, sortScratch_, initQ_;
    GlobalTensor<float> packedR_;
    bool balanceHalf_ = false;
    GlobalTensor<T> b_, x_, r_, q_, qx_;
    GlobalTensor<int32_t> status_, qorder_;
    bool computeVt_, computeU_, accumulateR_, hasInitQ_, preserveSmallVt_, reuseOutputNorms_;
    bool mixedStage1Stop_=false;
    int sweepActivePairs_=0;
    MixedStage1StopPolicy stage1StopPolicy_;
    LocalTensor<float> row_, work_, temp_, norms_, sorted_, scaleBuf_, qrow_;
    LocalTensor<T> qrowT_;
    LocalTensor<int32_t> perm_, ctrl_;
    BlockRotation rotation_;
    SparseGramRefinement refinement_;
    int rows_, cols_, batch_, block_, nb_, rp_, cp_, d_, np_, cid_, cores_, prepostCores_, ra_;
    int m2s_, m2v_, v2s_, s2v_, v2m3_, s2m3_, m3s_, m3v_, m3m2_, v2m2_, s2m2_;
    int packReady_[2], packFree_[2];
    int copyReady_[2], copyOutput_[2];
#if SVD_PROFILE_GRAM_REFINEMENT
    uint64_t solverCalls_,solverTicks_;
#endif
};
#endif
}
