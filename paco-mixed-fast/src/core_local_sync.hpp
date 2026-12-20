#pragma once
#include "fused_common.hpp"
#include "pair_version_cache.hpp"
#include "gram_diagonal_policy.hpp"
#include "stage3_profile_layout.hpp"
#include "stage3_profile_options.hpp"

namespace blocked_jacobi {
// One 64B cache line per request, ack and matrix block. No DMA writes to
// these lines and no false sharing between independent scalar writers.
// This follows CANN C220 KFC mailboxes: invalidate before polling and clean
// after publication. DMA release/acquire events are the caller's obligation.
class CoreSignals {
public:
    __aicore__ inline void Init(GM_ADDR workspace, int workers, int blocks,
                                int qAccumJobs = 0, bool skipUnchangedPairs = false,
                                int maxSweeps = 0, bool profileStage3 = false)
    {
        workers_ = workers;
        blocks_ = blocks;
        // Gram and Apply have independent mailboxes.  This lets a producer
        // submit the next Gram while the consumer is still applying the
        // previous rotation.
        versionBase_ = 4 * workers;
        qVersionBase_ = versionBase_ + blocks;
        abort_ = qVersionBase_ + blocks;
        total_ = abort_ + 1;
        cores_ = workers / 2;
        rotationReadyBase_ = total_;
        qCoreDoneBase_ = rotationReadyBase_ + 4 * qAccumJobs;
        qRelease_ = qCoreDoneBase_ + cores_;
        if (qAccumJobs) total_ = qRelease_ + 1;
        initLines_ = total_;
        pairCacheEnabled_ = skipUnchangedPairs;
        rowGenerations_ = UseRowGenerations(skipUnchangedPairs,blocks,maxSweeps);
        modEpochBase_ = total_;
        checkedEpochABase_ = modEpochBase_ + blocks;
        checkedEpochBBase_ = checkedEpochABase_ + blocks * blocks;
        pairModeBase_ = checkedEpochBBase_ + blocks * blocks;
        skipStatsBase_ = modEpochBase_ + PairCacheWorkspaceLayout::PairCacheLines(blocks);
        skipStatsSweeps_ = maxSweeps;
        if (pairCacheEnabled_) total_ = skipStatsBase_ + workers * maxSweeps;
#if SVD_PROFILE_STAGE3
        profileEnabled_ = profileStage3;
        profileBase_ = PairCacheWorkspaceLayout::TotalLines(workers, blocks, qAccumJobs,
            skipUnchangedPairs, maxSweeps);
        total_ = Stage3ProfileLayout::WorkspaceLines(workers, blocks, qAccumJobs,
            skipUnchangedPairs, maxSweeps, profileEnabled_);
#else
        (void)profileStage3;
#endif
        data_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace));
    }
    __aicore__ inline int GramRequest(int worker) { return worker; }
    __aicore__ inline int ApplyRequest(int worker) { return workers_ + worker; }
    __aicore__ inline int GramAck(int worker) { return 2 * workers_ + worker; }
    __aicore__ inline int ApplyAck(int worker) { return 3 * workers_ + worker; }
    __aicore__ inline int Version(int block) { return versionBase_ + block; }
    __aicore__ inline int QVersion(int block) { return qVersionBase_ + block; }
    __aicore__ inline int RotationReady(int job, int round) { return rotationReadyBase_ + 4 * job + (round & 3); }
    __aicore__ inline int QCoreDone(int core) { return qCoreDoneBase_ + core; }
    __aicore__ inline int QReleased() { return qRelease_; }
    __aicore__ inline int TotalLines(int blocks) { return total_; }
    __aicore__ inline int InitializeLines() { return initLines_; }
#if SVD_PROFILE_STAGE3
    __aicore__ inline bool ProfileStage3Enabled() { return profileEnabled_; }
    __aicore__ inline void StoreProfileRecord(int sweep, int actor, const int64_t (&slots)[16])
    {
        if (!profileEnabled_) return;
        const int line = profileBase_ + Stage3ProfileLayout::RecordLine(sweep, actor, workers_);
        for (int slot = 0; slot < Stage3ProfileLayout::CounterCount; ++slot) {
            auto address = data_[static_cast<int64_t>(line) * 8 + slot];
            address.SetValue(0, slots[slot]);
        }
        DataSyncBarrier<MemDsbT::DDR>();
        for (int offset = 0; offset < Stage3ProfileLayout::RecordLines; ++offset) {
            auto address = data_[static_cast<int64_t>(line + offset) * 8];
            DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(address);
        }
        DataSyncBarrier<MemDsbT::DDR>();
    }
#endif
    __aicore__ inline void SetDiagonalPlane(int base) { diagonalPlane_ = base; }
    __aicore__ inline int DiagonalPlane() const { return diagonalPlane_; }
    __aicore__ inline bool LinkedRows() const { return kRowGenerations && rowGenerations_; }
    __aicore__ inline bool ShouldSkipPair(PairTask task, int sweep, int nb, int epoch, bool& cross,
                                        int64_t rowA, int64_t rowB)
    {
        cross=false;
        if (!pairCacheEnabled_ || sweep == 0) return false;
        const int base = task.job / (nb / 2) * nb;
        const int a = base + task.a, b = base + task.b;
#if SVD_COMPACT_PAIR_CACHE
        const int64_t stamp = Read(checkedEpochABase_ + PairCheckIndex(a,b));
        // A mode mismatch needs no row reads unless the diagonal path
        // can independently reuse a previously computed self product.
        if ((stamp & 3) != PairCheckMode(task.round) &&
            !(SVD_REUSE_GRAM_DIAGONAL && diagonalPlane_)) return false;
        const int64_t epochA = LinkedRows() ? RowGeneration(rowA) : Read(modEpochBase_ + a);
        const int64_t epochB = LinkedRows() ? RowGeneration(rowB) : Read(modEpochBase_ + b);
        const bool skip = CanSkipStampedPair(sweep,task.round,stamp,epochA,epochB);
#else
        const int lo = a < b ? a : b, hi = a < b ? b : a;
        const int cache = lo * blocks_ + hi;
        const int mode = static_cast<int>(Read(pairModeBase_ + cache));
        const int64_t epochA = Read(modEpochBase_ + lo);
        const int64_t epochB = Read(modEpochBase_ + hi);
        const int64_t checkedA = Read(checkedEpochABase_ + cache);
        const int64_t checkedB = Read(checkedEpochBBase_ + cache);
        const bool skip=CanSkipUnchangedPair(sweep, task.round, mode, epochA, checkedA, epochB, checkedB);
#endif
        if (SVD_REUSE_GRAM_DIAGONAL && diagonalPlane_ && !skip)
            cross=CanReuseGramDiagonal(sweep,task.round,epoch,epochA,epochB);
        return skip;
    }
    __aicore__ inline void RecordPairResult(PairTask task, int nb, int epoch, bool changed)
    {
        if (!pairCacheEnabled_) return;
        const int base = task.job / (nb / 2) * nb;
        const int a = base + task.a, b = base + task.b;
#if SVD_COMPACT_PAIR_CACHE
        // Every previous check predates this matching. Advancing both
        // row generations also invalidates this pair's previous stamp.
        // In linked mode the AIC publishes both last writes together
        // with the new B versions after FIX. Otherwise publish them here.
        if (changed) {
            if (LinkedRows()) return;
            Publish(modEpochBase_ + a, epoch + 1);
            Publish(modEpochBase_ + b, epoch + 1);
        } else {
            Publish(checkedEpochABase_ + PairCheckIndex(a,b), PairCheckStamp(task.round,epoch));
        }
#else
        const int lo = a < b ? a : b, hi = a < b ? b : a;
        const int cache = lo * blocks_ + hi;
        const int modeLine = pairModeBase_ + cache;
        if (changed) {
            // Invalidate first. The next round waits for block Version, which
            // is published only after this epoch update and the B Apply.
            Publish(modeLine, 0);
            Publish(modEpochBase_ + a, epoch + 1);
            Publish(modEpochBase_ + b, epoch + 1);
            return;
        }
        Publish(checkedEpochABase_ + cache, Read(modEpochBase_ + lo));
        Publish(checkedEpochBBase_ + cache, Read(modEpochBase_ + hi));
        Publish(modeLine, PairCheckMode(task.round));
#endif
    }
    __aicore__ inline void RecordSkipCount(int worker, int sweep, int count)
    {
        if (!pairCacheEnabled_) return;
        if (worker < 0 || worker >= workers_ || sweep < 0 || sweep >= skipStatsSweeps_) {
            Abort();
            return;
        }
        const int line = PairCacheWorkspaceLayout::SkipStatsLine(
            skipStatsBase_, workers_, worker, sweep);
        Publish(line, count);
    }
    __aicore__ inline int64_t Read(int line)
    {
        auto address = data_[static_cast<int64_t>(line) * 8];
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(address);
        DataSyncBarrier<MemDsbT::DDR>();
        // GetValue is not volatile: a tight wait can reuse a scalar load even
        // across DCCI. Force a fresh GM observation on every polling iteration.
        return *reinterpret_cast<volatile __gm__ int64_t*>(address.GetPhyAddr(0));
    }
    __aicore__ inline bool Aborted() { return Read(abort_) != 0; }
    __aicore__ inline void Abort() { Publish(abort_, 1); }
    template<bool row>
    __aicore__ inline bool WaitFor(int line, int64_t value, int64_t& observed)
    {
        const int64_t start = GetSystemCycle();
        int polls = 0;
        for (;;) {
            observed=Read(line);
            if ((row ? RowEpoch(observed) : observed)==value) break;
            if ((++polls & 1023) == 0) {
                if (Aborted()) return false;
                // SYS_CNT watchdog, deliberately far above one task's latency.
                if (GetSystemCycle() - start > 2000000000LL) { Abort(); return false; }
            }
        }
        return !Aborted();
    }
    __aicore__ inline bool Wait(int line, int64_t value)
    {
        int64_t ignored;
        return WaitFor<false>(line,value,ignored);
    }
    __aicore__ inline bool WaitRow(int line, int epoch, int64_t& observed)
    {
        return WaitFor<true>(line,epoch,observed);
    }
    // A release may already be ahead when a slow AIV reaches this slot.
    __aicore__ inline bool WaitAtLeast(int line, int64_t value)
    {
        const int64_t start = GetSystemCycle();
        int polls = 0;
        while (Read(line) < value) {
            if ((++polls & 1023) == 0) {
                if (Aborted()) return false;
                if (GetSystemCycle() - start > 2000000000LL) { Abort(); return false; }
            }
        }
        return !Aborted();
    }
    __aicore__ inline void Publish(int line, int64_t value)
    {
        auto address = data_[static_cast<int64_t>(line) * 8];
        address.SetValue(0, value);
        DataSyncBarrier<MemDsbT::DDR>();
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(address);
        DataSyncBarrier<MemDsbT::DDR>();
    }
private:
    GlobalTensor<int64_t> data_;
    int workers_, versionBase_, qVersionBase_, abort_;
    int total_, cores_;
    int initLines_;
    int rotationReadyBase_, qCoreDoneBase_, qRelease_;
    int blocks_, modEpochBase_, checkedEpochABase_, checkedEpochBBase_, pairModeBase_;
    int skipStatsBase_, skipStatsSweeps_;
#if SVD_PROFILE_STAGE3
    int profileBase_;
    bool profileEnabled_;
#endif
    bool pairCacheEnabled_, rowGenerations_;
    int diagonalPlane_=0;
};
}
