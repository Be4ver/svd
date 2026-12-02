#pragma once
#include "fused_common.hpp"

namespace blocked_jacobi {
// One 64B cache line per request, ack and matrix block. No DMA writes to
// these lines and no false sharing between independent scalar writers.
// This follows CANN C220 KFC mailboxes: invalidate before polling and clean
// after publication. DMA release/acquire events are the caller's obligation.
class CoreSignals {
public:
    __aicore__ inline void Init(GM_ADDR workspace, int workers, int blocks, int qAccumJobs = 0)
    {
        workers_ = workers;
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
    __aicore__ inline bool Wait(int line, int64_t value)
    {
        const int64_t start = GetSystemCycle();
        int polls = 0;
        while (Read(line) != value) {
            if ((++polls & 1023) == 0) {
                if (Aborted()) return false;
                // SYS_CNT watchdog, deliberately far above one task's latency.
                if (GetSystemCycle() - start > 2000000000LL) { Abort(); return false; }
            }
        }
        return !Aborted();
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
    int rotationReadyBase_, qCoreDoneBase_, qRelease_;
};
}
