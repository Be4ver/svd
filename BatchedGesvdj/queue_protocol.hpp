#pragma once

#include "kernel_operator.h"
#include "small_task_queue.hpp"

namespace batched_gesvdj {
using namespace AscendC;

// GM synchronization is local to one AIC and its two AIVs. AIC0 owns one
// queue ring per core; AIV lane owns the same-parity slots in that ring.
// All mailbox lines are 64B and have a monotonically increasing group token.
class SmallSignals {
public:
    __aicore__ inline void Init(GM_ADDR workspace, int32_t queueSlots,
        GM_ADDR profileWorkspace)
    {
        data_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace));
        profile_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(profileWorkspace));
        queueBase_ = kQueueBase;
        queueSlots_ = queueSlots;
    }

    __aicore__ inline int32_t InitLine(int32_t worker) const { return kInitBase + worker; }
    __aicore__ inline int32_t AbortLine(int32_t core) const { return kAbortBase + core; }
    __aicore__ inline int32_t StopLine(int32_t worker) const { return kStopBase + worker; }
    __aicore__ inline int32_t AckLine(int32_t worker) const { return kAckBase + worker; }
    __aicore__ inline int32_t QueueLine(int32_t slot) const { return queueBase_ + slot; }
    __aicore__ inline int32_t QueueSlots() const { return queueSlots_; }

    __aicore__ inline int64_t Read(int32_t line)
    {
        auto address = data_[static_cast<int64_t>(line) * 8];
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(address);
        DataSyncBarrier<MemDsbT::DDR>();
        return *reinterpret_cast<volatile __gm__ int64_t*>(address.GetPhyAddr(0));
    }

    __aicore__ inline void Publish(int32_t line, int64_t value)
    {
        auto address = data_[static_cast<int64_t>(line) * 8];
        address.SetValue(0, value);
        DataSyncBarrier<MemDsbT::DDR>();
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(address);
        DataSyncBarrier<MemDsbT::DDR>();
    }

    __aicore__ inline SmallQueueDescriptor ReadQueueHead(int32_t slot)
    {
        const int32_t line = QueueLine(slot);
        auto address = data_[static_cast<int64_t>(line) * 8];
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(address);
        DataSyncBarrier<MemDsbT::DDR>();
        volatile __gm__ int64_t* ptr = reinterpret_cast<volatile __gm__ int64_t*>(
            address.GetPhyAddr(0));
        const int32_t mailbox = static_cast<int32_t>(ptr[0]);
        if (mailbox != kQueueReady) return SmallQueueDescriptor{mailbox, {}};
        int64_t words[8];
        words[0] = mailbox;
        for (int32_t i = 1; i < 8; ++i) words[i] = ptr[i];
        return DecodeSmallQueueDescriptor(words);
    }

    __aicore__ inline void ReadQueueBatch(int32_t head, int32_t count,
        SmallQueueEntry* entries, const SmallQueueDescriptor& cachedHead)
    {
        if (count == 0) return;
        for (int32_t i = 1; i < count; ++i) {
            auto address = data_[static_cast<int64_t>(QueueLine(
                SmallQueueBatchSlot(head, i))) * 8];
            DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
                DcciDst::CACHELINE_OUT>(address);
        }
        if (count > 1) DataSyncBarrier<MemDsbT::DDR>();
        entries[0] = cachedHead.entry;
        for (int32_t i = 1; i < count; ++i) {
            auto address = data_[static_cast<int64_t>(QueueLine(
                SmallQueueBatchSlot(head, i))) * 8];
            volatile __gm__ int64_t* ptr = reinterpret_cast<volatile __gm__ int64_t*>(
                address.GetPhyAddr(0));
            int64_t words[8];
            for (int32_t word = 0; word < 8; ++word) words[word] = ptr[word];
            entries[i] = DecodeSmallQueueDescriptor(words).entry;
        }
    }

    __aicore__ inline void ReadQueueBatch(int32_t head, int32_t count,
        SmallQueueEntry* entries)
    {
        for (int32_t i = 0; i < count; ++i) {
            auto address = data_[static_cast<int64_t>(QueueLine(
                SmallQueueBatchSlot(head, i))) * 8];
            DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
                DcciDst::CACHELINE_OUT>(address);
        }
        DataSyncBarrier<MemDsbT::DDR>();
        for (int32_t i = 0; i < count; ++i) {
            auto address = data_[static_cast<int64_t>(QueueLine(
                SmallQueueBatchSlot(head, i))) * 8];
            volatile __gm__ int64_t* ptr = reinterpret_cast<volatile __gm__ int64_t*>(
                address.GetPhyAddr(0));
            int64_t words[8];
            for (int32_t word = 0; word < 8; ++word) words[word] = ptr[word];
            entries[i] = DecodeSmallQueueDescriptor(words).entry;
        }
    }

    __aicore__ inline void PublishQueueBatch(int32_t head, int32_t count,
        const SmallQueueEntry* entries, SmallQueueState mailbox)
    {
        for (int32_t i = 0; i < count; ++i) {
            const int32_t slot = SmallQueueBatchSlot(head, i);
            auto address = data_[static_cast<int64_t>(QueueLine(slot)) * 8];
            address[1].SetValue(0, entries[i].ticket);
            address[2].SetValue(0, entries[i].matrix);
            address[3].SetValue(0, entries[i].sweep);
            address[4].SetValue(0, entries[i].lane);
            address[5].SetValue(0, entries[i].activeRotations);
            address[6].SetValue(0, entries[i].state);
            address[7].SetValue(0, entries[i].sweepsProcessed);
        }
        // Payload descriptors are visible before one head-line ownership handoff.
        DataSyncBarrier<MemDsbT::DDR>();
        for (int32_t i = 0; i < count; ++i) {
            auto address = data_[static_cast<int64_t>(QueueLine(
                SmallQueueBatchSlot(head, i))) * 8];
            DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
                DcciDst::CACHELINE_OUT>(address);
        }
        DataSyncBarrier<MemDsbT::DDR>();
        Publish(QueueLine(head), mailbox);
    }

    __aicore__ inline void PublishQueueHead(int32_t slot, SmallQueueState state)
    { Publish(QueueLine(slot), state); }

    __aicore__ inline void PublishProfile(int32_t profileLine,
        const uint64_t* counters)
    {
        auto address = profile_[static_cast<int64_t>(profileLine) * 8];
        for (int32_t word = 0; word < 7; ++word)
            address.SetValue(word, static_cast<int64_t>(counters[word]));
        address.SetValue(7, 0);
        DataSyncBarrier<MemDsbT::DDR>();
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(address);
        DataSyncBarrier<MemDsbT::DDR>();
    }

    __aicore__ inline bool Wait(int32_t line, int64_t token)
    {
        int polls = 0;
        const int64_t begin = GetSystemCycle();
        while (Read(line) != token) {
            if ((++polls & 4095) == 0 && GetSystemCycle() - begin > 2000000000LL)
                return false;
        }
        return true;
    }

    __aicore__ inline void Abort(int32_t core) { Publish(AbortLine(core), 1); }
    __aicore__ inline bool Aborted(int32_t core) { return Read(AbortLine(core)) != 0; }

private:
    static constexpr int32_t kAbortBase = 0;  // One line per local AIC/AIV pair.
    static constexpr int32_t kInitBase = 20;
    static constexpr int32_t kStopBase = 60;
    static constexpr int32_t kAckBase = 100;
    static constexpr int32_t kQueueBase = 140;
    GlobalTensor<int64_t> data_;
    GlobalTensor<int64_t> profile_;
    int32_t queueBase_ = kQueueBase;
    int32_t queueSlots_ = 0;
};

}  // namespace batched_gesvdj
