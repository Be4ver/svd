#pragma once
// Paired-panel 3-term FP16 mixed-precision Householder QR (from mixed_factor),
// adapted as an inline MIX phase inside blocked_jacobi_fused (single kernel launch).
#include <kernel_operator.h>
#include "mp_fast_qr_layout.hpp"
#include "rectangular_args.hpp"
#include "rectangular_device.hpp"
#include "solve_product.hpp"

namespace fast_qr {
using namespace AscendC;

#if defined(__CCE_AICORE__)
#define FAST_QR_INLINE __aicore__ inline
#else
#define FAST_QR_INLINE inline
#endif

// Supports optional early-stop activeEnd <= width (multiple of 64) for rank-deficient null QR.
struct QrEpoch {
    int start, base, depth, cols, rank;
    bool pair, front, overlap;
    int yBank;
    static FAST_QR_INLINE bool CanPair(int d, int w) {
        return d >= 1024 && w >= 1024 && d * w >= 3000000;
    }
    FAST_QR_INLINE QrEpoch(int s, int ld, int width, int activeEnd, bool reverse) {
        start = reverse ? activeEnd - 64 - s : s;
        const int lo = start & ~127;
        const int d = ld - lo;
        const int w = (reverse ? width : activeEnd) - lo;
        const bool large = CanPair(d, w);
        pair = (large || reverse) && start != lo;
        front = large && !reverse && !pair;
        base = pair ? lo : start;
        depth = ld - base;
        cols = reverse ? width - base : front ? 64 : activeEnd - start - 64;
        rank = pair ? 128 : 64;
        yBank = reverse ? 0 : (base & 128) * ld;
        overlap = !reverse && pair && CanPair(depth - 128, cols);
    }
    FAST_QR_INLINE int ProjectionGroup() const {
        return pair && depth * cols >= 18000000 ? 512 : 256;
    }
};

#ifdef __DAV_C220_VEC__
__aicore__ inline float ColumnScale(float x) {
    if (!(x > 0.f)) return 1.f;
    union Bits { float f; uint32_t u; } bits;
    bits.f = x;
    const int e = int((bits.u >> 23) & 255) - 127;
    const int shift = 6 - e;
    bits.u = uint32_t(127 + min(120, max(-120, shift))) << 23;
    return bits.f;
}

template<HardEvent event>
__aicore__ inline void VecFence() {
    const auto id = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

// Pack row-major X (n x m) directly into column-major APad (width x pitch) with
// per-column power-of-two scaling into [64, 128). Zero input transpose!
__aicore__ inline void PackAndScaleRows(GM_ADDR srcAddr, GM_ADDR dstAddr, GM_ADDR scaleAddr,
                                        int m, int n, int ld, int width, int pitch) {
    TPipe pipe;
    constexpr int cap = 8192;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (5 * cap + 32) * sizeof(float));
    auto x = storage.Get<float>();
    auto tmp = x[cap * 3], scratch = x[cap * 4], peak = x[cap * 5];
    GlobalTensor<float> src, dst, scale;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(srcAddr));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(dstAddr));
    scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scaleAddr));

    constexpr int slots = 3;
    const int lane = GetBlockIdx(), lanes = GetBlockNum() * 2;
    TEventID freeEv[slots], readyEv[slots], doneEv[slots];
#pragma unroll
    for (int i = 0; i < slots; ++i)
        Duplicate(x[i * cap], 0.f, ld);
    peak.SetValue(0, 1.f);
    VecFence<HardEvent::S_MTE3>();
    VecFence<HardEvent::V_MTE3>();
    for (int j = n + lane; j < width; j += lanes) {
        DataCopy(dst[static_cast<int64_t>(j) * pitch], x, ld);
        DataCopyPad(scale[j], peak, DataCopyExtParams{1, 4, 0, 0, 0});
    }
    VecFence<HardEvent::MTE3_V>();
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        freeEv[i] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        readyEv[i] = pipe.AllocEventID<HardEvent::MTE2_V>();
        doneEv[i] = pipe.AllocEventID<HardEvent::V_MTE3>();
        SetFlag<HardEvent::MTE3_MTE2>(freeEv[i]);
    }
    const DataCopyExtParams read{1, uint32_t(4 * m), 0, 0, 0};
    const DataCopyPadExtParams<float> pad{true, 0, uint8_t((-m) & 7), 0.f};
    const DataCopyExtParams write{1, uint32_t(4 * ld), 0, 0, 0};
    int next = 0, slot = 0;
    for (int col = lane; col < n + lanes; col += lanes) {
        if (col < n) {
            auto line = x[next * cap];
            WaitFlag<HardEvent::MTE3_MTE2>(freeEv[next]);
            DataCopyPad(line, src[static_cast<int64_t>(col) * m], read, pad);
            SetFlag<HardEvent::MTE2_V>(readyEv[next]);
            next = next == slots - 1 ? 0 : next + 1;
        }
        if (col == lane) continue;
        const int j = col - lanes;
        auto line = x[slot * cap];
        WaitFlag<HardEvent::MTE2_V>(readyEv[slot]);
        Abs(tmp, line, ld);
        PipeBarrier<PIPE_V>();
        auto value = peak[slot * 8];
        ReduceMax(value, tmp, scratch, ld, false);
        VecFence<HardEvent::V_S>();
        const float factor = ColumnScale(value.GetValue(0));
        value.SetValue(0, factor);
        VecFence<HardEvent::S_MTE3>();
        DataCopyPad(scale[j], value, DataCopyExtParams{1, 4, 0, 0, 0});
        Muls(line, line, factor, ld);
        SetFlag<HardEvent::V_MTE3>(doneEv[slot]);
        WaitFlag<HardEvent::V_MTE3>(doneEv[slot]);
        DataCopyPad(dst[static_cast<int64_t>(j) * pitch], line, write);
        SetFlag<HardEvent::MTE3_MTE2>(freeEv[slot]);
        slot = slot == slots - 1 ? 0 : slot + 1;
    }
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        WaitFlag<HardEvent::MTE3_MTE2>(freeEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(freeEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(readyEv[i]);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(doneEv[i]);
    }
    PipeBarrier<PIPE_MTE3>();
}

// In-place per-row scaling of already-transposed APad (width x pitch).
__aicore__ inline void ScaleRowsInPlace(GM_ADDR matAddr, GM_ADDR scaleAddr,
                                        int n, int ld, int width, int pitch) {
    TPipe pipe;
    constexpr int cap = 8192;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (5 * cap + 32) * sizeof(float));
    auto x = storage.Get<float>();
    auto tmp = x[cap * 3], scratch = x[cap * 4], peak = x[cap * 5];
    GlobalTensor<float> mat, scale;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matAddr));
    scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scaleAddr));

    constexpr int slots = 3;
    const int lane = GetBlockIdx(), lanes = GetBlockNum() * 2;
    peak.SetValue(0, 1.f);
    VecFence<HardEvent::S_MTE3>();
    for (int j = n + lane; j < width; j += lanes) {
        DataCopyPad(scale[j], peak, DataCopyExtParams{1, 4, 0, 0, 0});
    }
    VecFence<HardEvent::MTE3_V>();
    TEventID freeEv[slots], readyEv[slots], doneEv[slots];
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        freeEv[i] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        readyEv[i] = pipe.AllocEventID<HardEvent::MTE2_V>();
        doneEv[i] = pipe.AllocEventID<HardEvent::V_MTE3>();
        SetFlag<HardEvent::MTE3_MTE2>(freeEv[i]);
    }
    int next = 0, slot = 0;
    for (int col = lane; col < n + lanes; col += lanes) {
        if (col < n) {
            auto line = x[next * cap];
            WaitFlag<HardEvent::MTE3_MTE2>(freeEv[next]);
            DataCopy(line, mat[static_cast<int64_t>(col) * pitch], ld);
            SetFlag<HardEvent::MTE2_V>(readyEv[next]);
            next = next == slots - 1 ? 0 : next + 1;
        }
        if (col == lane) continue;
        const int j = col - lanes;
        auto line = x[slot * cap];
        WaitFlag<HardEvent::MTE2_V>(readyEv[slot]);
        Abs(tmp, line, ld);
        PipeBarrier<PIPE_V>();
        auto value = peak[slot * 8];
        ReduceMax(value, tmp, scratch, ld, false);
        VecFence<HardEvent::V_S>();
        const float factor = ColumnScale(value.GetValue(0));
        value.SetValue(0, factor);
        VecFence<HardEvent::S_MTE3>();
        DataCopyPad(scale[j], value, DataCopyExtParams{1, 4, 0, 0, 0});
        Muls(line, line, factor, ld);
        SetFlag<HardEvent::V_MTE3>(doneEv[slot]);
        WaitFlag<HardEvent::V_MTE3>(doneEv[slot]);
        DataCopy(mat[static_cast<int64_t>(j) * pitch], line, ld);
        SetFlag<HardEvent::MTE3_MTE2>(freeEv[slot]);
        slot = slot == slots - 1 ? 0 : slot + 1;
    }
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        WaitFlag<HardEvent::MTE3_MTE2>(freeEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(freeEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(readyEv[i]);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(doneEv[i]);
    }
    PipeBarrier<PIPE_MTE3>();
}

// Unscale upper triangle of column-major APad and zero below the diagonal in place,
// preparing APad for direct transpose into row-major upper triangular R (n x n).
__aicore__ inline void UnscaleAndMaskRInPlace(GM_ADDR matAddr, GM_ADDR scaleAddr,
                                              int n, int pitch) {
    TPipe pipe;
    constexpr int cap = 8192;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, (4 * cap + 32) * sizeof(float));
    auto x = storage.Get<float>();
    auto d = x[cap * 3];
    GlobalTensor<float> mat, scale;
    mat.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matAddr));
    scale.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(scaleAddr));
    DataCopy(d, scale, (n + 7) & ~7);
    VecFence<HardEvent::MTE2_S>();

    constexpr int slots = 3;
    const int lane = GetBlockIdx(), lanes = GetBlockNum() * 2;
    const int nPad = (n + 7) & ~7;
    TEventID freeEv[slots], readyEv[slots], doneEv[slots], m3vEv[slots];
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        freeEv[i] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        readyEv[i] = pipe.AllocEventID<HardEvent::MTE2_V>();
        doneEv[i] = pipe.AllocEventID<HardEvent::V_MTE3>();
        m3vEv[i] = pipe.AllocEventID<HardEvent::MTE3_V>();
        SetFlag<HardEvent::MTE3_MTE2>(freeEv[i]);
        SetFlag<HardEvent::MTE3_V>(m3vEv[i]);
    }
    const DataCopyExtParams write{1, uint32_t(n * 4), 0, 0, 0};
    int next = 0, slot = 0;
    for (int col = lane; col < n + lanes; col += lanes) {
        if (col < n) {
            auto line = x[next * cap];
            const int len = col + 1;
            const int aligned = (len + 7) & ~7;
            const DataCopyExtParams read{1, uint32_t(len * 4), 0, 0, 0};
            const DataCopyPadExtParams<float> pad{true, 0, uint8_t(aligned - len), 0.f};
            WaitFlag<HardEvent::MTE3_MTE2>(freeEv[next]);
            DataCopyPad(line, mat[static_cast<int64_t>(col) * pitch], read, pad);
            SetFlag<HardEvent::MTE2_V>(readyEv[next]);
            next = next == slots - 1 ? 0 : next + 1;
        }
        if (col == lane) continue;
        const int j = col - lanes;
        auto line = x[slot * cap];
        const int len = j + 1;
        const int aligned = (len + 7) & ~7;
        WaitFlag<HardEvent::MTE2_V>(readyEv[slot]);
        WaitFlag<HardEvent::MTE3_V>(m3vEv[slot]);
        Muls(line, line, 1.f / d.GetValue(j), aligned);
        if (aligned < nPad) Duplicate(line[aligned], 0.f, nPad - aligned);
        SetFlag<HardEvent::V_MTE3>(doneEv[slot]);
        WaitFlag<HardEvent::V_MTE3>(doneEv[slot]);
        DataCopyPad(mat[static_cast<int64_t>(j) * pitch], line, write);
        SetFlag<HardEvent::MTE3_MTE2>(freeEv[slot]);
        SetFlag<HardEvent::MTE3_V>(m3vEv[slot]);
        slot = slot == slots - 1 ? 0 : slot + 1;
    }
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        WaitFlag<HardEvent::MTE3_MTE2>(freeEv[i]);
        WaitFlag<HardEvent::MTE3_V>(m3vEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(freeEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(readyEv[i]);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(doneEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE3_V>(m3vEv[i]);
    }
    PipeBarrier<PIPE_MTE3>();
}

// Contiguous row copy + 1/4096 unscale from QPad (n x pitch) into row-major Q^T (n x m).
// Eliminates redundant transpose+re-transpose on qrBasis, qrRight, and qrNull!
__aicore__ inline void ExtractQScaledCopy(GM_ADDR qPadAddr, GM_ADDR qOutAddr,
                                          int m, int n, int pitch) {
    TPipe pipe;
    constexpr int cap = 8192;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage, 3 * cap * sizeof(float));
    auto x = storage.Get<float>();
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qPadAddr));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qOutAddr));

    constexpr int slots = 3;
    const int lane = GetBlockIdx(), lanes = GetBlockNum() * 2;
    const int mPad = (m + 7) & ~7;
    TEventID freeEv[slots], readyEv[slots], doneEv[slots];
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        freeEv[i] = pipe.AllocEventID<HardEvent::MTE3_MTE2>();
        readyEv[i] = pipe.AllocEventID<HardEvent::MTE2_V>();
        doneEv[i] = pipe.AllocEventID<HardEvent::V_MTE3>();
        SetFlag<HardEvent::MTE3_MTE2>(freeEv[i]);
    }
    const DataCopyExtParams read{1, uint32_t(m * 4), 0, 0, 0};
    const DataCopyPadExtParams<float> pad{true, 0, uint8_t(mPad - m), 0.f};
    const DataCopyExtParams write{1, uint32_t(m * 4), 0, 0, 0};
    int next = 0, slot = 0;
    for (int col = lane; col < n + lanes; col += lanes) {
        if (col < n) {
            auto line = x[next * cap];
            WaitFlag<HardEvent::MTE3_MTE2>(freeEv[next]);
            DataCopyPad(line, src[static_cast<int64_t>(col) * pitch], read, pad);
            SetFlag<HardEvent::MTE2_V>(readyEv[next]);
            next = next == slots - 1 ? 0 : next + 1;
        }
        if (col == lane) continue;
        const int j = col - lanes;
        auto line = x[slot * cap];
        WaitFlag<HardEvent::MTE2_V>(readyEv[slot]);
        Muls(line, line, 1.f / 4096.f, mPad);
        SetFlag<HardEvent::V_MTE3>(doneEv[slot]);
        WaitFlag<HardEvent::V_MTE3>(doneEv[slot]);
        DataCopyPad(dst[static_cast<int64_t>(j) * m], line, write);
        SetFlag<HardEvent::MTE3_MTE2>(freeEv[slot]);
        slot = slot == slots - 1 ? 0 : slot + 1;
    }
#pragma unroll
    for (int i = 0; i < slots; ++i) {
        WaitFlag<HardEvent::MTE3_MTE2>(freeEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(freeEv[i]);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(readyEv[i]);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(doneEv[i]);
    }
    PipeBarrier<PIPE_MTE3>();
}

// Fused 64x64 double-buffered transpose + 1/4096 unscale from QPad (n x pitch)
// into row-major Q (m x n). Single HBM pass!
__aicore__ inline void ExtractQScaledTranspose(GM_ADDR qPadAddr, GM_ADDR qOutAddr,
                                               int m, int n, int pitch) {
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    pipe.InitBuffer(buf, 5 * 4096 * 4);
    auto base = buf.Get<float>();
    auto x0 = base, x1 = base[4096], y0 = base[8192], y1 = base[12288];
    auto offsets = base[16384].ReinterpretCast<uint32_t>();
    GlobalTensor<float> input, output;
    input.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qPadAddr));
    output.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(qOutAddr));
    const int blocks = (n + 63) / 64;
    const int total = blocks * ((m + 63) / 64);
    const int first = GetBlockIdx();
    if (first < total) {
        for (int j = 0; j < 64; ++j) offsets.SetValue(j, 256 * j);
        PipeBarrier<PIPE_ALL>();
        auto idx = offsets.ReinterpretCast<int32_t>();
        for (int i = 1; i < 64; ++i) Adds(idx[64 * i], idx, i * 4, 64);
        PipeBarrier<PIPE_ALL>();
    }
    TEventID m2v[2], v2m2[2], v2m3[2], m3v[2];
    for (int s = 0; s < 2; ++s) {
        m2v[s] = pipe.AllocEventID<HardEvent::MTE2_V>();
        v2m2[s] = pipe.AllocEventID<HardEvent::V_MTE2>();
        v2m3[s] = pipe.AllocEventID<HardEvent::V_MTE3>();
        m3v[s] = pipe.AllocEventID<HardEvent::MTE3_V>();
        SetFlag<HardEvent::V_MTE2>(v2m2[s]);
        SetFlag<HardEvent::MTE3_V>(m3v[s]);
    }
    if (first < total) paco::LoadLayoutTileT(x0, x1, input, 0, first, blocks, m, n, pitch, v2m2, m2v);
    int slot = 0;
    for (int id = first; id < total; id += 40, slot ^= 1) {
        if (id + 40 < total) paco::LoadLayoutTileT(x0, x1, input, slot ^ 1, id + 40, blocks, m, n, pitch, v2m2, m2v);
        const int r = id / blocks * 64, c = id % blocks * 64;
        const int h = min(64, m - r), w = min(64, n - c);
        auto x = slot ? x1 : x0, y = slot ? y1 : y0;
        WaitFlag<HardEvent::MTE2_V>(m2v[slot]);
        WaitFlag<HardEvent::MTE3_V>(m3v[slot]);
        Gather(y, x, offsets, 0, 4096);
        SetFlag<HardEvent::V_MTE2>(v2m2[slot]);
        PipeBarrier<PIPE_V>();
        Muls(y, y, 1.f / 4096.f, 4096);
        SetFlag<HardEvent::V_MTE3>(v2m3[slot]);
        WaitFlag<HardEvent::V_MTE3>(v2m3[slot]);
        input_vector::Store(output[static_cast<int64_t>(r) * n + c], y, h, w, n, 64);
        SetFlag<HardEvent::MTE3_V>(m3v[slot]);
    }
    for (int s = 0; s < 2; ++s) {
        WaitFlag<HardEvent::V_MTE2>(v2m2[s]);
        WaitFlag<HardEvent::MTE3_V>(m3v[s]);
        pipe.ReleaseEventID<HardEvent::MTE2_V>(m2v[s]);
        pipe.ReleaseEventID<HardEvent::V_MTE2>(v2m2[s]);
        pipe.ReleaseEventID<HardEvent::V_MTE3>(v2m3[s]);
        pipe.ReleaseEventID<HardEvent::MTE3_V>(m3v[s]);
    }
    PipeBarrier<PIPE_MTE3>();
}

class QrPanel {
public:
    __aicore__ inline void Init(TPipe &pipe, GM_ADDR matrix, GM_ADDR taus,
                                GM_ADDR workspace, int ld) {
        padM = ld;
        pitch = QrPitch(ld);
        APad.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matrix));
        tau.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(taus));
        W.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        T = W[kGramWords];
        Y = W[kGramWords + 64 * 64];
        pipe.InitBuffer(aQueueIn, 1, 2 * chunkSize * sizeof(float));
        pipe.InitBuffer(bQueueIn, 1, chunkSize * sizeof(float));
        pipe.InitBuffer(aQueueOut, 1, chunkSize * sizeof(float));
        pipe.InitBuffer(tQueueDst, 1, 1024 * sizeof(float));
        pipe.InitBuffer(tauQueueOut, 2, 32 * sizeof(float));
        pipe.InitBuffer(workQueue, (chunkSize + 1024) * sizeof(float));
    }

    static constexpr int pairs = 32;
    static constexpr int width = pairs * 2;
    static constexpr int gramStride = pairs * 8;
    static constexpr int tauBase = 2 * gramStride;
    static constexpr int bankStride = 1024;

    __aicore__ inline void PanelBarrier() {
        CrossCoreSetFlag<0x0, PIPE_MTE3>(0);
        CrossCoreWaitFlag(0);
    }

    __aicore__ inline void Factor(int id, int start, int n, int archive, bool second, int yBank) {
        Y = W[kGramWords + 4096 + yBank + (second ? 64 * padM + 64 : 0)];
        if (archive) T = W[archive + start * width];
        const bool needT = archive || start + width < n;
        const int active = needT ? pairs : (n - start + 1) / 2;
        if (id < active) {
            Compute(id, start, needT, active, second, yBank);
        } else {
            for (int k = 0; k < active + 2 * int(needT); ++k) PanelBarrier();
            CrossCoreSetFlag<2, PIPE_MTE3>(1);
        }
    }

    __aicore__ inline void Identity(GlobalTensor<float> q, int cols, int lane, int lanes) {
        auto x = aQueueOut.AllocTensor<float>();
        for (int j = lane; j < cols; j += lanes) {
            Duplicate(x, 0.f, padM);
            x.SetValue(j, 4096.f);
            StoreLine(q[static_cast<int64_t>(j) * pitch], x, padM);
        }
        aQueueOut.FreeTensor(x);
    }

    __aicore__ inline void Reload(int start, int rank, int lane, int lanes) {
        const int depth = padM - start;
        auto x = aQueueIn.AllocTensor<float>();
        const int read = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
        for (int j = lane; j < rank; j += lanes) {
            DataCopy(x, APad[static_cast<int64_t>(start + j) * pitch + start], depth);
            SetFlag<HardEvent::MTE2_V>(read);
            WaitFlag<HardEvent::MTE2_V>(read);
            Duplicate(x, 0.f, j + 1);
            x.SetValue(j, 1.f);
            StoreLine(Y[static_cast<int64_t>(j) * depth], x, depth);
        }
        aQueueIn.FreeTensor(x);
        PanelBarrier();
        CrossCoreSetFlag<2, PIPE_MTE3>(1);
    }

    __aicore__ inline void Split(GlobalTensor<float> src, GlobalTensor<half> dst,
                                 int size, float scale, int lane, int lanes) {
        const int chunk = size >= 163840 ? 4096 : 2048;
        auto x = aQueueIn.AllocTensor<float>();
        auto temp = workQueue.Get<float>();
        auto digits = aQueueOut.AllocTensor<half>();
        auto pipe = GetTPipePtr();
        TEventID read[2], freeEv[2];
        const auto publish = pipe->FetchEventID(HardEvent::V_MTE3);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            read[s] = pipe->AllocEventID<HardEvent::MTE2_V>();
            freeEv[s] = pipe->AllocEventID<HardEvent::MTE3_MTE2>();
            SetFlag<HardEvent::MTE3_MTE2>(freeEv[s]);
        }
        int slot = 0;
        for (int i = lane * chunk; i < size + lanes * chunk; i += lanes * chunk) {
            if (i < size) {
                WaitFlag<HardEvent::MTE3_MTE2>(freeEv[slot]);
                DataCopy(x[slot * 4096], src[i], min(chunk, size - i));
                SetFlag<HardEvent::MTE2_V>(read[slot]);
            }
            slot ^= 1;
            const int last = i - lanes * chunk;
            if (last < 0) continue;
            const int len = min(chunk, size - last);
            auto val = x[slot * 4096];
            auto out = digits[slot * 8192];
            WaitFlag<HardEvent::MTE2_V>(read[slot]);
            Muls(val, val, scale, len);
            PipeBarrier<PIPE_V>();
            Cast(out, val, RoundMode::CAST_RINT, len);
            PipeBarrier<PIPE_V>();
            Cast(temp, out, RoundMode::CAST_NONE, len);
            PipeBarrier<PIPE_V>();
            Sub(temp, val, temp, len);
            PipeBarrier<PIPE_V>();
            Cast(out[len], temp, RoundMode::CAST_RINT, len);
            SetFlag<HardEvent::V_MTE3>(publish);
            WaitFlag<HardEvent::V_MTE3>(publish);
            DataCopy(dst[last], out, len);
            DataCopy(dst[size + last], out[len], len);
            SetFlag<HardEvent::MTE3_MTE2>(freeEv[slot]);
        }
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            WaitFlag<HardEvent::MTE3_MTE2>(freeEv[s]);
            pipe->ReleaseEventID<HardEvent::MTE3_MTE2>(freeEv[s]);
            pipe->ReleaseEventID<HardEvent::MTE2_V>(read[s]);
        }
        aQueueIn.FreeTensor(x);
        aQueueOut.FreeTensor(digits);
    }

private:
    __aicore__ inline void StoreLine(GlobalTensor<float> dst, LocalTensor<float> x, int len) {
        const int scalar = GetTPipePtr()->FetchEventID(HardEvent::S_MTE3);
        const int vector = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
        const int reuse = GetTPipePtr()->FetchEventID(HardEvent::MTE3_V);
        const int load = GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2);
        SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
        SetFlag<HardEvent::V_MTE3>(vector); WaitFlag<HardEvent::V_MTE3>(vector);
        DataCopy(dst, x, len);
        SetFlag<HardEvent::MTE3_V>(reuse); WaitFlag<HardEvent::MTE3_V>(reuse);
        SetFlag<HardEvent::MTE3_MTE2>(load); WaitFlag<HardEvent::MTE3_MTE2>(load);
    }

    __aicore__ inline void TwoDots(LocalTensor<float> a, int stride, LocalTensor<float> b,
                                   int len, LocalTensor<float> tmp, LocalTensor<float> sums) {
        Mul(tmp, a, b, len);
        ReduceSum(sums, tmp, tmp, len);
        Mul(tmp, a[stride], b, len);
        ReduceSum(sums[8], tmp, tmp, len);
    }

    __aicore__ inline void Compute(int id, int start, bool needT, int active, bool second, int yBank) {
        const int n = padM - start;
        const int col = id * 2;
        const int64_t base = static_cast<int64_t>(start + col) * pitch + start;
        LocalTensor<float> work = workQueue.Get<float>();
        LocalTensor<float> a = aQueueIn.AllocTensor<float>();
        LocalTensor<float> b = bQueueIn.AllocTensor<float>();
        LocalTensor<float> tmp = aQueueOut.AllocTensor<float>();
        LocalTensor<float> t = tQueueDst.AllocTensor<float>();
        LocalTensor<float> scales = tauQueueOut.AllocTensor<float>();
        auto dots = work[512];
        auto params = work[544];
        auto packet = work[576];
        auto y1 = work[1024];
        int read = GetTPipePtr()->FetchEventID(HardEvent::MTE2_V);
        int reuse = GetTPipePtr()->FetchEventID(HardEvent::V_MTE2);
        int publish = GetTPipePtr()->FetchEventID(HardEvent::V_MTE3);
        int scalar = GetTPipePtr()->FetchEventID(HardEvent::S_MTE3);
        DataCopyParams copy{2, static_cast<uint16_t>(n / 8),
                            static_cast<uint16_t>((pitch - n) / 8), 0};
        DataCopy(a, APad[base], copy);
        SetFlag<HardEvent::MTE2_V>(read);
        WaitFlag<HardEvent::MTE2_V>(read);
        for (int k = 0; k < id; ++k) {
            PanelBarrier();
            DataCopy(params, W[tauBase + k * 8], 8);
            DataCopy(b, Y[2 * k * padM], n);
            SetFlag<HardEvent::MTE2_V>(read);
            DataCopy(y1, Y[(2 * k + 1) * padM], n);
            WaitFlag<HardEvent::MTE2_V>(read);
            SetFlag<HardEvent::MTE2_V>(read);
            TwoDots(a, n, b, n, tmp, dots);
            float s = -params.GetValue(0);
            Axpy(a, b, s * dots.GetValue(0), n);
            Axpy(a[n], b, s * dots.GetValue(8), n);
            WaitFlag<HardEvent::MTE2_V>(read);
            TwoDots(a, n, y1, n, tmp, dots);
            s = -params.GetValue(1);
            Axpy(a, y1, s * dots.GetValue(0), n);
            Axpy(a[n], y1, s * dots.GetValue(8), n);
            SetFlag<HardEvent::V_MTE2>(reuse);
            WaitFlag<HardEvent::V_MTE2>(reuse);
        }

        if (second) Duplicate(t[256], 0.f, 64);
        float beta[2], weights[2];
        for (int i = 0; i < 2; ++i) {
            auto x = a[i * n];
            const int pivot = col + i;
            Copy(t[128 + 64 * i], x, 64, 1, {1, 1, 8, 8});
            Duplicate<float>(x, 0.0f, pivot + 1);
            Mul(tmp, x, x, n);
            ReduceSum(dots, tmp, tmp, n);
            float x0 = t.GetValue(128 + 64 * i + pivot);
            float tail2 = dots.GetValue(0);
            float undo = 1.f;
            // Two 2^60 passes lift even the smallest FP32 subnormal tail (~2^-149)
            // so tail2 >= 2^-58 is always full-precision normal FP32 before sqrt.
            for (int sc = 0; sc < 2 && tail2 < 1.e-30f && x0 > -1.e-15f && x0 < 1.e-15f; ++sc) {
                constexpr float up = 0x1p60f;
                Muls(x, x, up, n);
                x0 *= up;
                undo *= 0x1p-60f;
                Mul(tmp, x, x, n);
                ReduceSum(dots, tmp, tmp, n);
                tail2 = dots.GetValue(0);
            }
            if (tail2 == 0.f) {
                beta[i] = x0 * undo;
                weights[i] = 0.f;
                Duplicate<float>(x, 0.f, n);
            } else {
                const float norm = sqrt(tail2 + x0 * x0);
                const float b0 = x0 < 0.f ? norm : -norm;
                beta[i] = b0 * undo;
                weights[i] = 1.f - x0 / b0;
                Muls(x, x, 1.f / (x0 - b0), n);
                x.SetValue(pivot, 1.f);
            }
            scales.SetValue(i, weights[i]);
            SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
            SetFlag<HardEvent::V_MTE3>(publish); WaitFlag<HardEvent::V_MTE3>(publish);
            if (second) DataCopy(W[kGramWords + 4096 + yBank + (col + i + 64) * padM], t[256], 64);
            DataCopy(Y[(col + i) * padM], x, n);
            if (i == 0) {
                Mul(tmp, a[n], x, n);
                ReduceSum(dots, tmp, tmp, n);
                Axpy(a[n], x, -weights[0] * dots.GetValue(0), n);
            }
        }
        SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
        DataCopy(W[tauBase + id * 8], scales, 8);
        PanelBarrier();

        if (needT) {
            Mul(tmp, a, a[n], n);
            ReduceSum(dots, tmp, tmp, n);
            const float inner = dots.GetValue(0);
            const int diag = (id % 2) * bankStride + id * 8;
            packet.SetValue(0, weights[0]);
            packet.SetValue(1, weights[1]);
            packet.SetValue(2, inner);
            SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
            DataCopy(W[diag], packet, 8);
            PanelBarrier();
            Duplicate<float>(t, 0.0f, width * 2);
            Duplicate<float>(work, 0.0f, gramStride * 2);
            const float off = -weights[1] * (-weights[0] * inner);
            t.SetValue(col, -weights[0]);
            t.SetValue(col + 1, off);
            t.SetValue(width + col + 1, -weights[1]);
            work.SetValue(id * 8, -weights[0]);
            work.SetValue(id * 8 + 1, off);
            work.SetValue(gramStride + id * 8 + 1, -weights[1]);
            Duplicate<float>(packet, 0.0f, 16);
            for (int k = id + 1; k < pairs; ++k) {
                const int bank = (k % 2) * bankStride;
                DataCopy(b, Y[2 * k * padM], n);
                SetFlag<HardEvent::MTE2_V>(read);
                DataCopy(y1, Y[(2 * k + 1) * padM], n);
                WaitFlag<HardEvent::MTE2_V>(read);
                SetFlag<HardEvent::MTE2_V>(read);
                TwoDots(a, n, b, n, tmp, dots);
                WaitFlag<HardEvent::MTE2_V>(read);
                TwoDots(a, n, y1, n, tmp, dots[16]);
                SetFlag<HardEvent::V_MTE2>(reuse);
                WaitFlag<HardEvent::V_MTE2>(reuse);
                packet.SetValue(0, dots.GetValue(0));
                packet.SetValue(1, dots.GetValue(8));
                packet.SetValue(8, dots.GetValue(16));
                packet.SetValue(9, dots.GetValue(24));
                SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
                DataCopy(W[bank + id * 8], packet, 8);
                DataCopy(W[bank + gramStride + id * 8], packet[8], 8);
                PanelBarrier();
                DataCopy(b, W[bank], 2 * gramStride);
                SetFlag<HardEvent::MTE2_V>(read); WaitFlag<HardEvent::MTE2_V>(read);
                Duplicate<float>(tmp, 0.0f, 4 * gramStride);
                Mul(tmp, work, b, k * 8);
                Mul(tmp[gramStride], work[gramStride], b, k * 8);
                Mul(tmp[2 * gramStride], work, b[gramStride], k * 8);
                Mul(tmp[3 * gramStride], work[gramStride], b[gramStride], k * 8);
                Duplicate<float>(dots[128], 0.0f, 32);
                WholeReduceSum(dots[128], tmp, 64, 16, 2, 1, 8);
                WholeReduceSum(dots, dots[128], 8, 4, 8, 1, 1);
                SetFlag<HardEvent::V_MTE2>(reuse); WaitFlag<HardEvent::V_MTE2>(reuse);
                float s0 = -b.GetValue(k * 8);
                float s1 = -b.GetValue(k * 8 + 1);
                float cross = b.GetValue(k * 8 + 2);
                for (int j = 0; j < 2; ++j) {
                    const float c0 = s0 * dots.GetValue(j * 8);
                    const float c1 = s1 * (dots.GetValue(16 + j * 8) + cross * c0);
                    t.SetValue(j * width + 2 * k, c0);
                    t.SetValue(j * width + 2 * k + 1, c1);
                    work.SetValue(j * gramStride + 8 * k, c0);
                    work.SetValue(j * gramStride + 8 * k + 1, c1);
                }
            }
            SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
            DataCopy(T[col * width], t, 2 * width);
        } else {
            for (int k = id + 1; k < active; ++k) PanelBarrier();
        }
        if (needT) PanelBarrier();
        CrossCoreSetFlag<0x2, PIPE_MTE3>(1);
        for (int i = 0; i < 2; ++i) {
            if (col + i > 0) Copy(a[i * n], t[128 + 64 * i], col + i, 1, {1, 1, 8, 8});
            a.SetValue(i * n + col + i, beta[i]);
        }
        SetFlag<HardEvent::V_MTE3>(publish); WaitFlag<HardEvent::V_MTE3>(publish);
        SetFlag<HardEvent::S_MTE3>(scalar); WaitFlag<HardEvent::S_MTE3>(scalar);
        DataCopyExtParams tauCopy{1, 2 * sizeof(float), 0, 0, 0};
        DataCopyPad(tau[start + col], scales, tauCopy);
        DataCopyParams out{2, static_cast<uint16_t>(n / 8), 0,
                           static_cast<uint16_t>((pitch - n) / 8)};
        DataCopy(APad[base], a, out);
        tauQueueOut.FreeTensor(scales);
        aQueueIn.FreeTensor(a);
        bQueueIn.FreeTensor(b);
        aQueueOut.FreeTensor(tmp);
        tQueueDst.FreeTensor(t);
    }

    int padM, pitch;
    static constexpr int chunkSize = 8192;
    TQue<QuePosition::VECIN, 1> aQueueIn;
    TQue<QuePosition::VECIN, 1> bQueueIn;
    TQue<QuePosition::VECOUT, 1> aQueueOut;
    TBuf<QuePosition::VECCALC> workQueue;
    TQue<QuePosition::VECOUT, 1> tQueueDst;
    TQue<QuePosition::VECOUT, 2> tauQueueOut;

    GlobalTensor<float> APad, tau, T, W, Y;
};
#endif

#ifdef __DAV_C220_CUBE__
class QrCube {
    TQue<TPosition::A1, 2> qa;
    TQue<TPosition::B1, 2> qb;
    TQue<TPosition::A2, 2> za;
    TQue<TPosition::B2, 2> zb;
    TBuf<TPosition::CO1> cc;
    int head = 0;

    template<class T, bool transposed, int k = 64>
    __aicore__ inline void Step(LocalTensor<T> x, LocalTensor<T> y,
                                LocalTensor<float> acc, int m, int n,
                                int ia, int ib, bool first, bool last) {
        auto a = za.AllocTensor<T>();
        auto b = zb.AllocTensor<T>();
        LoadData3DParamsV2Pro pa;
        pa.channelSize = k;
        pa.extConfig = (uint64_t(m) << 16) | k;
        LoadData(a, x[ia * m], pa);
        if constexpr (transposed) {
            LoadData2dParams pb;
            pb.startIndex = ib * n / 128;
            pb.repeatTimes = 64 * n / 128;
            pb.srcStride = 1;
            LoadData(b, y, pb);
        } else {
            LoadData3DParamsV2Pro pb;
            pb.channelSize = n;
            pb.extConfig = (uint64_t(k) << 16) | uint64_t(n);
            pb.fMatrixCtrl = true;
            LoadData(b, y[ib * (32 / sizeof(T))], pb);
        }
        za.EnQue(a);
        zb.EnQue(b);
        a = za.DeQue<T>();
        b = zb.DeQue<T>();
        MmadParams p;
        p.m = m;
        p.n = n;
        p.k = k;
        p.unitFlag = last ? 3 : 2;
        p.cmatrixInitVal = first;
        Mmad(acc, a, b, p);
        za.FreeTensor(a);
        zb.FreeTensor(b);
    }

    __aicore__ inline void Store(GlobalTensor<float> dst, LocalTensor<float> acc,
                                 int m, int n, int stride, bool add) {
        FixpipeParamsV220 p;
        p.unitFlag = 3;
        p.mSize = m;
        p.nSize = n;
        p.srcStride = m;
        p.dstStride = stride;
        if (add) SetAtomicAdd<float>();
        Fixpipe(dst, acc, p);
        if (add) SetAtomicNone();
        head ^= 16384;
    }

public:
    __aicore__ inline void Init(TPipe &pipe) {
        pipe.InitBuffer(qa, 2, 131072);
        pipe.InitBuffer(qb, 2, 131072);
        pipe.InitBuffer(za, 2, 32768);
        pipe.InitBuffer(zb, 2, 32768);
        pipe.InitBuffer(cc, 131072);
        SetHF32Mode(false);
        SetAtomicNone();
    }

    __aicore__ inline void FetchProject(GlobalTensor<float> c, GlobalTensor<float> y,
                                        int rows, int len, int ld, int rightStride, int rank) {
        auto a = qa.AllocTensor<float>();
        auto b = qb.AllocTensor<float>();
        Nd2NzParams copy{1, uint16_t(rows), uint16_t(len), 0, uint16_t(ld),
                         uint16_t(rows), 1, 1};
        DataCopy(a, c, copy);
        qa.EnQue(a);
        copy.nValue = copy.dstNzC0Stride = rank;
        copy.srcDValue = rightStride;
        DataCopy(b, y, copy);
        qb.EnQue(b);
    }

    __aicore__ inline void Project(GlobalTensor<float> c, GlobalTensor<float> y,
                                   GlobalTensor<float> p, int rows, int depth,
                                   int ld, int rightStride, bool add, int rank = 64) {
        static constexpr uint8_t pad[4]{};
        Load3DSetFMatrixCal(1, rows, pad);
        auto acc = cc.Get<float>()[head];
        FetchProject(c, y, rows, min(256, depth), ld, rightStride, rank);
        for (int k = 0; k < depth; k += 256) {
            const int len = min(256, depth - k);
            if (k + 256 < depth)
                FetchProject(c[k + 256], y[k + 256], rows, min(256, depth - k - 256),
                             ld, rightStride, rank);
            auto a = qa.DeQue<float>();
            auto b = qb.DeQue<float>();
            for (int i = 0; i < len; i += 64)
                Step<float, true>(a, b, acc, rows, rank, i, i, k + i == 0, k + i + 64 == depth);
            qa.FreeTensor(a);
            qb.FreeTensor(b);
        }
        Store(p, acc, rows, rank, rank, add);
    }

    __aicore__ inline void Transform(GlobalTensor<float> t, GlobalTensor<float> y,
                                     GlobalTensor<float> z, int n, int depth, int ld) {
        static constexpr uint8_t pad[4]{};
        Load3DSetFMatrixCal(1, 64, pad);
        Load3DSetFMatrixBCal(1, 64, pad);
        auto a = qa.AllocTensor<float>();
        auto b = qb.AllocTensor<float>();
        DataCopy(a, t, Nd2NzParams{1, 64, 64, 0, 64, 64, 1, 1});
        qa.EnQue(a);
        DataCopy(b, y, Nd2NzParams{1, 64, uint16_t(n), 0, uint16_t(ld), 64, 1, 1});
        qb.EnQue(b);
        a = qa.DeQue<float>();
        b = qb.DeQue<float>();
        auto acc = cc.Get<float>()[head];
        Step<float, false>(a, b, acc, 64, n, 0, 0, true, true);
        qa.FreeTensor(a);
        qb.FreeTensor(b);
        Store(z, acc, 64, n, depth, false);
    }

    __aicore__ inline void Couple(GlobalTensor<float> p, GlobalTensor<float> g,
                                  int m, bool reverse) {
        static constexpr uint8_t pad[4]{};
        Load3DSetFMatrixCal(1, m, pad);
        Load3DSetFMatrixBCal(1, 64, pad);
        auto a = qa.AllocTensor<float>();
        auto b = qb.AllocTensor<float>();
        DataCopy(a, p[reverse ? 64 : 0], Nd2NzParams{1, uint16_t(m), 64, 0, 128, uint16_t(m), 1, 1});
        qa.EnQue(a);
        DataCopy(b, g, Nd2NzParams{1, 64, 64, 0, 64, 64, 1, 1});
        qb.EnQue(b);
        a = qa.DeQue<float>();
        b = qb.DeQue<float>();
        auto acc = cc.Get<float>()[head];
        Step<float, false>(a, b, acc, m, 64, 0, 0, true, true);
        qa.FreeTensor(a);
        qb.FreeTensor(b);
        Store(p[reverse ? 0 : 64], acc, m, 64, 128, true);
    }

    __aicore__ inline void FetchDigits(GlobalTensor<half> p, int m, int cols, int rank) {
        auto a = qa.AllocTensor<half>();
        Nd2NzParams ap{1, uint16_t(m), uint16_t(rank), 0, uint16_t(rank), uint16_t(m), 1, 1};
        DataCopy(a, p[rank * cols], ap);
        DataCopy(a[rank * m], p, ap);
        qa.EnQue(a);
    }

    __aicore__ inline void Update(GlobalTensor<half> p, GlobalTensor<half> z,
                                  GlobalTensor<float> c, int rows, int n,
                                  int cols, int depth, int ld, int rank) {
        static constexpr uint8_t pad[4]{};
        Load3DSetFMatrixBCal(1, rank * 2, pad);
        auto b = qb.AllocTensor<half>();
        Nd2NzParams bp{1, uint16_t(rank * 2), uint16_t(n), 0, uint16_t(depth), uint16_t(rank * 2), 1, 1};
        DataCopy(b, z, bp);
        qb.EnQue(b);
        FetchDigits(p, min(128, rows), cols, rank);
        b = qb.DeQue<half>();
        for (int off = 0; off < rows; off += 128) {
            const int m = min(128, rows - off);
            Load3DSetFMatrixCal(1, m, pad);
            if (off + 128 < rows)
                FetchDigits(p[(off + 128) * rank], min(128, rows - off - 128), cols, rank);
            auto a = qa.DeQue<half>();
            auto acc = cc.Get<float>()[head];
            Step<half, false, 128>(a, b, acc, m, n, 0, 0, true, false);
            if (rank == 128) {
                Step<half, false, 128>(a, b, acc, m, n, 128, 128, false, false);
                Step<half, false, 128>(a, b, acc, m, n, 128, 0, false, true);
            } else {
                Step<half, false>(a, b, acc, m, n, 64, 0, false, true);
            }
            qa.FreeTensor(a);
            Store(c[static_cast<int64_t>(off) * ld], acc, m, n, ld, false);
        }
        qb.FreeTensor(b);
    }
};

__aicore__ inline void CubeBarrier() {
    CrossCoreSetFlag<0, PIPE_FIX>(3);
    CrossCoreWaitFlag(3);
}

__aicore__ inline void FarRange(QrCube &op, GlobalTensor<half> ph, GlobalTensor<half> zh,
                                GlobalTensor<float> c, int cols, int depth, int pitch, int rank,
                                int begin, int id, int cores) {
    const int bands = (depth + 127) / 128;
    const int groupRows = cols >= 2048 ? 512 : 128;
    const int total = ((cols - begin + groupRows - 1) / groupRows) * bands;
    for (int tile = id; tile < total; tile += cores) {
        const int j = begin + (tile / bands) * groupRows;
        const int k = (tile % bands) * 128;
        const int m = min(groupRows, cols - j);
        op.Update(ph[j * rank], zh[k], c[static_cast<int64_t>(j) * pitch + k], m,
                  min(128, depth - k), cols, depth, pitch, rank);
    }
}

__aicore__ inline void ProjectRange(QrCube &op, GlobalTensor<float> c,
                                    GlobalTensor<float> y, GlobalTensor<float> z,
                                    GlobalTensor<float> p, GlobalTensor<float> g,
                                    const QrEpoch &e, int cols, int stride, int pitch,
                                    int group, bool makeG, bool reverse) {
    const int rank = e.rank, depth = e.depth;
    const int id = GetBlockIdx(), cores = GetBlockNum();
    auto right = reverse ? z : y;
    auto leftG = reverse ? y[64 * stride] : z;
    auto rightG = reverse ? z : y[64 * stride];
    const int tiles = (cols + 127) / 128;
    const int first = (depth - 1) % group + 1;
    for (int j = id * 128; j < cols; j += cores * 128)
        op.Project(c[static_cast<int64_t>(j) * pitch], right, p[j * rank],
                   min(128, cols - j), first, pitch, stride, false, rank);
    if (makeG && id == cores - 1)
        op.Project(leftG, rightG, g, 64, first, depth, stride, false);
    CubeBarrier();
    if (first < depth) {
        for (int task = id; task < ((depth - first) / group) * tiles; task += cores) {
            const int j = (task % tiles) * 128;
            const int k = first + (task / tiles) * group;
            op.Project(c[static_cast<int64_t>(j) * pitch + k], right[k], p[j * rank],
                       min(128, cols - j), group, pitch, stride, true, rank);
        }
        if (makeG)
            for (int k = first + (cores - 1 - id) * group; k < depth; k += cores * group)
                op.Project(leftG[k], rightG[k], g, 64, group, depth, stride, true);
        CubeBarrier();
    }
    if (rank == 128) {
        for (int j = id * 128; j < cols; j += cores * 128)
            op.Couple(p[j * 128], g, min(128, cols - j), reverse);
        CubeBarrier();
    }
}
#endif

// Core MIX QR pass: phase 0 = R only, phase 1 = forward + save T, phase 2 = reverse Q.
__aicore__ inline void FastQrPass(GM_ADDR aPad, GM_ADDR tau, GM_ADDR workspace, GM_ADDR qPad,
                                  int ld, int n, int width, int activeEnd, int phase) {
    const int id = GetBlockIdx();
    const int cores = GetBlockNum();
    const bool reverse = phase == 2;
    QrLayout layout(ld, width);
    GlobalTensor<float> matrix, w;
    matrix.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(reverse ? qPad : aPad));
    w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
    GlobalTensor<half> ph, zh;
    ph.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + 2 * layout.splitP);
    zh.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(workspace) + 2 * layout.splitZ);
    TPipe pipe;

#ifdef __DAV_C220_VEC__
    QrPanel panel;
    panel.Init(pipe, aPad, tau, workspace, ld);
    if (reverse) panel.Identity(matrix, width, id, cores * 2);
    int pending = 0;
    for (int s = 0; s < activeEnd; ) {
        const QrEpoch e(s, ld, width, activeEnd, reverse);
        s += reverse ? e.rank : 64;
        const int r = e.base, depth = e.depth, cols = e.cols;
        if (reverse) panel.Reload(r, e.rank, id, cores * 2);
        else panel.Factor(id, e.start, min(n, activeEnd), phase ? layout.words : 0, e.pair, e.yBank);
        CrossCoreWaitFlag(2);
        if (pending || (cols && !e.front)) {
            if (pending) {
                panel.Split(w[layout.p + 128 * 128], ph, pending * 128, 1.f / 64.f, id, cores * 2);
                pending = 0;
            } else {
                const bool look = e.overlap;
                panel.Split(w[layout.p], ph, e.rank * (look ? 128 : cols), 1.f / 64.f, id, cores * 2);
                panel.Split(w[reverse ? layout.y : layout.z], zh, e.rank * depth, 64.f, id, cores * 2);
                if (look) pending = cols - 128;
            }
            panel.PanelBarrier();
            CrossCoreSetFlag<2, PIPE_MTE3>(4);
            CrossCoreWaitFlag(6);
        }
    }
#elif defined(__DAV_C220_CUBE__)
    const int pitch = QrPitch(ld);
    QrCube op;
    op.Init(pipe);
    int lateBase = -1;
    auto p = w[layout.p], z = w[layout.z];
    for (int s = 0; s < activeEnd; ) {
        const QrEpoch e(s, ld, width, activeEnd, reverse);
        s += reverse ? e.rank : 64;
        const int r = e.base, depth = e.depth, cols = e.cols;
        auto t = w[phase ? layout.words + (reverse ? r : e.start) * 64 : layout.t];
        CrossCoreWaitFlag(1);
        if (!cols) {
            CrossCoreSetFlag<2, PIPE_FIX>(2);
            break;
        }
        auto c = matrix[static_cast<int64_t>(reverse ? r : e.start + 64) * pitch + r];
        const bool look = e.overlap;
        auto y = w[layout.y + e.yBank];
        if (lateBase >= 0) CrossCoreSetFlag<2, PIPE_FIX>(2);
        const int stride = reverse ? depth : ld;
        const int offset = e.pair && !reverse ? 64 : 0;
        for (int k = id * 128; k < depth; k += cores * 128) {
            op.Transform(t, y[k + offset * stride], z[k + offset * depth],
                         min(128, depth - k), depth, stride);
            if (reverse && e.pair)
                op.Transform(t[4096], y[k + 64 * stride], z[k + 64 * depth],
                             min(128, depth - k), depth, stride);
        }
        if (reverse) CubeBarrier();
        const int group = e.ProjectionGroup();
        auto g = w[layout.g];
        ProjectRange(op, c, y, z, p, g, e, look ? 128 : cols, stride,
                     pitch, look ? 256 : group, e.pair, reverse);
        if (e.front) {
            SetAtomicAdd<float>();
            for (int k = id * 128; k < depth; k += cores * 128)
                op.Transform(p, z[k], c[k], min(128, depth - k), pitch, depth);
            SetAtomicNone();
            CubeBarrier();
            if (lateBase >= 0) {
                CrossCoreWaitFlag(4);
                CrossCoreSetFlag<2, PIPE_FIX>(6);
                SetAtomicAdd<float>();
                const int amount = activeEnd - lateBase - 256;
                auto prior = matrix[static_cast<int64_t>(lateBase + 256) * pitch + lateBase];
                FarRange(op, ph, zh, prior, amount, ld - lateBase,
                         pitch, 128, 0, id, cores);
                CubeBarrier();
                SetAtomicNone();
                lateBase = -1;
            } else {
                CrossCoreSetFlag<2, PIPE_FIX>(2);
            }
            continue;
        }
        CrossCoreSetFlag<2, PIPE_FIX>(2);
        CrossCoreWaitFlag(4);
        SetAtomicAdd<float>();
        for (int k = id * 128; k < depth; k += cores * 128) {
            op.Update(ph, zh[k], c[k], look ? 128 : 64, min(128, depth - k),
                      look ? 128 : cols, depth, pitch, e.rank);
        }
        CubeBarrier();
        CrossCoreSetFlag<2, PIPE_FIX>(6);
        if (look) {
            SetAtomicNone();
            ProjectRange(op, c[static_cast<int64_t>(128) * pitch], y, z, p[128 * 128], g, e,
                         cols - 128, stride, pitch, group, false, false);
            lateBase = r;
        } else if (cols > 64) {
            FarRange(op, ph, zh, c, cols, depth, pitch, e.rank, 64, id, cores);
            CubeBarrier();
        }
        SetAtomicNone();
    }
#endif
}

template<bool inputT>
__aicore__ inline void RunFastMixedQr(const __gm__ RectangularArgs* r,
                                      GM_ADDR fastA, GM_ADDR fastQ, GM_ADDR fastWs,
                                      bool skipQ = false, int limit = 0, bool outputT = false) {
    const int m = r->m, n = r->n;
    const int ld = (m + 63) / 64 * 64;
    const int width = (n + 63) / 64 * 64;
    const int pitch = QrPitch(ld);
    const bool wantQ = r->computeU && !skipQ;
    const bool wantR = r->bout != 0;
    const int activeEnd = (limit > 0 && limit < width) ? ((limit + 63) / 64 * 64) : width;
    const QrLayout layout(ld, width);
    const size_t tEndWords = static_cast<size_t>(layout.words) + static_cast<size_t>(width) * 64;
    GM_ADDR tauAddr = fastWs + tEndWords * sizeof(float);
    GM_ADDR scaleAddr = tauAddr + static_cast<size_t>(width) * sizeof(float);

    if constexpr (inputT) {
#ifdef __DAV_C220_VEC__
        PackAndScaleRows(reinterpret_cast<GM_ADDR>(r->raw), fastA, scaleAddr,
                         m, n, ld, width, pitch);
#endif
    } else {
        paco::Layout(reinterpret_cast<GM_ADDR>(r->raw), fastA, n, m, n, pitch, true, width);
        blocked_jacobi::DeviceBarrier();
#ifdef __DAV_C220_VEC__
        ScaleRowsInPlace(fastA, scaleAddr, n, ld, width, pitch);
#endif
    }
    blocked_jacobi::DeviceBarrier();

    FastQrPass(fastA, tauAddr, fastWs, fastQ, ld, n, width, activeEnd, wantQ ? 1 : 0);
    blocked_jacobi::DeviceBarrier();

    if (wantQ) {
        FastQrPass(fastA, tauAddr, fastWs, fastQ, ld, n, width, activeEnd, 2);
        blocked_jacobi::DeviceBarrier();
#ifdef __DAV_C220_VEC__
        if (outputT) ExtractQScaledCopy(fastQ, reinterpret_cast<GM_ADDR>(r->qout), m, n, pitch);
        else ExtractQScaledTranspose(fastQ, reinterpret_cast<GM_ADDR>(r->qout), m, n, pitch);
#endif
        blocked_jacobi::DeviceBarrier();
    }

    if (wantR) {
#ifdef __DAV_C220_VEC__
        UnscaleAndMaskRInPlace(fastA, scaleAddr, n, pitch);
#endif
        blocked_jacobi::DeviceBarrier();
        paco::Layout(fastA, reinterpret_cast<GM_ADDR>(r->bout), n, n, pitch, n, true, 0);
        blocked_jacobi::DeviceBarrier();
    }

    PublishNativeQr(r);
}

#undef FAST_QR_INLINE
} // namespace fast_qr
