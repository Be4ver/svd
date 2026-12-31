#ifdef DUMMY
#define __CCE_AICORE__ 220
#include <__clang_cce_aicore_functions.h>
#include <tikicpulib.h>
#endif

#include <kernel_operator.h>
#include "paco_gemm_tile_policy.hpp"
#include "gram_diagonal_policy.hpp"

__aicore__ inline constexpr int ceil_div(int x, int y)
{
    return (x - 1) / y + 1;
}

__aicore__ inline constexpr int ceil_round(int x, int y)
{
    return ceil_div(x, y) * y;
}

template<typename A_T, typename B_T, typename C_T>
class MatmulCustom
{
    AscendC::GlobalTensor<A_T> a_global_tensor;
    AscendC::GlobalTensor<B_T> b_global_tensor;
    AscendC::GlobalTensor<C_T> c_global_tensor;
    AscendC::GlobalTensor<half> c_half_global_tensor;
    bool outputHalf = false;
    AscendC::TQue<AscendC::QuePosition::A1, 2> a1_t_que;
    AscendC::TQue<AscendC::QuePosition::A2, 2> a2_t_que;
    AscendC::TQue<AscendC::QuePosition::B1, 2> b1_t_que;
    AscendC::TQue<AscendC::QuePosition::B2, 2> b2_t_que;
    AscendC::TQue<AscendC::QuePosition::CO1, 2> co1_t_que;
    static constexpr int L0_M = 128;
    static constexpr int L0_N = 128;
    static constexpr int C0 = 32 / sizeof(A_T);
    static constexpr int L0_K = sizeof(A_T) == 2 ? 128 : 64;
    static constexpr int L1_M_BLOCKS = 2;
    static constexpr int L1_N_BLOCKS = 2;
    static constexpr int L1_K_BLOCKS = 2;
    static constexpr int L1_M = L0_M * L1_M_BLOCKS;
    static constexpr int L1_N = L0_N * L1_N_BLOCKS;
    static constexpr int L1_K = L0_K * L1_K_BLOCKS;
    int offsetA, offsetB, offsetC;
    int singleCoreM, singleCoreN, singleCoreK;
    int N, K;
    int strideA;
    bool isTransposeB, if_atomicadd;
    bool pairedRows = false;
    bool pairedGram = false;
    int pairBlock, pairRow0, pairRow1;
public:
    __aicore__ inline MatmulCustom() {}
    __aicore__ inline void Init(AscendC::TPipe *t_pipe) {
        t_pipe->InitBuffer(a1_t_que, 2, L1_M * L1_K * sizeof(A_T));
        t_pipe->InitBuffer(a2_t_que, 2, L0_M * L0_K * sizeof(A_T));
        t_pipe->InitBuffer(b1_t_que, 2, L1_K * L1_N * sizeof(B_T));
        t_pipe->InitBuffer(b2_t_que, 2, L0_K * L0_N * sizeof(B_T));
        t_pipe->InitBuffer(co1_t_que, 2, L0_M * L0_N * sizeof(C_T));
    }
    template<typename OUT_T>
    __aicore__ inline void SetMatrix(AscendC::GlobalTensor<A_T> aGlobal, AscendC::GlobalTensor<B_T> bGlobal, AscendC::GlobalTensor<OUT_T> cGlobal, int N, int K, int strideA = -1) {
        this->N = N;
        this->K = K;
        this->strideA = strideA < 0 ? K : strideA;
        this->a_global_tensor = aGlobal;
        this->b_global_tensor = bGlobal;
        if constexpr (sizeof(OUT_T) == sizeof(C_T)) {
            this->c_global_tensor = cGlobal;
            outputHalf = false;
        } else {
            this->c_half_global_tensor = cGlobal;
            outputHalf = true;
        }
        pairedRows = false; pairedGram = false;
    }
    __aicore__ inline void StoreOutput(int64_t offset, AscendC::LocalTensor<C_T> src,
        AscendC::FixpipeParamsV220 fix) {
        if (outputHalf) {
            fix.quantPre = QuantMode_t::F322F16;
            AscendC::Fixpipe(c_half_global_tensor[offset], src, fix);
        } else {
            AscendC::Fixpipe(c_global_tensor[offset], src, fix);
        }
    }
    // B or Q consists of two nonadjacent row blocks. Snapshot both blocks in
    // L1 before MMAD, then scatter the two output halves from the same L0C.
    // The caller uses one K tile and one M tile (2*block <= 128).
    __aicore__ inline void SetPairedRows(int block, int row0, int row1) {
        pairedRows = true; pairBlock = block; pairRow0 = row0; pairRow1 = row1;
    }
    // One d-by-K NZ tile (d=2*block<=128) feeds both Gram operands.
    // Gram sources are two disjoint row blocks. Both operands use the
    // same logical row order; the dense Gram output is not scattered.
    __aicore__ inline void SetPairedGramRows(int block, int row0, int row1) {
        pairedGram = true; pairBlock = block; pairRow0 = row0; pairRow1 = row1;
    }
    // Job-scoped paired rotation: retain the complete d-by-d R in the two
    // existing L0A slots. A 256/512-column B1 tile feeds 128-column L0C
    // outputs; the next B1 tile is prefetched into the second L1 slot while
    // the current tile runs through MTE1/MMAD/Fixpipe.
    // Requires SetPairedRows and d <= 128.
    __aicore__ inline void CopyPairedRotationL1Tile(
        AscendC::LocalTensor<B_T> dst, int col, int nc, int d) {
        CopyPairedRotationL1TileFrom(dst, b_global_tensor, N, col, nc, d);
    }
    __aicore__ inline void CopyPairedRotationL1TileFrom(
        AscendC::LocalTensor<B_T> dst, AscendC::GlobalTensor<B_T> src,
        int srcWidth, int col, int nc, int d) {
        AscendC::Nd2NzParams copy;
        copy.ndNum = 1; copy.nValue = pairBlock; copy.dValue = nc;
        copy.srcDValue = srcWidth; copy.dstNzC0Stride = ceil_round(d, C0);
        copy.dstNzNStride = 1;
        AscendC::DataCopy(dst, src[pairRow0 * srcWidth + col], copy);
        AscendC::DataCopy(dst[pairBlock * C0], src[pairRow1 * srcWidth + col], copy);
    }

    __aicore__ inline void EnqueueB2Fp32(AscendC::LocalTensor<B_T> x1, int tileWidth,
        int subCol, int nc, int o, int d) {
        const int kc = min(d - o * L0_K, L0_K);
        auto bx = b2_t_que.AllocTensor<B_T>();
        AscendC::LoadData3DParamsV2Pro load;
        load.channelSize = ceil_round(tileWidth, 16);
        load.fMatrixCtrl = true;
        short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
        ext[0] = ceil_round(nc, 16); ext[1] = ceil_round(kc, C0);
        ext[2] = subCol; ext[3] = o * L0_K;
        AscendC::LoadData(bx, x1, load);
        b2_t_que.EnQue(bx);
    }

    __aicore__ inline void ProcessResidentPairedRotationFp32WithR(
        int d, int width, AscendC::LocalTensor<A_T> r0,
        AscendC::LocalTensor<A_T> r64, int kt, bool& firstTileReady,
        bool prefetchNextMatrix, AscendC::GlobalTensor<B_T> nextMatrix,
        int nextMatrixWidth) {
        const int da = ceil_round(d, 16);
        const int tileN = 256;
        const int tileCount = ceil_div(width, tileN);
        bool prefetched = firstTileReady;
        firstTileReady = false;
        AscendC::LocalTensor<C_T> pendingOut;
        int pendingCol = 0, pendingNc = 0;
        for (int tile = 0; tile < tileCount; ++tile) {
            const int col = tile * tileN;
            const int tileWidth = min(width - col, tileN);
            AscendC::LocalTensor<B_T> x1;
            if (prefetched) {
                x1 = b1_t_que.DeQue<B_T>();
                prefetched = false;
            } else {
                auto current = b1_t_que.AllocTensor<B_T>();
                CopyPairedRotationL1Tile(current, col, tileWidth, d);
                b1_t_que.EnQue(current);
                x1 = b1_t_que.DeQue<B_T>();
            }
            const int nextCol = col + tileN;
            if (nextCol < width) {
                const int nextWidth = min(width - nextCol, tileN);
                auto next = b1_t_que.AllocTensor<B_T>();
                CopyPairedRotationL1Tile(next, nextCol, nextWidth, d);
                b1_t_que.EnQue(next);
                prefetched = true;
            } else if (prefetchNextMatrix && tile + 1 == tileCount && nextMatrixWidth > 0) {
                const int firstWidth = min(nextMatrixWidth, tileN);
                auto next = b1_t_que.AllocTensor<B_T>();
                CopyPairedRotationL1TileFrom(next, nextMatrix, nextMatrixWidth, 0, firstWidth, d);
                b1_t_que.EnQue(next);
                prefetched = true;
            }
            EnqueueB2Fp32(x1, tileWidth, 0, min(tileWidth, L0_N), 0, d);
            for (int subCol = 0; subCol < tileWidth; subCol += L0_N) {
                const int nc = min(tileWidth - subCol, L0_N);
                auto out = co1_t_que.AllocTensor<C_T>();
                if (pendingNc) {
                    StoreResidentRotationTile(pendingOut, pendingCol, pendingNc, da);
                    co1_t_que.FreeTensor(pendingOut);
                    pendingNc = 0;
                }
                for (int o = 0; o < kt; ++o) {
                    const int kc = min(d - o * L0_K, L0_K);
                    auto bx = b2_t_que.DeQue<B_T>();
                    if (o + 1 < kt) {
                        EnqueueB2Fp32(x1, tileWidth, subCol, nc, o + 1, d);
                    } else if (subCol + L0_N < tileWidth) {
                        const int nextSc = subCol + L0_N;
                        EnqueueB2Fp32(x1, tileWidth, nextSc, min(tileWidth - nextSc, L0_N), 0, d);
                    }
                    AscendC::MmadParams mm;
                    mm.m = max(d, 2); mm.n = nc; mm.k = kc;
                    mm.cmatrixInitVal = o == 0;
                    AscendC::Mmad(out, o == 0 ? r0 : r64, bx, mm);
                    if (d * nc < 2560) AscendC::PipeBarrier<PIPE_M>();
                    b2_t_que.FreeTensor(bx);
                }
                co1_t_que.EnQue(out);
                pendingOut = co1_t_que.DeQue<C_T>();
                pendingCol = col + subCol;
                pendingNc = nc;
            }
            b1_t_que.FreeTensor(x1);
        }
        if (pendingNc) {
            StoreResidentRotationTile(pendingOut, pendingCol, pendingNc, da);
            co1_t_que.FreeTensor(pendingOut);
        }
        firstTileReady = prefetched;
    }

    __aicore__ inline void ProcessResidentPairedRotationFp32(int d, int width) {
        const int da = ceil_round(d, 16);
        static constexpr uint8_t pad[4]{};
        AscendC::SetFmatrix(1, ceil_round(d, C0), pad, AscendC::FmatrixMode::FMATRIX_RIGHT);
        AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);
        AscendC::LocalTensor<A_T> r0, r64;
        int kt = 0;
        LoadResidentRToL0A(d, r0, r64, kt);
        bool firstTileReady = false;
        ProcessResidentPairedRotationFp32WithR(d, width, r0, r64, kt,
            firstTileReady, false, b_global_tensor, 0);
        a2_t_que.FreeTensor(r0);
        if (kt > 1) a2_t_que.FreeTensor(r64);
    }

    // Move R through MTE1 once, leave it in L0A for the whole B/Q rotation,
    // and release its L1 slot after the queued L0A loads complete.
    __aicore__ inline void LoadResidentRToL0A(int d,
        AscendC::LocalTensor<A_T>& r0, AscendC::LocalTensor<A_T>& r64, int& kt) {
        const int da = ceil_round(d, 16);
        auto r1 = a1_t_que.AllocTensor<A_T>();
        AscendC::Nd2NzParams copy;
        copy.ndNum = 1; copy.nValue = d; copy.dValue = d;
        copy.srcDValue = strideA; copy.dstNzC0Stride = da; copy.dstNzNStride = 1;
        AscendC::DataCopy(r1, a_global_tensor, copy);
        a1_t_que.EnQue(r1);
        r1 = a1_t_que.DeQue<A_T>();

        kt = ceil_div(d, L0_K);
        for (int o = 0; o < kt; ++o) {
            auto ar = a2_t_que.AllocTensor<A_T>();
            AscendC::LoadData3DParamsV2Pro load;
            load.channelSize = ceil_round(d, C0);
            short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
            ext[0] = ceil_round(min(d - o * L0_K, L0_K), C0);
            ext[1] = da; ext[2] = o * L0_K; ext[3] = 0;
            AscendC::LoadData(ar, r1, load);
            a2_t_que.EnQue(ar);
            ar = a2_t_que.DeQue<A_T>();
            if (o == 0) r0 = ar; else r64 = ar;
        }
        a1_t_que.FreeTensor(r1);
    }

    __aicore__ inline void StoreResidentRotationTile(
        AscendC::LocalTensor<C_T> out, int col, int nc, int da) {
        AscendC::FixpipeParamsV220 fix;
        fix.nSize = nc; fix.mSize = pairBlock;
        fix.srcStride = da; fix.dstStride = N;
        StoreOutput(pairRow0 * N + col, out, fix);
        StoreOutput(pairRow1 * N + col, out[pairBlock * 16], fix);
    }

    __aicore__ inline void ProcessResidentPairedRotationFp16WithR(
        int d, int width, AscendC::LocalTensor<A_T> r0,
        AscendC::LocalTensor<A_T> r64, int kt, bool& firstTileReady,
        bool prefetchNextMatrix, AscendC::GlobalTensor<B_T> nextMatrix,
        int nextMatrixWidth) {
        const auto policy = paco_gemm::GetFp16TilePolicy(d);
        const int da = ceil_round(d, 16);
        const int tileCount = ceil_div(width, policy.apply_l1_n);
        bool prefetched = firstTileReady;
        firstTileReady = false;
        for (int tile = 0; tile < tileCount; ++tile) {
            const int col = tile * policy.apply_l1_n;
            const int tileWidth = min(width - col, policy.apply_l1_n);
            AscendC::LocalTensor<B_T> x1;
            if (prefetched) {
                x1 = b1_t_que.DeQue<B_T>();
                prefetched = false;
            } else {
                auto current = b1_t_que.AllocTensor<B_T>();
                CopyPairedRotationL1Tile(current, col, tileWidth, d);
                b1_t_que.EnQue(current);
                x1 = b1_t_que.DeQue<B_T>();
            }

            const int nextCol = col + policy.apply_l1_n;
            if (nextCol < width) {
                const int nextWidth = min(width - nextCol, policy.apply_l1_n);
                auto next = b1_t_que.AllocTensor<B_T>();
                CopyPairedRotationL1Tile(next, nextCol, nextWidth, d);
                b1_t_que.EnQue(next);
                prefetched = true;
            } else if (prefetchNextMatrix && tile + 1 == tileCount && nextMatrixWidth > 0) {
                const int firstWidth = min(nextMatrixWidth, policy.apply_l1_n);
                auto next = b1_t_que.AllocTensor<B_T>();
                CopyPairedRotationL1TileFrom(next, nextMatrix, nextMatrixWidth, 0, firstWidth, d);
                b1_t_que.EnQue(next);
                prefetched = true;
            }

            bool hasNextB2 = false;
            AscendC::LocalTensor<C_T> pendingOut;
            int pendingCol = 0, pendingNc = 0;
            bool hasPendingOut = false;

            for (int subCol = 0; subCol < tileWidth; subCol += policy.apply_l0_n) {
                const int nc = min(tileWidth - subCol, policy.apply_l0_n);
                const int na = ceil_round(nc, 16);
                const int kc = min(d, L0_K);
                auto out = co1_t_que.AllocTensor<C_T>();

                AscendC::LocalTensor<B_T> bx;
                if (hasNextB2) {
                    bx = b2_t_que.DeQue<B_T>();
                    hasNextB2 = false;
                } else {
                    auto current = b2_t_que.AllocTensor<B_T>();
                    AscendC::LoadData3DParamsV2Pro load;
                    load.channelSize = ceil_round(tileWidth, C0);
                    load.fMatrixCtrl = true;
                    short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
                    ext[0] = na; ext[1] = ceil_round(kc, C0);
                    ext[2] = subCol; ext[3] = 0;
                    AscendC::LoadData(current, x1, load);
                    b2_t_que.EnQue(current);
                    bx = b2_t_que.DeQue<B_T>();
                }

                const int nextSubCol = subCol + policy.apply_l0_n;
                if (nextSubCol < tileWidth) {
                    const int nextNc = min(tileWidth - nextSubCol, policy.apply_l0_n);
                    auto next = b2_t_que.AllocTensor<B_T>();
                    AscendC::LoadData3DParamsV2Pro load;
                    load.channelSize = ceil_round(tileWidth, C0);
                    load.fMatrixCtrl = true;
                    short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
                    ext[0] = ceil_round(nextNc, 16); ext[1] = ceil_round(kc, C0);
                    ext[2] = nextSubCol; ext[3] = 0;
                    AscendC::LoadData(next, x1, load);
                    b2_t_que.EnQue(next);
                    hasNextB2 = true;
                }

                // Issue the previous tile's Fixpipe while the current tile
                // is consumed by MMAD. FreeTensor orders reuse of that L0C slot.
                if (hasPendingOut) {
                    StoreResidentRotationTile(pendingOut, col + pendingCol, pendingNc, da);
                    co1_t_que.FreeTensor(pendingOut);
                    hasPendingOut = false;
                }

                AscendC::MmadParams mm;
                mm.m = max(d, 2); mm.n = nc; mm.k = kc;
                mm.cmatrixInitVal = true;
                AscendC::Mmad(out, r0, bx, mm);
                if (d * nc < 2560) AscendC::PipeBarrier<PIPE_M>();
                b2_t_que.FreeTensor(bx);

                co1_t_que.EnQue(out);
                pendingOut = co1_t_que.DeQue<C_T>();
                pendingCol = subCol; pendingNc = nc;
                hasPendingOut = true;
            }

            if (hasPendingOut) {
                StoreResidentRotationTile(pendingOut, col + pendingCol, pendingNc, da);
                co1_t_que.FreeTensor(pendingOut);
            }
            b1_t_que.FreeTensor(x1);
        }
        firstTileReady = prefetched;
    }

    __aicore__ inline void ProcessResidentPairedRotationFp16(int d, int width) {
        const auto policy = paco_gemm::GetFp16TilePolicy(d);
        if (!policy.valid) {
            ProcessResidentPairedRotationFp32(d, width);
            return;
        }
        const int da = ceil_round(d, 16);
        static constexpr uint8_t pad[4]{};
        AscendC::SetFmatrix(1, ceil_round(d, C0), pad, AscendC::FmatrixMode::FMATRIX_RIGHT);
        AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);

        AscendC::LocalTensor<A_T> r0, r64;
        int kt = 0;
        LoadResidentRToL0A(d, r0, r64, kt);
        bool firstTileReady = false;
        ProcessResidentPairedRotationFp16WithR(d, width, r0, r64, kt,
            firstTileReady, false, b_global_tensor, 0);

        a2_t_que.FreeTensor(r0);
        if (kt > 1) a2_t_que.FreeTensor(r64);
    }

    __aicore__ inline void ProcessResidentPairedRotationBQ(
        AscendC::GlobalTensor<A_T> rotation, AscendC::GlobalTensor<B_T> b,
        AscendC::GlobalTensor<B_T> q, int block, int row0, int row1,
        int d, int widthB, int widthQ) {
        SetMatrix(rotation, b, b, widthB, d);
        SetPairedRows(block, row0, row1);
        if constexpr (sizeof(A_T) == 2) {
            const auto policy = paco_gemm::GetFp16TilePolicy(d);
            if (!policy.valid) {
                ProcessResidentPairedRotation(d, widthB);
                SetMatrix(rotation, q, q, widthQ, d);
                SetPairedRows(block, row0, row1);
                ProcessResidentPairedRotation(d, widthQ);
                return;
            }
            const int da = ceil_round(d, 16);
            static constexpr uint8_t pad[4]{};
            AscendC::SetFmatrix(1, ceil_round(d, C0), pad, AscendC::FmatrixMode::FMATRIX_RIGHT);
            AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);
            AscendC::LocalTensor<A_T> r0, r64;
            int kt = 0;
            LoadResidentRToL0A(d, r0, r64, kt);
            bool qTileReady = false;
            ProcessResidentPairedRotationFp16WithR(d, widthB, r0, r64, kt,
                qTileReady, true, q, widthQ);

            SetMatrix(rotation, q, q, widthQ, d);
            SetPairedRows(block, row0, row1);
            ProcessResidentPairedRotationFp16WithR(d, widthQ, r0, r64, kt,
                qTileReady, false, q, 0);
            a2_t_que.FreeTensor(r0);
            if (kt > 1) a2_t_que.FreeTensor(r64);
        } else {
            const int da = ceil_round(d, 16);
            static constexpr uint8_t pad[4]{};
            AscendC::SetFmatrix(1, ceil_round(d, C0), pad, AscendC::FmatrixMode::FMATRIX_RIGHT);
            AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);
            AscendC::LocalTensor<A_T> r0, r64;
            int kt = 0;
            LoadResidentRToL0A(d, r0, r64, kt);
            bool qTileReady = false;
            ProcessResidentPairedRotationFp32WithR(d, widthB, r0, r64, kt,
                qTileReady, true, q, widthQ);
            SetMatrix(rotation, q, q, widthQ, d);
            SetPairedRows(block, row0, row1);
            ProcessResidentPairedRotationFp32WithR(d, widthQ, r0, r64, kt,
                qTileReady, false, q, 0);
            a2_t_que.FreeTensor(r0);
            if (kt > 1) a2_t_que.FreeTensor(r64);
        }
    }

    __aicore__ inline void ProcessResidentPairedRotation(int d, int width) {
        if constexpr (sizeof(A_T) == 2) ProcessResidentPairedRotationFp16(d, width);
        else ProcessResidentPairedRotationFp32(d, width);
    }

    // S = [S0 S1], two compact d*d products, represents two successive
    // circle rounds. Gather four source blocks from immutable Qsrc and
    // scatter two output blocks to Qdst. S stays in L1 across all columns;
    // the four K chunks accumulate in one L0C tile before two Fixpipe stores.
    // Qsrc/Qdst must be distinct: adjacent output pairs share source blocks.
    __aicore__ inline void ProcessComposedPairedRotation(int block,
        const int (&sourceRows)[4], int outputRow0, int outputRow1, int width) {
        const int d=2*block, kd=2*d, ma=ceil_round(d,16);
        static constexpr uint8_t pad[4]{};
        AscendC::SetFmatrix(1,kd,pad,AscendC::FmatrixMode::FMATRIX_RIGHT);
        AscendC::SetFmatrix(1,ma,pad,AscendC::FmatrixMode::FMATRIX_LEFT);
        AscendC::LocalTensor<A_T> s[2];
        for (int part=0; part<2; ++part) {
            s[part]=a1_t_que.AllocTensor<A_T>();
            AscendC::Nd2NzParams copy;
            copy.ndNum=1; copy.nValue=d; copy.dValue=d;
            copy.srcDValue=d; copy.dstNzC0Stride=ma; copy.dstNzNStride=1;
            AscendC::DataCopy(s[part],a_global_tensor[part*d*d],copy);
            a1_t_que.EnQue(s[part]); s[part]=a1_t_que.DeQue<A_T>();
        }
        for (int col=0; col<width; col+=L0_N) {
            const int nc=min(width-col,L0_N), na=ceil_round(nc,16);
            auto x=b1_t_que.AllocTensor<B_T>();
            AscendC::Nd2NzParams copy;
            copy.ndNum=1; copy.nValue=block; copy.dValue=nc;
            copy.srcDValue=N; copy.dstNzC0Stride=kd; copy.dstNzNStride=1;
            for (int h=0; h<4; ++h)
                AscendC::DataCopy(x[h*block*C0],b_global_tensor[sourceRows[h]*N+col],copy);
            b1_t_que.EnQue(x); x=b1_t_que.DeQue<B_T>();
            auto out=co1_t_que.AllocTensor<C_T>();
            for (int part=0; part<2; ++part) for (int k=0; k<d; k+=L0_K) {
                const int kc=min(d-k,L0_K);
                auto ax=a2_t_que.AllocTensor<A_T>();
                AscendC::LoadData3DParamsV2Pro al;
                al.channelSize=d;
                short (&ae)[4]=*reinterpret_cast<short (*)[4]>(&al.extConfig);
                ae[0]=kc; ae[1]=ma; ae[2]=k; ae[3]=0;
                AscendC::LoadData(ax,s[part],al); a2_t_que.EnQue(ax);
                auto bx=b2_t_que.AllocTensor<B_T>();
                AscendC::LoadData3DParamsV2Pro bl;
                bl.channelSize=na; bl.fMatrixCtrl=true;
                short (&be)[4]=*reinterpret_cast<short (*)[4]>(&bl.extConfig);
                be[0]=na; be[1]=ceil_round(kc,C0); be[2]=0; be[3]=part*d+k;
                AscendC::LoadData(bx,x,bl); b2_t_que.EnQue(bx);
                ax=a2_t_que.DeQue<A_T>(); bx=b2_t_que.DeQue<B_T>();
                AscendC::MmadParams mm;
                mm.m=d; mm.n=nc; mm.k=kc; mm.cmatrixInitVal=part==0 && k==0;
                AscendC::Mmad(out,ax,bx,mm);
                if (d*nc<2560) AscendC::PipeBarrier<PIPE_M>();
                a2_t_que.FreeTensor(ax); b2_t_que.FreeTensor(bx);
            }
            co1_t_que.EnQue(out); out=co1_t_que.DeQue<C_T>();
            AscendC::FixpipeParamsV220 fix;
            fix.nSize=nc; fix.mSize=block; fix.srcStride=ma; fix.dstStride=N;
            StoreOutput(outputRow0 * N + col, out, fix);
            StoreOutput(outputRow1 * N + col, out[block*16], fix);
            co1_t_que.FreeTensor(out); b1_t_que.FreeTensor(x);
        }
        a1_t_que.FreeTensor(s[0]); a1_t_que.FreeTensor(s[1]);
    }

    // Default single-output Gram accumulator. One d-by-d L0C tile
    // survives all K chunks; only its final value is sent through FixPipe.
    // The B1 queue has two 128-KiB slots, enough for one paired 256-wide NZ
    // tile; the second slot prefetches the next same-shaped tile over MMAD.
    static constexpr int PAIRED_GRAM_L1_K = 256;
    __aicore__ inline void CopyPairedGramL1Tile(
        AscendC::LocalTensor<B_T> dst, int k, int nk, int da, bool cross=false) {
        AscendC::Nd2NzParams copy;
        copy.ndNum = 1; copy.nValue = pairBlock; copy.dValue = nk;
        copy.srcDValue = K; copy.dstNzC0Stride = da; copy.dstNzNStride = 1;
        AscendC::DataCopy(dst, b_global_tensor[pairRow0 * K + k], copy);
        // In a cross-only tile, X and Y each occupy a separate compact
        // NZ panel. nk is padded to a multiple of 32 by the caller.
        const int second=(SVD_REUSE_GRAM_DIAGONAL && cross) ? pairBlock*nk : pairBlock*C0;
        AscendC::DataCopy(dst[second], b_global_tensor[pairRow1 * K + k], copy);
    }

    __aicore__ inline void EnqueuePairedGramL0Pair(
        AscendC::LocalTensor<B_T> x1, int nk, int da, int l0K, int part) {
        const int kc = min(nk - part * l0K, l0K);
        const int ka = ceil_round(kc, C0);
        auto aLoad = a2_t_que.AllocTensor<A_T>();
        AscendC::LoadData3DParamsV2Pro aParams;
        aParams.channelSize = ceil_round(nk, C0);
        short (&aExt)[4] = *reinterpret_cast<short (*)[4]>(&aParams.extConfig);
        aExt[0] = ka; aExt[1] = da; aExt[2] = part * l0K; aExt[3] = 0;
        AscendC::LoadData(aLoad, x1.template ReinterpretCast<A_T>(), aParams);
        a2_t_que.EnQue(aLoad);

        auto bLoad = b2_t_que.AllocTensor<B_T>();
        AscendC::LoadData2dParams bParams;
        bParams.startIndex = da * part * l0K / (16 * C0);
        bParams.repeatTimes = da / 16 * (ka / C0);
        bParams.srcStride = 1;
        AscendC::LoadData(bLoad, x1, bParams);
        b2_t_que.EnQue(bLoad);
    }

    __aicore__ inline void EnqueuePairedGramFp32L0Pair(
        AscendC::LocalTensor<B_T> x1, int nk, int da, int chunkK, int o, bool cross) {
        const int kc = min(nk - o * chunkK, chunkK), ka = ceil_round(kc, C0);
        auto ax = a2_t_que.AllocTensor<A_T>();
        AscendC::LoadData3DParamsV2Pro load;
        load.channelSize = ceil_round(nk, C0);
        short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
        ext[0] = ka; ext[1] = da; ext[2] = o * chunkK; ext[3] = 0;
        AscendC::LoadData(ax, x1.template ReinterpretCast<A_T>(), load);
        a2_t_que.EnQue(ax);
        auto bx = b2_t_que.AllocTensor<B_T>();
        AscendC::LoadData2dParams bt;
        bt.startIndex = da * o * chunkK / (16 * C0);
        bt.repeatTimes = da / 16 * (ka / C0); bt.srcStride = 1;
        const int yBase = cross ? nk * pairBlock : 0;
        AscendC::LoadData(bx, x1[yBase], bt);
        b2_t_que.EnQue(bx);
    }

    // Requires SetPairedGramRows, d <= 128, width > 0 and N == d.
    // Both paired row blocks use the same NZ tile. At most one tile is
    // consumed by MTE1 while the next slot is filled by MTE2; each slot is
    // released only after its last L0B load. L0 K chunks and the one final
    // Fixpipe keep FP32 accumulation resident until publication.
    __aicore__ inline void ProcessResidentPairedGramFp32(int d, int width, int plane=0, bool reuse=false) {
        const bool cross=SVD_REUSE_GRAM_DIAGONAL && reuse;
        const int side=cross ? pairBlock : d;
        const int da = ceil_round(side, 16);
        static constexpr uint8_t pad[4]{};
        auto out = co1_t_que.AllocTensor<C_T>();
        // When side <= 64 (d <= 64 or cross-only d = 128), each L0 operand
        // fits 128 K values per row in its 32 KiB slot.
        const int tileK = PAIRED_GRAM_L1_K;
        const int chunkK = side <= 64 ? 128 : L0_K;
        const int tileCount = ceil_div(width, tileK);
        int rightFmatrixK = -1;
        bool prefetched = false;
        AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);
        for (int tile = 0; tile < tileCount; ++tile) {
            const int k = tile * tileK;
            const int nk = min(width - k, tileK);
            const int alignedNk = ceil_round(nk, C0);
            AscendC::LocalTensor<B_T> x1;
            if (prefetched) {
                x1 = b1_t_que.DeQue<B_T>();
                prefetched = false;
            } else {
                if (alignedNk != rightFmatrixK) {
                    if (rightFmatrixK >= 0) AscendC::PipeBarrier<PIPE_M>();
                    AscendC::SetFmatrix(1, alignedNk, pad, AscendC::FmatrixMode::FMATRIX_RIGHT);
                    rightFmatrixK = alignedNk;
                }
                auto current = b1_t_que.AllocTensor<B_T>();
                CopyPairedGramL1Tile(current, k, nk, da, cross);
                b1_t_que.EnQue(current);
                x1 = b1_t_que.DeQue<B_T>();
            }
            const int nextK = k + tileK;
            if (nextK < width) {
                const int nextNk = min(width - nextK, tileK);
                // Fmatrix shape stays fixed while current MMAD consumes x1.
                if (ceil_round(nextNk, C0) == alignedNk) {
                    auto next = b1_t_que.AllocTensor<B_T>();
                    CopyPairedGramL1Tile(next, nextK, nextNk, da, cross);
                    b1_t_que.EnQue(next);
                    prefetched = true;
                }
            }
            const int l0Count = ceil_div(nk, chunkK);
            EnqueuePairedGramFp32L0Pair(x1, nk, da, chunkK, 0, cross);
            auto ax = a2_t_que.DeQue<A_T>();
            auto bx = b2_t_que.DeQue<B_T>();
            for (int o = 0; o < l0Count; ++o) {
                const bool hasNext = o + 1 < l0Count;
                if (hasNext) EnqueuePairedGramFp32L0Pair(x1, nk, da, chunkK, o + 1, cross);
                const int kc = min(nk - o * chunkK, chunkK);
                AscendC::MmadParams mm;
                mm.m = max(side, 2); mm.n = side; mm.k = kc;
                mm.cmatrixInitVal = tile == 0 && o == 0;
                AscendC::Mmad(out, ax, bx, mm);
                if (side * side < 2560) AscendC::PipeBarrier<PIPE_M>();
                a2_t_que.FreeTensor(ax); b2_t_que.FreeTensor(bx);
                if (hasNext) {
                    ax = a2_t_que.DeQue<A_T>();
                    bx = b2_t_que.DeQue<B_T>();
                }
            }
            b1_t_que.FreeTensor(x1);
        }
        co1_t_que.EnQue(out); out = co1_t_que.DeQue<C_T>();
        AscendC::FixpipeParamsV220 fix;
        fix.nSize = side; fix.mSize = side; fix.srcStride = da; fix.dstStride = cross ? side : N;
        StoreOutput(0, out, fix);
        if (SVD_REUSE_GRAM_DIAGONAL && plane && !cross) {
            // L0C is NZ with m stride da and 16 columns per fractal.
            // Both extra FIX writes precede the same GramAck publication.
            fix.nSize=pairBlock;
            fix.mSize=pairBlock;
            fix.dstStride=pairBlock;
            StoreOutput(plane+pairRow0*pairBlock, out, fix);
            StoreOutput(plane+pairRow1*pairBlock, out[pairBlock*(da+16)], fix);
        }
        co1_t_que.FreeTensor(out);
    }

    __aicore__ inline void ProcessResidentPairedGramFp16(int d, int width) {
        const auto policy = paco_gemm::GetFp16TilePolicy(d);
        if (!policy.valid) {
            ProcessResidentPairedGramFp32(d, width);
            return;
        }
        const int da = ceil_round(d, 16);
        static constexpr uint8_t pad[4]{};
        auto out = co1_t_que.AllocTensor<C_T>();
        const int tileCount = ceil_div(width, policy.gram_l1_k);
        int rightFmatrixK = -1;
        bool prefetched = false;

        AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);
        for (int tile = 0; tile < tileCount; ++tile) {
            const int k = tile * policy.gram_l1_k;
            const int nk = min(width - k, policy.gram_l1_k);
            const int alignedNk = ceil_round(nk, C0);
            AscendC::LocalTensor<B_T> x1;
            if (prefetched) {
                x1 = b1_t_que.DeQue<B_T>();
                prefetched = false;
            } else {
                if (alignedNk != rightFmatrixK) {
                    if (rightFmatrixK >= 0) AscendC::PipeBarrier<PIPE_M>();
                    AscendC::SetFmatrix(1, alignedNk, pad, AscendC::FmatrixMode::FMATRIX_RIGHT);
                    rightFmatrixK = alignedNk;
                }
                auto current = b1_t_que.AllocTensor<B_T>();
                CopyPairedGramL1Tile(current, k, nk, da);
                b1_t_que.EnQue(current);
                x1 = b1_t_que.DeQue<B_T>();
            }

            const int nextK = k + policy.gram_l1_k;
            if (nextK < width) {
                const int nextNk = min(width - nextK, policy.gram_l1_k);
                if (ceil_round(nextNk, C0) == alignedNk) {
                    auto next = b1_t_que.AllocTensor<B_T>();
                    CopyPairedGramL1Tile(next, nextK, nextNk, da);
                    b1_t_que.EnQue(next);
                    prefetched = true;
                }
            }

            const int l0TileCount = ceil_div(nk, policy.gram_l0_k);
            EnqueuePairedGramL0Pair(x1, nk, da, policy.gram_l0_k, 0);
            AscendC::LocalTensor<A_T> ax = a2_t_que.DeQue<A_T>();
            AscendC::LocalTensor<B_T> bx = b2_t_que.DeQue<B_T>();
            for (int part = 0; part < l0TileCount; ++part) {
                const bool hasNext = part + 1 < l0TileCount;
                if (hasNext) EnqueuePairedGramL0Pair(x1, nk, da, policy.gram_l0_k, part + 1);

                const int kc = min(nk - part * policy.gram_l0_k, policy.gram_l0_k);
                AscendC::MmadParams mm;
                mm.m = max(d, 2); mm.n = d; mm.k = kc;
                mm.cmatrixInitVal = tile == 0 && part == 0;
                AscendC::Mmad(out, ax, bx, mm);
                if (d * d < 2560) AscendC::PipeBarrier<PIPE_M>();
                a2_t_que.FreeTensor(ax);
                b2_t_que.FreeTensor(bx);
                if (hasNext) {
                    ax = a2_t_que.DeQue<A_T>();
                    bx = b2_t_que.DeQue<B_T>();
                }
            }
            b1_t_que.FreeTensor(x1);
        }

        co1_t_que.EnQue(out);
        out = co1_t_que.DeQue<C_T>();
        AscendC::FixpipeParamsV220 fix;
        fix.nSize = d; fix.mSize = d; fix.srcStride = da; fix.dstStride = N;
        StoreOutput(0, out, fix);
        co1_t_que.FreeTensor(out);
    }

    __aicore__ inline void ProcessResidentPairedGram(int d, int width, int plane=0, bool cross=false) {
        if constexpr (sizeof(A_T) == 2) ProcessResidentPairedGramFp16(d, width);
        else ProcessResidentPairedGramFp32(d, width, plane, cross);
    }

    __aicore__ inline void Process(int offsetA, int offsetB, int offsetC, int blockM, int blockN, int blockK, bool isTransposeB, bool if_atomicadd) {
        this->offsetA = offsetA;
        this->offsetB = offsetB;
        this->offsetC = offsetC;
        this->singleCoreM = blockM;
        this->singleCoreN = blockN;
        this->singleCoreK = blockK;
        this->isTransposeB = isTransposeB;
        this->if_atomicadd = if_atomicadd;

        static constexpr uint8_t pad_list[4]{};

        int l2_m_blocks = ceil_div(singleCoreM, L1_M);
        int l2_n_blocks = ceil_div(singleCoreN, L1_N);
        int l2_k_blocks = ceil_div(singleCoreK, L1_K);

        for(int i = 0; i < l2_k_blocks; i++)
        {
            int l1_k = min(singleCoreK - i * L1_K, L1_K);
            int l1_k_aligned = ceil_round(l1_k, C0);
            AscendC::SetFmatrix(1, l1_k_aligned, pad_list, AscendC::FmatrixMode::FMATRIX_RIGHT);
            for(int j = 0; j < l2_n_blocks; j++)
            {
                int l1_n = min(singleCoreN - j * L1_N, L1_N);
                int l1_n_aligned = ceil_round(l1_n, 16);
                // copy in b
                if(isTransposeB)
                {
                    AscendC::LocalTensor<B_T> b1_local_tensor = b1_t_que.AllocTensor<B_T>();
                    AscendC::Nd2NzParams nd2_nz_params;
                    nd2_nz_params.ndNum = 1;
                    nd2_nz_params.nValue = l1_n;
                    nd2_nz_params.dValue = l1_k;
                    nd2_nz_params.srcDValue = K;
                    nd2_nz_params.dstNzC0Stride = l1_n_aligned;
                    nd2_nz_params.dstNzNStride = 1;
                    if (pairedGram) {
                        nd2_nz_params.nValue = pairBlock;
                        AscendC::DataCopy(b1_local_tensor,
                            b_global_tensor[offsetB + pairRow0 * K], nd2_nz_params);
                        AscendC::DataCopy(b1_local_tensor[pairBlock * C0],
                            b_global_tensor[offsetB + pairRow1 * K], nd2_nz_params);
                    } else {
                        AscendC::DataCopy(b1_local_tensor, b_global_tensor[offsetB + i * L1_K + j * L1_N * K], nd2_nz_params);
                    }
                    b1_t_que.EnQue(b1_local_tensor);
                }
                else
                {
                    AscendC::LocalTensor<B_T> b1_local_tensor = b1_t_que.AllocTensor<B_T>();
                    AscendC::Nd2NzParams nd2_nz_params;
                    nd2_nz_params.ndNum = 1;
                    nd2_nz_params.nValue = l1_k;
                    nd2_nz_params.dValue = l1_n;
                    nd2_nz_params.srcDValue = N;
                    nd2_nz_params.dstNzC0Stride = l1_k_aligned;
                    nd2_nz_params.dstNzNStride = 1;
                    if (pairedRows) {
                        nd2_nz_params.nValue = pairBlock;
                        AscendC::DataCopy(b1_local_tensor,
                            b_global_tensor[offsetB + pairRow0 * N], nd2_nz_params);
                        AscendC::DataCopy(b1_local_tensor[pairBlock * C0],
                            b_global_tensor[offsetB + pairRow1 * N], nd2_nz_params);
                    } else {
                        AscendC::DataCopy(b1_local_tensor, b_global_tensor[offsetB + i * L1_K * N + j * L1_N], nd2_nz_params);
                    }
                    b1_t_que.EnQue(b1_local_tensor);
                }
                AscendC::LocalTensor<B_T> b1_local_tensor = b1_t_que.DeQue<B_T>();
                for(int k = 0; k < l2_m_blocks; k++)
                {
                    int l1_m = min(singleCoreM - k * L1_M, L1_M);
                    int l1_m_aligned = ceil_round(l1_m, 16);
                    AscendC::SetFmatrix(1, l1_m_aligned, pad_list, AscendC::FmatrixMode::FMATRIX_LEFT);
                    // Paired Gram A and transposed B have identical NZ
                    // storage. DeQue(B1) already acquires MTE2 for both loads;
                    // keep B1 live until all L0A/L0B consumers have finished.
                    AscendC::LocalTensor<A_T> a1_local_tensor;
                    if (pairedGram) {
                        a1_local_tensor = b1_local_tensor.template ReinterpretCast<A_T>();
                    } else {
                        a1_local_tensor = a1_t_que.AllocTensor<A_T>();
                        AscendC::Nd2NzParams nd2_nz_params;
                        nd2_nz_params.ndNum = 1;
                        nd2_nz_params.nValue = l1_m;
                        nd2_nz_params.dValue = l1_k;
                        nd2_nz_params.srcDValue = strideA;
                        nd2_nz_params.dstNzC0Stride = l1_m_aligned;
                        nd2_nz_params.dstNzNStride = 1;
                        AscendC::DataCopy(a1_local_tensor, a_global_tensor[offsetA + k * L1_M * strideA + i * L1_K], nd2_nz_params);
                        a1_t_que.EnQue(a1_local_tensor);
                        a1_local_tensor = a1_t_que.DeQue<A_T>();
                    }

                    int l1_m_blocks = ceil_div(l1_m, L0_M);
                    for (int m = 0; m < l1_m_blocks; m++)
                    {
                        int l0_m = min(l1_m - m * L0_M, L0_M);
                        int l0_m_aligned = ceil_round(l0_m, 16);
                        int l1_n_blocks = ceil_div(l1_n, L0_N);
                        for (int n = 0; n < l1_n_blocks; n++)
                        {
                            int l0_n = min(l1_n - n * L0_N, L0_N);
                            int l0_n_aligned = ceil_round(l0_n, 16);
                            AscendC::LocalTensor<C_T> co1_local_tensor = co1_t_que.AllocTensor<C_T>();
                            int l1_k_blocks = ceil_div(l1_k, L0_K);
                            for (int o = 0; o < l1_k_blocks; o++)
                            {
                                int l0_k = min(l1_k - o * L0_K, L0_K);
                                int l0_k_aligned = ceil_round(l0_k, C0);
                                // split a
                                {
                                    AscendC::LocalTensor<A_T> a2_local_tensor = a2_t_que.AllocTensor<A_T>();
                                    AscendC::LoadData3DParamsV2Pro load_data_3d_params_v2_pro;
                                    load_data_3d_params_v2_pro.channelSize = l1_k_aligned;
                                    short (&extConfig)[4] = *reinterpret_cast<short (*)[4]>(&load_data_3d_params_v2_pro.extConfig);
                                    extConfig[0] = l0_k_aligned;
                                    extConfig[1] = l0_m_aligned;
                                    extConfig[2] = o * L0_K;
                                    extConfig[3] = m * L0_M;
                                    AscendC::LoadData(a2_local_tensor, a1_local_tensor, load_data_3d_params_v2_pro);
                                    a2_t_que.EnQue(a2_local_tensor);
                                }
                                // split b
                                if(isTransposeB)
                                {
                                    AscendC::LocalTensor<B_T> b2_local_tensor = b2_t_que.AllocTensor<B_T>();
                                    AscendC::LoadData2dParams loadDataParams;
                                    int loopCount = l0_k_aligned / C0;
                                    loadDataParams.startIndex = (l1_n_aligned * o * L0_K + n * L0_N * C0) / (16 * C0);
                                    loadDataParams.repeatTimes = l0_n_aligned / 16;
                                    loadDataParams.srcStride = 1;
                                    uint64_t l0bOffset = 0;
                                    if(l1_n_blocks == 1) {
                                        loadDataParams.repeatTimes *= loopCount;
                                        AscendC::LoadData(b2_local_tensor, b1_local_tensor, loadDataParams);
                                    }
                                    else {
                                        for(int s = 0; s != loopCount; s++) {
                                        AscendC::LoadData(b2_local_tensor[l0bOffset], b1_local_tensor, loadDataParams);
                                        loadDataParams.startIndex += (l1_n_aligned * C0) / (16 * C0);
                                        l0bOffset += C0 * l0_n_aligned;
                                        }
                                    }
                                    b2_t_que.EnQue(b2_local_tensor);
                                }
                                else
                                {
                                    AscendC::LocalTensor<B_T> b2_local_tensor = b2_t_que.AllocTensor<B_T>();
                                    AscendC::LoadData3DParamsV2Pro load_data_3d_params_v2_pro;
                                    load_data_3d_params_v2_pro.channelSize = l1_n_aligned;
                                    load_data_3d_params_v2_pro.fMatrixCtrl = true;
                                    short (&extConfig)[4] = *reinterpret_cast<short (*)[4]>(&load_data_3d_params_v2_pro.extConfig);
                                    extConfig[0] = l0_n_aligned;
                                    extConfig[1] = l0_k_aligned;
                                    extConfig[2] = n * L0_N;
                                    extConfig[3] = o * L0_K;
                                    AscendC::LoadData(b2_local_tensor, b1_local_tensor, load_data_3d_params_v2_pro);
                                    b2_t_que.EnQue(b2_local_tensor);
                                }

                                // compute
                                {
                                    AscendC::LocalTensor<A_T> a2_local_tensor = a2_t_que.DeQue<A_T>();
                                    AscendC::LocalTensor<B_T> b2_local_tensor = b2_t_que.DeQue<B_T>();
                                    AscendC::MmadParams mmad_params;
                                    mmad_params.m = max(l0_m, 2);
                                    mmad_params.n = l0_n;
                                    mmad_params.k = l0_k;
                                    mmad_params.cmatrixInitVal = o == 0;
                                    AscendC::Mmad(co1_local_tensor, a2_local_tensor, b2_local_tensor, mmad_params);
                                    if (l0_m * l0_n < 2560)
                                        AscendC::PipeBarrier<PIPE_M>();
                                    a2_t_que.FreeTensor(a2_local_tensor);
                                    b2_t_que.FreeTensor(b2_local_tensor);
                                }
                            }
                            co1_t_que.EnQue(co1_local_tensor);
                            // copy out
                            {
                                co1_local_tensor = co1_t_que.DeQue<C_T>();
                                AscendC::FixpipeParamsV220 fixpipe_params_v220;
                                fixpipe_params_v220.nSize = l0_n;
                                fixpipe_params_v220.mSize = l0_m;
                                fixpipe_params_v220.srcStride = l0_m_aligned;
                                fixpipe_params_v220.dstStride = N;
                                if (if_atomicadd) AscendC::SetAtomicAdd<float>();
                                if (pairedRows) {
                                    fixpipe_params_v220.mSize = pairBlock;
                                    StoreOutput(pairRow0 * N + offsetB, co1_local_tensor, fixpipe_params_v220);
                                    StoreOutput(pairRow1 * N + offsetB, co1_local_tensor[pairBlock * 16], fixpipe_params_v220);
                                } else {
                                    StoreOutput(offsetC + (k * L1_M + m * L0_M) * N + n * L0_N + j * L1_N, co1_local_tensor, fixpipe_params_v220);
                                }
                                if (if_atomicadd) AscendC::SetAtomicNone();
                                co1_t_que.FreeTensor(co1_local_tensor);
                            }
                        }
                    }
                    if (!pairedGram) a1_t_que.FreeTensor(a1_local_tensor);
                }
                b1_t_que.FreeTensor(b1_local_tensor);
            }
        }
    }
};
