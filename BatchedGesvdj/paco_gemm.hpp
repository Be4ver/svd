#ifdef DUMMY
#define __CCE_AICORE__ 220
#include <__clang_cce_aicore_functions.h>
#include <tikicpulib.h>
#endif

#include <kernel_operator.h>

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
    AscendC::TQue<AscendC::QuePosition::A1, 1> a1_t_que;
    AscendC::TQue<AscendC::QuePosition::A2, 1> a2_t_que;
    AscendC::TQue<AscendC::QuePosition::B1, 1> b1_t_que;
    AscendC::TQue<AscendC::QuePosition::B2, 1> b2_t_que;
    AscendC::TQue<AscendC::QuePosition::CO1, 1> co1_t_que;
    static constexpr int L0_M = 128;
    static constexpr int L0_N = 128;
    static constexpr int L0_K = 64;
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
    __aicore__ inline void SetMatrix(AscendC::GlobalTensor<A_T> aGlobal, AscendC::GlobalTensor<B_T> bGlobal, AscendC::GlobalTensor<C_T> cGlobal, int N, int K, int strideA = -1) {
        this->N = N;
        this->K = K;
        this->strideA = strideA < 0 ? K : strideA;
        this->a_global_tensor = aGlobal;
        this->b_global_tensor = bGlobal;
        this->c_global_tensor = cGlobal;
        pairedRows = false; pairedGram = false;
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
    // existing L0A slots (at most 2 * 128 * 64 floats). B/Q column tiles
    // stream through L1/L0B; both source row blocks are snapshotted before
    // either output half is written. Requires SetPairedRows and d <= 128.
    // The slots are released only after the final MMAD consumer. This cache
    // never crosses a job/epoch or a Gram request, which also uses L0A.
    __aicore__ inline void ProcessResidentPairedRotation(int d, int width) {
        const int da = ceil_round(d, 16);
        static constexpr uint8_t pad[4]{};
        AscendC::SetFmatrix(1, ceil_round(d, 8), pad, AscendC::FmatrixMode::FMATRIX_RIGHT);
        AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);
        auto r1 = a1_t_que.AllocTensor<A_T>();
        AscendC::Nd2NzParams rcopy;
        rcopy.ndNum = 1; rcopy.nValue = d; rcopy.dValue = d;
        rcopy.srcDValue = strideA; rcopy.dstNzC0Stride = da;
        rcopy.dstNzNStride = 1;
        AscendC::DataCopy(r1, a_global_tensor, rcopy);
        a1_t_que.EnQue(r1); r1 = a1_t_que.DeQue<A_T>();
        AscendC::LocalTensor<A_T> r0, r64;
        const int kt = ceil_div(d, L0_K);
        for (int o = 0; o < kt; ++o) {
            auto ar = a2_t_que.AllocTensor<A_T>();
            AscendC::LoadData3DParamsV2Pro load;
            load.channelSize = ceil_round(d, 8);
            short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
            ext[0] = ceil_round(min(d - o * L0_K, L0_K), 8);
            ext[1] = da; ext[2] = o * L0_K; ext[3] = 0;
            AscendC::LoadData(ar, r1, load);
            a2_t_que.EnQue(ar); ar = a2_t_que.DeQue<A_T>();
            if (o == 0) r0 = ar; else r64 = ar;
        }
        ApplyResidentPairedRotationLoaded(r0, r64, b_global_tensor,
            c_global_tensor, N, N, d, width);
        a2_t_que.FreeTensor(r0);
        if (kt > 1) a2_t_que.FreeTensor(r64);
        a1_t_que.FreeTensor(r1);
    }

    // Apply the same resident R to B and Q before releasing its two L0A
    // blocks. This saves one R GM->L1/L0 load and one FIX_S/S_MTE2 handoff.
    __aicore__ inline void ProcessResidentPairedRotationAndQ(int d, int width,
        AscendC::GlobalTensor<B_T> q, int qWidth) {
        const int da = ceil_round(d, 16);
        static constexpr uint8_t pad[4]{};
        AscendC::SetFmatrix(1, ceil_round(d, 8), pad,
            AscendC::FmatrixMode::FMATRIX_RIGHT);
        AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);
        auto r1 = a1_t_que.AllocTensor<A_T>();
        AscendC::Nd2NzParams rcopy;
        rcopy.ndNum = 1; rcopy.nValue = d; rcopy.dValue = d;
        rcopy.srcDValue = strideA; rcopy.dstNzC0Stride = da;
        rcopy.dstNzNStride = 1;
        AscendC::DataCopy(r1, a_global_tensor, rcopy);
        a1_t_que.EnQue(r1); r1 = a1_t_que.DeQue<A_T>();
        AscendC::LocalTensor<A_T> r0, r64;
        const int kt = ceil_div(d, L0_K);
        for (int o = 0; o < kt; ++o) {
            auto ar = a2_t_que.AllocTensor<A_T>();
            AscendC::LoadData3DParamsV2Pro load;
            load.channelSize = ceil_round(d, 8);
            short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
            ext[0] = ceil_round(min(d - o * L0_K, L0_K), 8);
            ext[1] = da; ext[2] = o * L0_K; ext[3] = 0;
            AscendC::LoadData(ar, r1, load);
            a2_t_que.EnQue(ar); ar = a2_t_que.DeQue<A_T>();
            if (o == 0) r0 = ar; else r64 = ar;
        }
        ApplyResidentPairedRotationLoaded(r0, r64, b_global_tensor,
            c_global_tensor, N, N, d, width);
        ApplyResidentPairedRotationLoaded(r0, r64, q, q, d, d, d, qWidth);
        a2_t_que.FreeTensor(r0);
        if (kt > 1) a2_t_que.FreeTensor(r64);
        a1_t_que.FreeTensor(r1);
    }

    __aicore__ inline void ApplyResidentPairedRotationLoaded(
        AscendC::LocalTensor<A_T> r0, AscendC::LocalTensor<A_T> r64,
        AscendC::GlobalTensor<B_T> source, AscendC::GlobalTensor<C_T> destination,
        int sourceStride, int destinationStride, int d, int width) {
        for (int col = 0; col < width; col += L0_N) {
            const int nc = min(width - col, L0_N), na = ceil_round(nc, 16);
            auto x1 = b1_t_que.AllocTensor<B_T>();
            AscendC::Nd2NzParams copy;
            copy.ndNum = 1; copy.nValue = pairBlock; copy.dValue = nc;
            copy.srcDValue = sourceStride; copy.dstNzC0Stride = ceil_round(d, 8);
            copy.dstNzNStride = 1;
            AscendC::DataCopy(x1, source[pairRow0 * sourceStride + col], copy);
            AscendC::DataCopy(x1[pairBlock * 8],
                source[pairRow1 * sourceStride + col], copy);
            b1_t_que.EnQue(x1); x1 = b1_t_que.DeQue<B_T>();
            auto out = co1_t_que.AllocTensor<C_T>();
            for (int o = 0; o < ceil_div(d, L0_K); ++o) {
                const int kc = min(d - o * L0_K, L0_K);
                auto bx = b2_t_que.AllocTensor<B_T>();
                AscendC::LoadData3DParamsV2Pro load;
                load.channelSize = na; load.fMatrixCtrl = true;
                short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
                ext[0] = na; ext[1] = ceil_round(kc, 8);
                ext[2] = 0; ext[3] = o * L0_K;
                AscendC::LoadData(bx, x1, load);
                b2_t_que.EnQue(bx); bx = b2_t_que.DeQue<B_T>();
                AscendC::MmadParams mm;
                mm.m = max(d, 2); mm.n = nc; mm.k = kc;
                mm.cmatrixInitVal = o == 0;
                AscendC::Mmad(out, o == 0 ? r0 : r64, bx, mm);
                if (d * nc < 2560) AscendC::PipeBarrier<PIPE_M>();
                b2_t_que.FreeTensor(bx);
            }
            co1_t_que.EnQue(out); out = co1_t_que.DeQue<C_T>();
            AscendC::FixpipeParamsV220 fix;
            fix.nSize = nc; fix.mSize = pairBlock;
            fix.srcStride = ceil_round(d, 16); fix.dstStride = destinationStride;
            AscendC::Fixpipe(destination[pairRow0 * destinationStride + col], out, fix);
            AscendC::Fixpipe(destination[pairRow1 * destinationStride + col],
                out[pairBlock * 16], fix);
            co1_t_que.FreeTensor(out);
            b1_t_que.FreeTensor(x1);
        }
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
                AscendC::DataCopy(x[h*block*8],b_global_tensor[sourceRows[h]*N+col],copy);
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
                be[0]=na; be[1]=ceil_round(kc,8); be[2]=0; be[3]=part*d+k;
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
            AscendC::Fixpipe(c_global_tensor[outputRow0*N+col],out,fix);
            AscendC::Fixpipe(c_global_tensor[outputRow1*N+col],out[block*16],fix);
            co1_t_que.FreeTensor(out); b1_t_que.FreeTensor(x);
        }
        a1_t_que.FreeTensor(s[0]); a1_t_que.FreeTensor(s[1]);
    }

    // Default single-output Gram accumulator. One d-by-d L0C tile
    // survives all K chunks; only its final value is sent through FixPipe.
    // This changes FP32 summation grouping relative to 128-wide GM partials.
    // Requires SetPairedGramRows, d <= 128, width > 0 and N == d.
    // B1 stays live through both MTE1 loads. A2/B2 FreeTensor orders
    // reuse after their MMAD; CO1 dequeue orders the final M -> FIX edge.
    // The caller publishes GramAck only after its FIX_S completion fence.
    __aicore__ inline void ProcessResidentPairedGram(int d, int width) {
        const int da = ceil_round(d, 16);
        static constexpr uint8_t pad[4]{};
        auto out = co1_t_que.AllocTensor<C_T>();
        for (int k = 0; k < width; k += L1_K) {
            const int nk = min(width - k, L1_K);
            AscendC::SetFmatrix(1, ceil_round(nk, 8), pad, AscendC::FmatrixMode::FMATRIX_RIGHT);
            AscendC::SetFmatrix(1, da, pad, AscendC::FmatrixMode::FMATRIX_LEFT);
            auto x1 = b1_t_que.AllocTensor<B_T>();
            AscendC::Nd2NzParams copy;
            copy.ndNum = 1; copy.nValue = pairBlock; copy.dValue = nk;
            copy.srcDValue = K; copy.dstNzC0Stride = da;
            copy.dstNzNStride = 1;
            AscendC::DataCopy(x1, b_global_tensor[pairRow0 * K + k], copy);
            AscendC::DataCopy(x1[pairBlock * 8], b_global_tensor[pairRow1 * K + k], copy);
            b1_t_que.EnQue(x1); x1 = b1_t_que.DeQue<B_T>();
            for (int o = 0; o < ceil_div(nk, L0_K); ++o) {
                const int kc = min(nk - o * L0_K, L0_K), ka = ceil_round(kc, 8);
                auto ax = a2_t_que.AllocTensor<A_T>();
                AscendC::LoadData3DParamsV2Pro load;
                load.channelSize = ceil_round(nk, 8);
                short (&ext)[4] = *reinterpret_cast<short (*)[4]>(&load.extConfig);
                ext[0] = ka; ext[1] = da; ext[2] = o * L0_K; ext[3] = 0;
                AscendC::LoadData(ax, x1.template ReinterpretCast<A_T>(), load);
                a2_t_que.EnQue(ax);
                auto bx = b2_t_que.AllocTensor<B_T>();
                AscendC::LoadData2dParams bt;
                bt.startIndex = da * o * L0_K / 128;
                bt.repeatTimes = da / 16 * (ka / 8); bt.srcStride = 1;
                AscendC::LoadData(bx, x1, bt);
                b2_t_que.EnQue(bx);
                ax = a2_t_que.DeQue<A_T>(); bx = b2_t_que.DeQue<B_T>();
                AscendC::MmadParams mm;
                mm.m = max(d, 2); mm.n = d; mm.k = kc;
                mm.cmatrixInitVal = k == 0 && o == 0;
                AscendC::Mmad(out, ax, bx, mm);
                if (d * d < 2560) AscendC::PipeBarrier<PIPE_M>();
                a2_t_que.FreeTensor(ax); b2_t_que.FreeTensor(bx);
            }
            b1_t_que.FreeTensor(x1);
        }
        co1_t_que.EnQue(out); out = co1_t_que.DeQue<C_T>();
        AscendC::FixpipeParamsV220 fix;
        fix.nSize = d; fix.mSize = d; fix.srcStride = da; fix.dstStride = N;
        AscendC::Fixpipe(c_global_tensor, out, fix);
        co1_t_que.FreeTensor(out);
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
            int l1_k_aligned = ceil_round(l1_k, 8);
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
                        AscendC::DataCopy(b1_local_tensor[pairBlock * 8],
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
                        AscendC::DataCopy(b1_local_tensor[pairBlock * 8],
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
                                int l0_k_aligned = ceil_round(l0_k, 8);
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
                                    int loopCount = l0_k_aligned / 8;
                                    loadDataParams.startIndex = (l1_n_aligned * o * L0_K + n * L0_N * 8) / 128;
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
                                        loadDataParams.startIndex += (l1_n_aligned * 8) / 128;
                                        l0bOffset += 8 * l0_n_aligned;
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
                                    AscendC::Fixpipe(c_global_tensor[pairRow0 * N + offsetB], co1_local_tensor, fixpipe_params_v220);
                                    AscendC::Fixpipe(c_global_tensor[pairRow1 * N + offsetB], co1_local_tensor[pairBlock * 16], fixpipe_params_v220);
                                } else {
                                    AscendC::Fixpipe(c_global_tensor[offsetC + (k * L1_M + m * L0_M) * N + n * L0_N + j * L1_N], co1_local_tensor, fixpipe_params_v220);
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
