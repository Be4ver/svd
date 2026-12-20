// QR-only extraction from qdwh_sdc_fused_jacobi, 2026-11-25.
#pragma once
__aicore__ inline int align_to(int a, int b) {
    return (a + b - 1) / b * b;
}
// Union of the support of all reflectors in a QDWH panel, relative to
// its first row. Beyond this range every reflector is exactly zero.
__aicore__ inline int QdwhPanelActiveSpan(int rows, int cols, int offset,
                                           int panelWidth = 64) {
    const int remaining = rows - offset;
    const int support = rows - cols + panelWidth;
    return remaining < support ? remaining : support;
}
// AIV reductions read complete 64-float vectors. Publish their zero tail too,
// while AIC consumers retain the exact nonzero span above. Each Y column
// reserves the full padded QR height, including this alignment slack.
__aicore__ inline int QdwhPanelStorageSpan(int rows, int cols, int offset,
                                        int panelWidth = 64) {
    return align_to(QdwhPanelActiveSpan(rows, cols, offset, panelWidth), 64);
}
// bQueueIn holds one maximum-size implicit reflector plus alignment slack.
// Retain paired MTE2 reads only while both reflectors fit that allocation.
__aicore__ inline int QdwhReflectorBatchColumns(int span, int columns) {
    return columns * span <= kQrChunkSize + 64 ? columns : 1;
}
namespace AscendC
{
    // Contiguous FP32 UB copy: 64 elements/repeat, at most 255 repeats.
    // Both bases are 32-byte aligned; the final mask preserves padding.
    __aicore__ inline void CopyUbContiguousFloat(LocalTensor<float> dst,
                                                LocalTensor<float> src,
                                                int32_t count)
    {
        PipeBarrier<PIPE_V>(); // vector producer -> uint32 vcopy source
        int32_t offset = 0;
        while (count - offset >= 64) {
            const int32_t blocks = (count - offset) / 64;
            const uint8_t repeats = static_cast<uint8_t>(min(blocks, 255));
            Copy(dst[offset], src[offset], uint64_t(64), repeats, {1, 1, 8, 8});
            offset += static_cast<int32_t>(repeats) * 64;
        }
        if (count > offset) {
            Copy(dst[offset], src[offset], uint64_t(count - offset), uint8_t(1),
                 {1, 1, 8, 8});
        }
    }

    // ------------------------------------------------------------------------
    // 批量实现（多个矩阵的同一个 panel 合并成一批，一趟跑完所有 phase）
    // ------------------------------------------------------------------------
    class qdwh_vec
    {
    public:
        __aicore__ inline qdwh_vec() : M(0), N(0), padM(0), padN(0) {}

        __aicore__ inline void Init(TBufPool<TPosition::VECCALC, 16> *pipe)
        {
            pipe->InitBuffer(aQueueIn, 1, 2 * chunkSize * sizeof(float));
#if QDWH_FAST_PANEL_ONLY
            pipe->InitBuffer(bQueueIn, 1, chunkSize * sizeof(float));
#else
            pipe->InitBuffer(bQueueIn, 1, (chunkSize + 64) * sizeof(float));
#endif
            pipe->InitBuffer(aQueueOut, 1, chunkSize * sizeof(float));
            // 【修正3】T_local 现在要装 kMaxG 个矩阵的 T，每个 blockDim*columns*columns；
            //          原来只给了 1024 float，blockDim>32 时（910B3 常见 40/48）直接越界。
            //          这里按 blockDim <= 64、columns == 2 (=> blockDim*4 <= 256) 预留。
            pipe->InitBuffer(tQueueDst, 1, kMaxG * 64 * 4 * sizeof(float)); // 2048 float = 8KB
            // 保留 12,288-float scratch。大 QDWH 使用隐式单位阵，单列活动跨度
            // 不超过 8,256；双列分支在 8,192 行处结束。
            pipe->InitBuffer(workQueue, kUbWorkFloats * sizeof(float));
        }

        __aicore__ inline void SetMatrix(__gm__ uint8_t *APad_, __gm__ uint8_t *tau_, __gm__ uint8_t *T_, __gm__ uint8_t *W_, __gm__ uint8_t *Y_, __gm__ uint8_t *P_,int batch)
        {
            APad.SetGlobalBuffer((__gm__ float *)APad_);
            tau.SetGlobalBuffer((__gm__ float *)tau_);
            T.SetGlobalBuffer((__gm__ float *)T_);
            W.SetGlobalBuffer((__gm__ float *)W_);
            Y.SetGlobalBuffer((__gm__ float *)Y_);
            P.SetGlobalBuffer((__gm__ int32_t *)P_);
            this->batch = batch;
            shapesForced = false;   // 默认仍从 P 读 shapes
            shapesBatch = false;
        }

        __aicore__ inline void SetComputeQ(bool enabled,bool thin=false) {
            computeQ_ = enabled;
            thinQ_ = thin;
        }

        // 单矩阵、已知 m/n 时直接指定 shapes，避免读 host 的 P 数组。
        __aicore__ inline void SetDims(int mm, int nn)
        {
            forcedM = mm;
            forcedN = nn;
            shapesForced = true;
            shapesBatch = false;
        }

        // ------------------------------------------------------------------
        // 【batch QR】直接给定批内每个矩阵的 QR 输入形状：
        //   mArr[b] = 行数（QDWH 里是 2*nPad[b]），nArr[b] = 列数（nPad[b]）。
        // 一次设置好 b 的 m/n/size/tauOff/yOff/maxK/panelYSize，之后 InitShapes()
        // 直接返回（不再从 P 读、也不再被 forcedM/forcedN 覆盖）。
        // ------------------------------------------------------------------
        __aicore__ inline void SetDimsBatch(const int *mArr, const int *nArr, int cnt)
        {
            batch = cnt;
            int tauSizeAll = 0, ySizeAll = 0;
            max_M = 0;
            maxK = 0;
            for (int b = 0; b < cnt; ++b) {
                m[b] = mArr[b];
                n[b] = nArr[b];
                size[b] = (b == 0) ? 0 : m[b - 1] * n[b - 1];
                tauOff[b] = tauSizeAll;
                tauSizeAll += n[b];
                yOff[b] = ySizeAll;
                ySizeAll += 64 * m[b];
                max_M = max(max_M, m[b]);
                maxK = max(maxK, min(m[b], n[b]));
            }
            M = max_M;
            panelYSize = ySizeAll;
            shapesForced = false;
            shapesBatch = true;
        }

        // 从 P 读入形状。P 描述的是“QR 输入矩阵”的 shapes：
        //   m[k] = P[2k+1]（QR 输入行数），n[k] = P[2k]（QR 输入列数）。
        // 对 QDWH，P 传的是 (N, M+N)，因此 m=qd、n=N；对普通 QR，
        // P 传的是 (M, N)，因此 m=N、n=M。两种情况下本类都按 m x n 处理。
        __aicore__ inline void InitShapes()
        {
            if (shapesBatch) {
                // SetDimsBatch 已经把 m[]/n[]/size[]/tauOff[]/yOff[]/maxK/panelYSize
                // 全部就位；这里必须**原样返回**（下面的 maxK=0 会把 panel 循环清空）。
                return;
            }
            int tauSizeAll = 0, ySizeAll = 0;
            max_M = 0;
            maxK = 0;
            if (shapesForced) {
                m[0] = forcedM;
                n[0] = forcedN;
                size[0] = 0;
                tauOff[0] = 0;
                yOff[0] = 0;
                max_M = forcedM;
                maxK = min(forcedM, forcedN);
                M = forcedM;
                panelYSize = 64 * forcedM;
                return;
            }
            for (int k = 0; k < batch; ++k) {
                m[k] = P.GetValue(2 * k + 1);
                n[k] = P.GetValue(2 * k);
                size[k] = (k == 0) ? 0 : m[k - 1] * n[k - 1];
                tauOff[k] = tauSizeAll;
                tauSizeAll += n[k];
                yOff[k] = ySizeAll;
                ySizeAll += 64 * m[k];
                max_M = max(max_M, m[k]);
                maxK = max(maxK, min(m[k], n[k]));
            }
            M = max_M;
            panelYSize = ySizeAll;
        }

        __aicore__ inline void BuildPlanFast(int offsetM, int panelSize,
                                         int *planS, int *planE, int &planNum)
        {
            planNum = 0;
            int s = 0;
            while (s < batch) {
                // 行、列任一不足 offset+panel_size 的矩阵不再参与本列块
                while (s < batch && min(m[s], n[s]) < offsetM + panelSize) { ++s; }
                if (s >= batch) { break; }
                int e = s;
                int tot = 0, maxLen = 0;
                while (e < batch && min(m[e], n[e]) >= offsetM + panelSize) {
                    const int len = m[e] - offsetM;
                    const int count = e - s + 1;
                    const int maxNext = maxLen > len ? maxLen : len;
                    // tQueueDst has 15*256 floats. Each matrix needs a
                    // 128-float T and two eight-float tau slots at 32 AIVs.
                    const int localW = (chunkSize - count * 16 - 8) / 512;
                    const int spill = count > localW ? count - localW : 0;
                    const bool fits = tot + len <= chunkSize &&
                        count * 144 <= kSdcBatchMax * 256 && localW >= 0 &&
                        (spill == 0 || (maxNext * 2 <= chunkSize &&
                         spill * 512 <= kUbWorkFloats - chunkSize));
                    if (e > s && !fits) break;
                    tot += len;
                    maxLen = maxNext;
                    ++e;
                }
                planS[planNum] = s;
                planE[planNum] = e;
                ++planNum;
                s = e;
            }
        }

        __aicore__ inline void BuildPlan(int offsetM, int panelSize, int columns,
                                         int *planS, int *planE, int &planNum)
        {
            planNum = 0;
            int s = 0;
            while (s < batch) {
                // 行、列任一不足 offset+panel_size 的矩阵不再参与本列块
                while (s < batch && min(m[s], n[s]) < offsetM + panelSize) { ++s; }
                if (s >= batch) { break; }
                int e = s;
                int tot = 0, maxLen = 0;
                while (e < batch && min(m[e], n[e]) >= offsetM + panelSize) {
                    // The one-column 16K panel uses a 16K-float private A slot,
                    // but its shared reflector staging buffer is only 8K+64.
                    // Keep each such matrix in its own complete QR work group.
                    if (columns == 1 && e > s) break;
                    const int len = m[e] - offsetM;
                    const int count = e - s + 1;
                    const int maxNext = maxLen > len ? maxLen : len;
                    // tQueueDst has 15*256 floats. Each matrix needs a
                    // 128-float T and two eight-float tau slots at 32 AIVs.
                    const int localW = (chunkSize - count * 16 - 8) / 512;
                    const int spill = count > localW ? count - localW : 0;
                    const int vectorCapacity = columns == 1 ? 2 * chunkSize : chunkSize;
                    const bool fits = tot + len <= vectorCapacity &&
                        count * 144 <= kSdcBatchMax * 256 && localW >= 0 &&
                        (spill == 0 || (maxNext * 2 <= chunkSize &&
                         spill * 512 <= kUbWorkFloats - chunkSize));
                    if (e > s && !fits) break;
                    tot += len;
                    maxLen = maxNext;
                    ++e;
                }
                planS[planNum] = s;
                planE[planNum] = e;
                ++planNum;
                s = e;
            }
        }

        // Select once per QR call. The fast reflector loop contains no large-panel
        // staging checks; every endpoint makes the same decision from its shapes.
#if !QDWH_FAST_PANEL_ONLY
        template<bool implicitIdentity = false>
        __aicore__ inline void ComputeAll(int blockDim, int blockIdx, int qrFlag = 0x1)
        {
            InitShapes();
            // With cols=0 this is a lower bound valid for every matrix in
            // the batch. Most small QR calls need no extra shape scan.
            bool fastPanel = QdwhQrFastPanelFits(max_M, 0, implicitIdentity);
            if (!fastPanel && implicitIdentity && max_M <= 6144) {
                fastPanel = true;
                for (int b = 0; b < batch; ++b)
                    if (!QdwhQrFastPanelFits(m[b], n[b], true)) fastPanel = false;
            }
            if (fastPanel) {
                ComputeAllFast<implicitIdentity>(blockDim, blockIdx, qrFlag);
            } else if (implicitIdentity && QdwhQrColumns(max_M) == kQrSingleColumns) {
                ComputeAllLarge<implicitIdentity, kQrSingleColumns>(blockDim, blockIdx, qrFlag);
            } else {
                ComputeAllLarge<implicitIdentity, kQrColumns>(blockDim, blockIdx, qrFlag);
            }
        }
#endif

        template<bool implicitIdentity = false>
#if QDWH_FAST_PANEL_ONLY
        __aicore__ inline void ComputeAll(int blockDim, int blockIdx, int qrFlag = 0x1)
#else
        __aicore__ inline void ComputeAllFast(int blockDim, int blockIdx, int qrFlag = 0x1)
#endif
        {
            int offset = 0;
            int flag = 0;
            int columns = kQrColumns;      // 点积区容量与 host guard 都以此为准
            int align_blockdim = min(32, blockDim);
            // 与 cube 侧保持一致：T 按 32x32x16 预留（host 也是 batch*32*32*32）
            panelTSize = 32 * 32 * 16;
            int32_t eventIDMTE3ToMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));
#if QDWH_FAST_PANEL_ONLY
            InitShapes();
#endif


            int panel_size = align_blockdim * columns;
            int planS[kSdcGroupMax], planE[kSdcGroupMax], planNum = 0;
            for (; offset + panel_size <= maxK;) {
                CrossCoreWaitFlag(qrFlag + 1);
                // mode2 only joins one AIC and its two AIVs. Complete the
                // group rendezvous before any AIV loads the next panel.
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
                BuildPlanFast(offset, panel_size, planS, planE, planNum);
                // Batch-one thin Q replays Y in reverse order after QR.
                // The original Y index adds flag*panelYSize, T still ping-pongs.
                if (thinQ_) yOff[0]=(offset-flag*panel_size)*max_M;
                const bool rOnlyLast = !implicitIdentity && !computeQ_ && offset + panel_size == maxK;

                if (blockIdx < align_blockdim) {
                    ComputeBatch<implicitIdentity>(align_blockdim, blockIdx, offset, flag, columns,
                                 planS, planE, planNum, rOnlyLast);
                }
                else {
                    // 空转核：每个“批”都要陪计算核走完一轮 (blockDim + 2) 次同步
                    for (int c = 0; c < planNum; ++c) {
                        syn_all(align_blockdim, 0, rOnlyLast);
                    }
                }

                //AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
                //AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);

                CrossCoreSetFlag<0x2, PIPE_MTE3>(qrFlag);

                flag = flag ^ 1;
                offset += panel_size;
            }
        }

        template<bool implicitIdentity, int columns>
        __aicore__ inline void ComputeAllLarge(int blockDim, int blockIdx, int qrFlag = 0x1)
        {
            int offset = 0;
            int flag = 0;
            int align_blockdim = min(32, blockDim);
            // 与 cube 侧保持一致：T 按 32x32x16 预留（host 也是 batch*32*32*32）
            panelTSize = 32 * 32 * 16;
            int32_t eventIDMTE3ToMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_MTE2));


            int panel_size = align_blockdim * columns;
            int planS[kSdcGroupMax], planE[kSdcGroupMax], planNum = 0;
            for (; offset + panel_size <= maxK;) {
                CrossCoreWaitFlag(qrFlag + 1);
                // mode2 only joins one AIC and its two AIVs. Complete the
                // group rendezvous before any AIV loads the next panel.
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
                BuildPlan(offset, panel_size, columns, planS, planE, planNum);
                if (thinQ_) yOff[0]=(offset-flag*panel_size)*max_M;

                const bool rOnlyLast = !implicitIdentity && !computeQ_ && offset + panel_size == maxK;
                if (blockIdx < align_blockdim) {
                    ComputeBatchLarge<implicitIdentity, columns>(align_blockdim, blockIdx, offset, flag,
                                 planS, planE, planNum, rOnlyLast);
                }
                else {
                    // 空转核：每个“批”都要陪计算核走完一轮 (blockDim + 2) 次同步
                    for (int c = 0; c < planNum; ++c) {
                        syn_all(align_blockdim, 0, rOnlyLast);
                    }
                }

                //AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
                //AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);

                CrossCoreSetFlag<0x2, PIPE_MTE3>(qrFlag);

                flag = flag ^ 1;
                offset += panel_size;
            }
        }

        __aicore__ inline void syn_all(int blockDim, int blockIdx, bool rOnlyLast = false)
        {
            if (!rOnlyLast) {
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
            for(int k = blockIdx + 1; k != blockDim; k++) {
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                // 读取中间结果
                CrossCoreWaitFlag(0x0);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
        }

        // Select one implicit pivot using an aligned vector address. The
        // surrounding alignment padding stays zero; no scalar UB store is needed.
        __aicore__ inline void PutPivot(LocalTensor<float> dst, int index, float value)
        {
            uint64_t mask[2] = {uint64_t(1) << (index & 7), 0};
            Duplicate(dst[index & ~7],value,mask,1,1,8);
        }
        template<bool implicitIdentity = false>
        __aicore__ inline void ComputeBatch(int blockDim, int blockIdx, int offsetM, int flag,
                                            int columns, int *planS, int *planE, int nPlan,
                                            bool rOnlyLast = false)
        {
            const int kSpan      = chunkSize;                       // 8192：a 的列间距 = 单列容量
            const int WStride    = 2048;                            // ★ W 中每矩阵占用（host 需 batch*WStride）
            const int TStride    = blockDim * columns * columns;     // 每矩阵 T_local 步长
            const int TRowStride = blockDim * columns * 8;           // 每矩阵“分散 T 行”步长

            LocalTensor<float> workLocal = workQueue.Get<float>();
            LocalTensor<float> a = aQueueIn.AllocTensor<float>();
            LocalTensor<float> b = bQueueIn.AllocTensor<float>();
            LocalTensor<float> householder_v = aQueueOut.AllocTensor<float>();
            LocalTensor<float> T_local = tQueueDst.AllocTensor<float>();

            int32_t eventIDVToMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
            int32_t eventIDMTE2ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
            int32_t eventIDMTE3ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V));
            int32_t eventIDVToMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));

            int lineOffset[kSdcGroupMax];
            // 【修正1】原为 int tau_k[kSdcGroupMax]：tau 一般 < 1，赋值时被截断成 0，
            //         Phase2 的 Axpy 全部退化成“乘 0”，前序反射子根本没作用到本核列上。
            float tau_k[kSdcGroupMax];
            float wdot[8];        // Phase 2 批量归约：columns 个点积结果（columns <= 8）
            // The group array covers every node; UB capacity limits each chunk.
            int degFlag[kSdcGroupMax];


            // APad 中各矩阵基址（等价于原 ComputeAll 里 batchOffset 的累加，含自身 size）
            int baseOf[kSdcGroupMax];
            baseOf[0] = size[0];
            for (int t = 1; t < batch; ++t) {
                baseOf[t] = baseOf[t - 1] + size[t];
            }
            // ================= 切批：每批完整跑一遍所有 phase =================
            for (int pc = 0; pc < nPlan; ++pc) {
                const int chunkStart = planS[pc];
                const int chunkEnd   = planE[pc];
                const int Gnum       = chunkEnd - chunkStart;
                if (Gnum <= 0) { continue; }

                // T and tau share T_local. Extra wg rows use workLocal's
                // tail only when BuildPlan guarantees all dot products fit
                // below chunkSize, so no concurrent data overlaps.
                const int scratchG = Gnum > kMaxG ? Gnum : kMaxG;
                const int scBase = TStride * scratchG;
                LocalTensor<float> tauLocal = T_local[scBase];
                LocalTensor<float> tauUb = T_local[scBase + 8 * scratchG];
                LocalTensor<float> hvW = householder_v;
                const int wOffset = 8 * scratchG * columns;
                const int slots = (chunkSize - wOffset - 8) / TRowStride;
                const int localW = Gnum < slots ? Gnum : slots;
                LocalTensor<float> tmp8 = householder_v[wOffset + localW * TRowStride];

                // 批内打包偏移（对应草稿里的 lineOffset / totallen / shapeNum）
                int totallen = 0;
                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                    lineOffset[bidx] = totallen;
                    totallen += m[bidx] - offsetM;
                }
                for (int gi = 0; gi < Gnum; ++gi) {
                    degFlag[gi] = 0;
                    Duplicate<float>(tauLocal[gi * 8], 0.0f, 8);
                }
                if (!rOnlyLast) Duplicate<float>(hvW, 0.0f, scratchG * columns * 8);

                if constexpr (implicitIdentity) {

                    // At panel p, logical rows [p, M+p) are materialized (length M).
                    // Each column loads only this prefix. Reflector r activates one
                    // bottom pivot at UB index M+r. At most 64 alignment/panel zeros
                    // are initialized; the remaining identity suffix stays implicit.
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int topM = m[bidx] - n[bidx];
                        for (int j = 0; j < columns; ++j) {
                            DataCopyParams cp{1, static_cast<uint16_t>(topM * 4), 0, 0};
                            DataCopyPadParams pp{true, 0, 0, 0};
                            DataCopyPad(a[kSpan*j + lineOffset[bidx]],
                                APad[baseOf[bidx] + m[bidx]*(offsetM + blockIdx*columns+j) + offsetM], cp, pp);
                        }
                    }
                    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);

                    for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                        const int lo=lineOffset[bidx],topM=m[bidx]-n[bidx];
                        const int pad=align_to(topM+(blockIdx+1)*columns,64)-topM;
                        for(int j=0;j<columns;++j) Duplicate(a[kSpan*j+lo+topM],0.0f,pad);
                    }
                    for (int k = 0; k < blockIdx; ++k) {
                        CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                        CrossCoreWaitFlag(0x0);
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int gi = bidx-chunkStart, lo = lineOffset[bidx];
                            const int topM = m[bidx]-n[bidx];
                            const int yLen = align_to(topM+(k+1)*columns,64);
                            const int ybase = flag*panelYSize+yOff[bidx]+m[bidx]*k*columns;
                            DataCopyExtParams cpY{static_cast<uint16_t>(columns),
                                static_cast<uint32_t>(yLen*4),
                                static_cast<uint32_t>((m[bidx]-yLen)*4),0,0};
                            DataCopyPadExtParams<float> noPad{false,0,0,0};
                            DataCopyPad(b,Y[ybase],cpY,noPad);
                            DataCopyExtParams cpTau{1,static_cast<uint32_t>(columns*4),0,0,0};
                            DataCopyPad(tauUb[gi*8],tau[tauOff[bidx]+offsetM+k*columns],cpTau,noPad);
                            SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                            WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                            for (int i=0;i<columns;++i) {
                                const int activeM=align_to(topM+k*columns+i+1,64);
                                for (int j=0;j<columns;++j) {
                                    const int woff=j*(m[bidx]-offsetM);
                                    Mul(workLocal[woff],a[kSpan*j+lo],b[i*yLen],activeM);
                                    ReduceSum(workLocal[woff],workLocal[woff],workLocal[woff],activeM);
                                }
                                const float ti=tauUb.GetValue(gi*8+i);
                                for (int j=0;j<columns;++j) wdot[j]=workLocal.GetValue(j*(m[bidx]-offsetM));
                                for (int j=0;j<columns;++j) {
                                    const float scale=-ti*wdot[j];
                                    Axpy(a[kSpan*j+lo],b[i*yLen],scale,activeM);
                                }
                            }
                            SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
                            WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
                        }
                    }

                    for (int i=0;i<columns;++i) {
                        const int r=blockIdx*columns+i;
                        for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                            const int gi=bidx-chunkStart,lo=lineOffset[bidx];
                            const int activeM=m[bidx]-n[bidx]+r;
                            PutPivot(a[kSpan*i+lo],activeM,1.0f);
                            Mul(workLocal[lo],a[kSpan*i+lo],a[kSpan*i+lo],align_to(activeM+1,64));
                            if(r>0) Duplicate(workLocal[lo],0.0f,r);
                            // Inject +1 before reduction, at its original logical index.
                            ReduceSum(workLocal[lo],workLocal[lo],workLocal[lo],align_to(activeM+1,64));
                            const float x0=a.GetValue(kSpan*i+lo+r);
                            const float norm2=workLocal.GetValue(lo);
                            if(norm2 <= 1.1754943508222875e-38f || norm2==x0*x0) {

                                PutPivot(tauLocal,gi*8+i,0.0f);
                                degFlag[gi]=1;
                            } else {
                                degFlag[gi]=0;
                                const float nx=sqrt(norm2),al=x0<0?-nx:nx;

                                PutPivot(a[kSpan*i+lo],r,x0+al);
                                PutPivot(tauLocal,gi*8+i,1.0f/(norm2+x0*al));
                            }
                            // Keep the shared panel support dense for cube consumers;
                            // no consumer reads the all-zero suffix beyond it.
                            const int panelSpan=QdwhPanelActiveSpan(m[bidx], n[bidx], offsetM);
                            CopyUbContiguousFloat(b[lo],a[kSpan*i+lo],align_to(activeM+1,64));
                            if(panelSpan>align_to(activeM+1,64)) Duplicate(b[lo+align_to(activeM+1,64)],0.0f,panelSpan-align_to(activeM+1,64));
                            if(r>0) Duplicate(b[lo],0.0f,r);
                            if(degFlag[gi]) Duplicate(b[lo],0.0f,align_to(activeM+1,64));
                        }
                        SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                        WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                        for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                            DataCopy(Y[flag*panelYSize+yOff[bidx]+m[bidx]*r],b[lineOffset[bidx]],
                                     QdwhPanelActiveSpan(m[bidx], n[bidx], offsetM));
                        }
                        SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                        WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                        for (int j=i+1;j<columns;++j) {
                            for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                                const int gi=bidx-chunkStart,lo=lineOffset[bidx];
                                const int activeM=m[bidx]-n[bidx]+r;
                                Mul(workLocal[lo],a[kSpan*j+lo],b[lo],align_to(activeM+1,64));
                                if(r>0) Duplicate(workLocal[lo],0.0f,r);
                                ReduceSum(workLocal[lo],workLocal[lo],workLocal[lo],align_to(activeM+1,64));
                                const float scale=-tauLocal.GetValue(gi*8+i)*workLocal.GetValue(lo);
                                if(!degFlag[gi]) Axpy(a[kSpan*j+lo],b[lo],scale,align_to(activeM+1,64));
                            }
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                    WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                    for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                        DataCopyParams cpTau{1,static_cast<uint16_t>(columns*4),0,0};
                        DataCopyPad(tau[tauOff[bidx]+blockIdx*columns+offsetM],
                                    tauLocal[(bidx-chunkStart)*8],cpTau);
                    }
                    CrossCoreSetFlag<0x0,PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);

                    for (int i=columns-1;i>=0;--i) {
                        for (int j=i-1;j>=0;--j) {
                            for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                                const int gi=bidx-chunkStart,lo=lineOffset[bidx];
                                const int activeM=m[bidx]-n[bidx]+blockIdx*columns+j;
                                Mul(workLocal[lo],a[kSpan*i+lo],a[kSpan*j+lo],align_to(activeM+1,64));
                                if(blockIdx*columns+i>0) Duplicate(workLocal[lo],0.0f,blockIdx*columns+i);
                                ReduceSum(workLocal[lo],workLocal[lo],workLocal[lo],align_to(activeM+1,64));
                                hvW.SetValue((gi*columns+i)*8+j,workLocal.GetValue(lo));
                            }
                        }
                        for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                            const int gi=bidx-chunkStart;
                            DataCopy(W[bidx*WStride+blockDim*8*i+blockIdx*8+(blockIdx%2)*1024],
                                     hvW[(gi*columns+i)*8],8);
                        }
                    }
                    CrossCoreSetFlag<0x0,PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);
                } else {
                    // ==================== Phase 1: 载入整批 ====================
                    // 每矩阵每列各一次 DataCopyPad（blockCount=1，绕开 DataCopyPad 的
                    // dstStride 在新旧 CANN 版本里单位不一致的问题）
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int curM = m[bidx] - offsetM;
                        const int gPad = m[bidx];
                        for (int j = 0; j < columns; ++j) {
                            DataCopyParams cp{1, static_cast<uint16_t>(curM * sizeof(float)), 0, 0};
                            DataCopyPadParams pp{true, 0, 0, 0};
                            DataCopyPad(a[kSpan * j + lineOffset[bidx]],
                                        APad[baseOf[bidx] + gPad * offsetM + offsetM +
                                             gPad * (blockIdx * columns + j)], cp, pp);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

                    // ========== Phase 2: 应用前序核的 Householder（批量 Mul）==========
                    for (int k = 0; k != blockIdx; k++) {
                        CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                        CrossCoreWaitFlag(0x0);
                        if (Gnum == 1) {
                            // ---- 单矩阵（本项目的情形）：一个 k 的 columns 列用一次多行 copy ----
                            const int curM1 = m[chunkStart] - offsetM;
                            const int gPad1 = m[chunkStart];
                            const int offsetY1 = flag * panelYSize + yOff[chunkStart];
                            DataCopyPadExtParams<float> noPad2{false, 0, 0, 0};
                            DataCopyExtParams cpY{static_cast<uint16_t>(columns),
                                                  static_cast<uint32_t>(curM1 * 4),
                                                  static_cast<uint32_t>((gPad1 - curM1) * 4),
                                                  0, 0};
                            DataCopyPad(b, Y[offsetY1 + gPad1 * k * columns], cpY, noPad2);
                            // tau 也走 MTE2（同一批）
                            DataCopyExtParams cpTau1{1, static_cast<uint32_t>(columns * 4), 0, 0, 0};
                            DataCopyPad(tauUb, tau[tauOff[chunkStart] + k * columns + offsetM], cpTau1, noPad2);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                            for (int i = 0; i != columns; i++) {
                                tau_k[chunkStart] = tauUb.GetValue(i);
                                // 【批量归约】同一个 Householder 向量 i 对 columns 列的点积
                                // 先把 Mul+ReduceSum 全部发出去（每个 j 占一个 workLocal slot），
                                // 再一次性读回标量，最后统一 Axpy —— 原来每个 (i,j) 都要一次
                                // GetValue 等向量流水（锁步），columns² 次 → columns 次。
                                // 注意不能跨 i 批：i 的 Axpy 会改 a，i+1 的点积必须用更新后的 a。
                                for (int j = 0; j != columns; j++) {
                                    const int off = j * curM1;
                                    Mul(workLocal[off], a[kSpan * j], b[i * curM1], curM1);
                                    ReduceSum(workLocal[off], workLocal[off], workLocal[off], curM1);
                                }
                                for (int j = 0; j != columns; j++) {
                                    wdot[j] = workLocal.GetValue(j * curM1);
                                }
                                for (int j = 0; j != columns; j++) {
                                    Axpy(a[kSpan * j], b[i * curM1],
                                         -tau_k[chunkStart] * wdot[j], curM1);
                                }
                            }
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                    } else {
                        // tau: 每 (k, 矩阵) 一次 MTE2（columns 个 float），替代 per-i scalar 读
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            DataCopyExtParams cpTau{1, static_cast<uint32_t>(columns * 4), 0, 0, 0};
                            DataCopyPadExtParams<float> ppTau{false, 0, 0, 0};
                            DataCopyPad(tauUb[(bidx - chunkStart) * 8], tau[tauOff[bidx] + k * columns + offsetM],
                                        cpTau, ppTau);
                        }
                        for (int i = 0; i != columns; i++) {
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int curM = m[bidx] - offsetM;
                                const int gPad = m[bidx];
                                int offsetY = flag * panelYSize + yOff[bidx];
                                DataCopy(b[lineOffset[bidx]], Y[offsetY + gPad * k * columns + gPad * i], curM);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                tau_k[bidx] = tauUb.GetValue((bidx - chunkStart) * 8 + i);
                            }
                            for (int j = 0; j != columns; j++) {
                                Mul(workLocal, a[kSpan * j], b, totallen);       // 批量
                                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                    const int curM = m[bidx] - offsetM;
                                    const int lo = lineOffset[bidx];
                                    ReduceSum(workLocal[lo], workLocal[lo], workLocal[lo], curM);
                                    Axpy(a[kSpan * j + lo], b[lo],
                                         -tau_k[bidx] * workLocal.GetValue(lo), curM);
                                }
                            }
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                        }
                        }
                    }

                    // ====== Phase 3: Householder 形成 + 本核两列互相更新（批量 Mul）======
                    for (int i = 0; i != columns; i++) {
                        const int m0 = blockIdx * columns + i;

                        // --- 列范数平方：批量 Mul + 逐矩阵分段规约 ---
                        Mul(workLocal, a[kSpan * i], a[kSpan * i], totallen);
                        if (m0 > 0) {
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                Duplicate<float>(workLocal[lineOffset[bidx]], 0, m0);
                            }
                        }
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int curM = m[bidx] - offsetM;
                            ReduceSum(workLocal[lineOffset[bidx]], workLocal[lineOffset[bidx]],
                                      workLocal[lineOffset[bidx]], curM);
                        }

                        // --- 逐矩阵标量处理（sqrt / tau），与原实现逐条对应 ---
                        // v0（= x0 + alpha，Householder 向量的首元）只用在那两处已删除的
                        // 死代码里（tau*v0^2 与 APad 归一化），所以整块 v0 缓冲也一起去掉。
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int gi = bidx - chunkStart;
                            const int lo = lineOffset[bidx];
                            float x0 = a.GetValue(kSpan * i + lo + m0);
                            rDiagonal[gi * columns + i] = x0;
                            float norm_2 = workLocal.GetValue(lo);
                            // Subnormal squared residuals can overflow the unnormalized
                            // Householder reciprocal. Their norm is below 1.1e-19
                            // after maxabs scaling, so treat them as zero in FP32.
                            if (norm_2 <= 1.1754943508222875e-38f || norm_2 == x0 * x0) {

                                PutPivot(tauLocal,gi*8+i,0.0f);
                                degFlag[gi] = 1;
                        } else {
                                degFlag[gi] = 0; // The flag belongs to this column.
                                float norm_x = sqrt(norm_2);
                                float al = x0 < 0 ? -norm_x : norm_x;
                                rDiagonal[gi * columns + i] = -al;

                                // The last column of an R-only final panel has
                                // no reflector consumer, including on this AIV.
                                if (!rOnlyLast || blockIdx + 1 < blockDim || i + 1 < columns) {
                                    PutPivot(a[kSpan * i + lo],m0,x0+al);
                                    PutPivot(tauLocal,gi*8+i,1.0f / (norm_2 + x0 * al));
                                }
                            }
                        }

                        if (rOnlyLast && blockIdx + 1 == blockDim && i + 1 == columns) continue;
                        // --- hv：复用 b，= a 本列，前 m0 个清 0；退化矩阵整段清 0 ---
                        CopyUbContiguousFloat(b, a[kSpan * i], totallen);
                        if (m0 > 0) {
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                Duplicate<float>(b[lineOffset[bidx]], 0, m0);
                            }
                        }
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int gi = bidx - chunkStart;
                            if (degFlag[gi]) {
                                Duplicate<float>(b[lineOffset[bidx]], 0, m[bidx] - offsetM);
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                        if (!rOnlyLast || blockIdx + 1 < blockDim) for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int curM = m[bidx] - offsetM;
                            int offsetY = flag * panelYSize + yOff[bidx];
                            DataCopy(Y[offsetY + m[bidx] * (blockIdx * columns + i)],
                                     b[lineOffset[bidx]], curM);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);

                        // --- 用本列更新后面的列：a_j -= tau * <a_j, hv> * hv ---
                        for (int j = i + 1; j != columns; j++) {
                            Mul(workLocal, a[kSpan * j], b, totallen);
                            if (m0 > 0) {
                                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                    Duplicate<float>(workLocal[lineOffset[bidx]], 0, m0);
                                }
                            }
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int curM = m[bidx] - offsetM;
                                ReduceSum(workLocal[lineOffset[bidx]], workLocal[lineOffset[bidx]],
                                          workLocal[lineOffset[bidx]], curM);
                            }
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int gi = bidx - chunkStart;
                                if (degFlag[gi]) { continue; }           // tau=0，等价于跳过
                                const int curM = m[bidx] - offsetM;
                                const int lo = lineOffset[bidx];
                                Axpy(a[kSpan * j + lo], b[lo],
                                     -tauLocal.GetValue(gi * 8 + i) * workLocal.GetValue(lo), curM);
                            }
                        }
                    }
                    // Partial DMA stores avoid scalar cache-line writeback collisions
                    // between AIVs owning adjacent tau values.
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                    if (!rOnlyLast || blockIdx + 1 < blockDim) for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int gi = bidx - chunkStart;
                        DataCopyParams cpTauOut{1, static_cast<uint16_t>(columns * sizeof(float)), 0, 0};
                        DataCopyPad(tau[tauOff[bidx] + blockIdx * columns + offsetM],
                                    tauLocal[gi * 8], cpTauOut);
                    }

                    // 等待本核 v 向量拷贝过去
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);

                    // W only serves the block T factor. The last R-only panel
                    // still publishes Y/tau above for its later AIV columns.
                    if (!rOnlyLast) {
                    // ========== Phase 4a: 本核 w_ij 计算 + 写 W（批量 Mul）==========
                    for (int i = columns - 1; i >= 0; i--) {
                        for (int j = i - 1; j >= 0; j--) {
                            Mul(workLocal, a[kSpan * i], a[kSpan * j], totallen);
                            if (blockIdx * columns + i > 0) {
                                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                    Duplicate<float>(workLocal[lineOffset[bidx]], 0, blockIdx * columns + i);
                                }
                            }
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int curM = m[bidx] - offsetM;
                                ReduceSum(workLocal[lineOffset[bidx]], workLocal[lineOffset[bidx]],
                                          workLocal[lineOffset[bidx]], curM);
                            }
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int gi = bidx - chunkStart;
                                hvW.SetValue((gi * columns + i) * 8 + j, workLocal.GetValue(lineOffset[bidx]));
                            }
                        }
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int gi = bidx - chunkStart;
                            DataCopy(W[bidx * WStride + blockDim * 8 * i + blockIdx * 8 + (blockIdx % 2) * 1024],
                                     hvW[(gi * columns + i) * 8], 8);
                        }
                    }
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);
                    }

                }

                if (!rOnlyLast) {
                // ============ Phase 4b: T 初始化（逐矩阵，标量为主）============
                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                    const int gi = bidx - chunkStart;
                    LocalTensor<float> Tg = T_local[gi * TStride];
                    LocalTensor<float> wg = gi < localW
                        ? householder_v[wOffset + gi * TRowStride]
                        : workLocal[chunkSize + (gi - localW) * TRowStride];
                    Duplicate<float>(Tg, 0, blockDim * columns * columns);
                    Duplicate<float>(wg, 0, TRowStride);
                    // 设置为负，从而算出 -T；wg 存储“分散”的当前 T 的一行
                    for (int i = 0; i != columns; i++) {
                        float ti = tauLocal.GetValue(gi * 8 + i);
                        Tg.SetValue(blockDim * columns * i + i + blockIdx * columns, -ti);
                        wg.SetValue((blockDim * i * 8) + blockIdx * 8 + i, -ti);
                        for (int j = i + 1; j != columns; j++) {
                            Mul(tmp8, wg[blockDim * i * 8 + blockIdx * 8], hvW[(gi * columns + j) * 8], 8);
                            ReduceSum(tmp8, tmp8, tmp8, 8);
                            float tv = -tauLocal.GetValue(gi * 8 + j) * tmp8.GetValue(0);
                            Tg.SetValue(blockDim * columns * i + j + blockIdx * columns, tv);
                            wg.SetValue(blockDim * i * 8 + blockIdx * 8 + j, tv);
                        }
                    }
                }
                Duplicate<float>(hvW, 0.0f, scratchG * columns * 8);

                // ========== Phase 4c: W 交换 + T 累积（barrier 每 k 整批一次）==========
                for (int k = blockIdx + 1; k != blockDim; k++) {
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int gi = bidx - chunkStart;
                        const int curM = implicitIdentity ? align_to(m[bidx]-n[bidx]+(blockIdx+1)*columns,64) : m[bidx]-offsetM;
                        const bool pairLoad = (512 + columns * curM <= chunkSize);
                        const int offsetY = flag * panelYSize + yOff[bidx];
                        if (pairLoad) {
                            DataCopyExtParams cpPair{static_cast<uint16_t>(columns),
                                static_cast<uint32_t>(curM * 4),
                                static_cast<uint32_t>((m[bidx] - curM) * 4), 0, 0};
                            DataCopyPadExtParams<float> noPadPair{false, 0, 0, 0};
                            DataCopyPad(b[512], Y[offsetY + m[bidx] * k * columns],
                                        cpPair, noPadPair);
                            SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                            WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                        }
                        for (int i = 0; i != columns; i++) {
                            if (!pairLoad) {
                                DataCopy(b, Y[offsetY + m[bidx] * k * columns + m[bidx] * i], curM);
                                SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                                WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                            }
                            const int vOff = pairLoad ? 512 + i * curM : 0;
                            for (int j = 0; j != columns; j++) {
                                const int off = j * curM;
                                if constexpr (implicitIdentity) {
                                    const int prefix=align_to(m[bidx]-n[bidx]+blockIdx*columns+j+1,64);
                                    Mul(workLocal[off],a[kSpan*j+lineOffset[bidx]],b[vOff],prefix);
                                    ReduceSum(workLocal[off],workLocal[off],workLocal[off],prefix);
                                } else {
                                    Mul(workLocal[off], a[kSpan * j + lineOffset[bidx]], b[vOff], curM);
                                    ReduceSum(workLocal[off], workLocal[off], workLocal[off], curM);
                                }
                            }
                            // 【批量归约】columns 个点积已经全部算完，再一次性读回（原来每个
                            // j 一次 GetValue，锁步 columns 次 → 1 次）
                            for (int j = 0; j != columns; j++) {
                                // 写回中间结果 w（只能分开写，连续地址写冲突严重）
                                hvW.SetValue((gi * columns + i) * 8 + j, workLocal.GetValue(j * curM));
                            }
                            // 【修正4】b 下一步会被覆盖，先等 V 读完，否则 MTE2 与 V 竞争
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            DataCopy(W[bidx * WStride + blockDim * 8 * i + blockIdx * 8 + (k % 2) * 1024],
                                     hvW[(gi * columns + i) * 8], 8);
                        }
                    }
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);

                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        DataCopyExtParams cpTau2{1, static_cast<uint32_t>(columns * 4), 0, 0, 0};
                        DataCopyPadExtParams<float> ppTau2{false, 0, 0, 0};
                        DataCopyPad(tauUb[(bidx - chunkStart) * 8], tau[tauOff[bidx] + k * columns + offsetM],
                                    cpTau2, ppTau2);
                    }
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int gi = bidx - chunkStart;
                        LocalTensor<float> Tg = T_local[gi * TStride];
                        LocalTensor<float> wg = gi < localW
                        ? householder_v[wOffset + gi * TRowStride]
                        : workLocal[chunkSize + (gi - localW) * TRowStride];
                        const int wCount = align_to(k * 8 + 8, 64);
                        DataCopyExtParams cpWPair{static_cast<uint16_t>(columns),
                            static_cast<uint32_t>(wCount * 4),
                            static_cast<uint32_t>((blockDim * 8 - wCount) * 4), 0, 0};
                        DataCopyPadExtParams<float> noPadW{false, 0, 0, 0};
                        DataCopyPad(b, W[bidx * WStride + (k % 2) * 1024], cpWPair, noPadW);
                        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                        for (int i = 0; i != columns; i++) {
                            // Preserve the sequential i dependency through wg.
                            // （nT = k*8+8 <= 256，所以每个 j 占 workLocal 的 256 float slot）
                            const int nT = k * 8 + 8;
                            for (int j = 0; j != columns; j++) {
                                const int off = j * 256;
                                Mul(workLocal[off], b[i * wCount], wg[blockDim * 8 * j], nT);
                                ReduceSum(workLocal[off], workLocal[off], workLocal[off], nT);
                            }
                            const float tauv = tauUb.GetValue((bidx - chunkStart) * 8 + i);
                            for (int j = 0; j != columns; j++) {
                                float tv = -tauv * workLocal.GetValue(j * 256);
                                Tg.SetValue(blockDim * columns * j + i + k * columns, tv);
                                wg.SetValue(blockDim * 8 * j + k * 8 + i, tv);
                            }
                            // 【修正4】(第二处) 同上，b 下一轮会被覆盖
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                        }
                    }
                }

                } else {
                    // Every one of the 40 AIVs participates in exactly 33
                    // barriers/chunk: 32 ordered reflector publications plus
                    // the final R write barrier. Idle AIVs mirror this count.
                    for (int k = blockIdx + 1; k < blockDim; ++k) {
                        CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                        CrossCoreWaitFlag(0x0);
                    }
                }

                // R column belongs to this AIV. Y/T preserve the reflectors;
                // APad is never read again for a completed column.
                if constexpr (!implicitIdentity) {
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int gi = bidx - chunkStart;
                        // Only the aligned short square is read by R extraction.
                        // The eliminated long suffix is dead; Y owns reflectors.
                        const int span = min(m[bidx], align_to(n[bidx], 128)) - offsetM;
                        for (int i = 0; i < columns; ++i) {
                            const int pivot = blockIdx * columns + i;
                            CopyUbContiguousFloat(b, a[kSpan * i + lineOffset[bidx]], span);
                            const int alignedPivot = (pivot + 8) / 8 * 8;
                            if (span > alignedPivot) Duplicate(b[alignedPivot], 0.0f, span - alignedPivot);
                            for (int z = pivot + 1; z < min(span, alignedPivot); ++z) PutPivot(b,z,0.0f);
                            PutPivot(b, pivot, rDiagonal[gi * columns + i]);
                            SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                            WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                            DataCopy(APad[baseOf[bidx] + m[bidx] * (offsetM + pivot) + offsetM], b, span);
                            SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                            WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                        }
                    }
                }
                // ============ Phase 5: T 写回（逐矩阵）============
                if (!rOnlyLast) for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                    const int gi = bidx - chunkStart;
                    DataCopy(T[columns * columns * blockDim * blockIdx + flag * panelTSize + bidx * 256 * 128],
                             T_local[gi * TStride], blockDim * columns * columns);
                }
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
            }

            tQueueDst.FreeTensor<float>(T_local);
            aQueueOut.FreeTensor<float>(householder_v);
            bQueueIn.FreeTensor<float>(b);
            aQueueIn.FreeTensor<float>(a);
            // 等待下一个列块更新完毕
        }

        template<bool implicitIdentity, int columns>
        __aicore__ inline void ComputeBatchLarge(int blockDim, int blockIdx, int offsetM, int flag,
                                            int *planS, int *planE, int nPlan, bool rOnlyLast)
        {
            const int kSpan      = columns == 1 ? 2 * chunkSize : chunkSize;
            const int WStride    = 2048;                            // ★ W 中每矩阵占用（host 需 batch*WStride）
            const int TStride    = blockDim * columns * columns;     // 每矩阵 T_local 步长
            const int TRowStride = blockDim * columns * 8;           // 每矩阵“分散 T 行”步长

            LocalTensor<float> workLocal = workQueue.Get<float>();
            LocalTensor<float> a = aQueueIn.AllocTensor<float>();
            LocalTensor<float> b = bQueueIn.AllocTensor<float>();
            LocalTensor<float> householder_v = aQueueOut.AllocTensor<float>();
            LocalTensor<float> T_local = tQueueDst.AllocTensor<float>();

            int32_t eventIDVToMTE2 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE2));
            int32_t eventIDMTE2ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
            int32_t eventIDMTE3ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_V));
            int32_t eventIDVToMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));

            int lineOffset[kSdcGroupMax];
            // 【修正1】原为 int tau_k[kSdcGroupMax]：tau 一般 < 1，赋值时被截断成 0，
            //         Phase2 的 Axpy 全部退化成“乘 0”，前序反射子根本没作用到本核列上。
            float tau_k[kSdcGroupMax];
            float wdot[8];        // Phase 2 批量归约：columns 个点积结果（columns <= 8）
            // The group array covers every node; UB capacity limits each chunk.
            int degFlag[kSdcGroupMax];


            // APad 中各矩阵基址（等价于原 ComputeAll 里 batchOffset 的累加，含自身 size）
            int baseOf[kSdcGroupMax];
            baseOf[0] = size[0];
            for (int t = 1; t < batch; ++t) {
                baseOf[t] = baseOf[t - 1] + size[t];
            }
            // ================= 切批：每批完整跑一遍所有 phase =================
            for (int pc = 0; pc < nPlan; ++pc) {
                const int chunkStart = planS[pc];
                const int chunkEnd   = planE[pc];
                const int Gnum       = chunkEnd - chunkStart;
                if (Gnum <= 0) { continue; }

                // T and tau share T_local. Extra wg rows use workLocal's
                // tail only when BuildPlan guarantees all dot products fit
                // below chunkSize, so no concurrent data overlaps.
                const int scratchG = Gnum > kMaxG ? Gnum : kMaxG;
                const int scBase = TStride * scratchG;
                LocalTensor<float> tauLocal = T_local[scBase];
                LocalTensor<float> tauUb = T_local[scBase + 8 * scratchG];
                LocalTensor<float> hvW = householder_v;
                const int wOffset = 8 * scratchG * columns;
                const int slots = (chunkSize - wOffset - 8) / TRowStride;
                const int localW = Gnum < slots ? Gnum : slots;
                LocalTensor<float> tmp8 = householder_v[wOffset + localW * TRowStride];

                // 批内打包偏移（对应草稿里的 lineOffset / totallen / shapeNum）
                int totallen = 0;
                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                    lineOffset[bidx] = totallen;
                    totallen += m[bidx] - offsetM;
                }
                for (int gi = 0; gi < Gnum; ++gi) {
                    degFlag[gi] = 0;
                    Duplicate<float>(tauLocal[gi * 8], 0.0f, 8);
                }
                if (!rOnlyLast) Duplicate<float>(hvW, 0.0f, scratchG * columns * 8);

                if constexpr (implicitIdentity) {

                    // At panel p, logical rows [p, M+p) are materialized (length M).
                    // Each column loads only this prefix. Reflector r activates one
                    // bottom pivot at UB index M+r. At most 64 alignment/panel zeros
                    // are initialized; the remaining identity suffix stays implicit.
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int topM = m[bidx] - n[bidx];
                        for (int j = 0; j < columns; ++j) {
                            DataCopyParams cp{1, static_cast<uint16_t>(topM * 4), 0, 0};
                            DataCopyPadParams pp{true, 0, 0, 0};
                            DataCopyPad(a[kSpan*j + lineOffset[bidx]],
                                APad[baseOf[bidx] + m[bidx]*(offsetM + blockIdx*columns+j) + offsetM], cp, pp);
                        }
                    }
                    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);

                    for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                        const int lo=lineOffset[bidx],topM=m[bidx]-n[bidx];
                        const int pad=align_to(topM+(blockIdx+1)*columns,64)-topM;
                        for(int j=0;j<columns;++j) Duplicate(a[kSpan*j+lo+topM],0.0f,pad);
                    }
                    for (int k = 0; k < blockIdx; ++k) {
                        CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                        CrossCoreWaitFlag(0x0);
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int gi = bidx-chunkStart, lo = lineOffset[bidx];
                            const int topM = m[bidx]-n[bidx];
                            const int yLen = align_to(topM+(k+1)*columns,64);
                            const int ybase = flag*panelYSize+yOff[bidx]+m[bidx]*k*columns;
                            const bool pairLoad = QdwhReflectorBatchColumns(yLen, columns) == columns;
                            DataCopyExtParams cpY{static_cast<uint16_t>(pairLoad ? columns : 1),
                                static_cast<uint32_t>(yLen*4),
                                static_cast<uint32_t>((m[bidx]-yLen)*4),0,0};
                            DataCopyPadExtParams<float> noPad{false,0,0,0};
                            DataCopyPad(b,Y[ybase],cpY,noPad);
                            DataCopyExtParams cpTau{1,static_cast<uint32_t>(columns*4),0,0,0};
                            DataCopyPad(tauUb[gi*8],tau[tauOff[bidx]+offsetM+k*columns],cpTau,noPad);
                            SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                            WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                            for (int i=0;i<columns;++i) {
                                if (!pairLoad && i > 0) {
                                    DataCopyPad(b,Y[ybase+m[bidx]*i],cpY,noPad);
                                    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                                    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                                }
                                const int activeM=align_to(topM+k*columns+i+1,64);
                                const int vOff = pairLoad ? i*yLen : 0;
                                const bool separateDots = (columns-1)*(m[bidx]-offsetM)+activeM > kUbWorkFloats;
                                for (int j=0;j<columns;++j) {
                                    const int woff=separateDots ? 0 : j*(m[bidx]-offsetM);
                                    Mul(workLocal[woff],a[kSpan*j+lo],b[vOff],activeM);
                                    ReduceSum(workLocal[woff],workLocal[woff],workLocal[woff],activeM);
                                    if (separateDots) wdot[j]=workLocal.GetValue(woff);
                                }
                                const float ti=tauUb.GetValue(gi*8+i);
                                if (!separateDots)
                                    for (int j=0;j<columns;++j) wdot[j]=workLocal.GetValue(j*(m[bidx]-offsetM));
                                for (int j=0;j<columns;++j) {
                                    const float scale=-ti*wdot[j];
                                    Axpy(a[kSpan*j+lo],b[vOff],scale,activeM);
                                }
                                if (!pairLoad) {
                                    SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
                                    WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
                                }
                            }
                            SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
                            WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
                        }
                    }

                    for (int i=0;i<columns;++i) {
                        const int r=blockIdx*columns+i;
                        for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                            const int gi=bidx-chunkStart,lo=lineOffset[bidx];
                            const int activeM=m[bidx]-n[bidx]+r;
                            PutPivot(a[kSpan*i+lo],activeM,1.0f);
                            Mul(workLocal[lo],a[kSpan*i+lo],a[kSpan*i+lo],align_to(activeM+1,64));
                            if(r>0) Duplicate(workLocal[lo],0.0f,r);
                            // Inject +1 before reduction, at its original logical index.
                            ReduceSum(workLocal[lo],workLocal[lo],workLocal[lo],align_to(activeM+1,64));
                            const float x0=a.GetValue(kSpan*i+lo+r);
                            const float norm2=workLocal.GetValue(lo);
                            if(norm2 <= 1.1754943508222875e-38f || norm2==x0*x0) {

                                PutPivot(tauLocal,gi*8+i,0.0f);
                                degFlag[gi]=1;
                            } else {
                                degFlag[gi]=0;
                                const float nx=sqrt(norm2),al=x0<0?-nx:nx;

                                PutPivot(a[kSpan*i+lo],r,x0+al);
                                PutPivot(tauLocal,gi*8+i,1.0f/(norm2+x0*al));
                            }
                            // Include the zero tail read by aligned AIV dot products.
                            const int panelSpan=QdwhPanelStorageSpan(m[bidx], n[bidx], offsetM,
                                                                    blockDim * columns);
                            CopyUbContiguousFloat(b[lo],a[kSpan*i+lo],align_to(activeM+1,64));
                            if(panelSpan>align_to(activeM+1,64)) Duplicate(b[lo+align_to(activeM+1,64)],0.0f,panelSpan-align_to(activeM+1,64));
                            if(r>0) Duplicate(b[lo],0.0f,r);
                            if(degFlag[gi]) Duplicate(b[lo],0.0f,align_to(activeM+1,64));
                        }
                        SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                        WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                        for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                            DataCopy(Y[flag*panelYSize+yOff[bidx]+m[bidx]*r],b[lineOffset[bidx]],
                                     QdwhPanelStorageSpan(m[bidx], n[bidx], offsetM,
                                                         blockDim * columns));
                        }
                        SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                        WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                        for (int j=i+1;j<columns;++j) {
                            for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                                const int gi=bidx-chunkStart,lo=lineOffset[bidx];
                                const int activeM=m[bidx]-n[bidx]+r;
                                Mul(workLocal[lo],a[kSpan*j+lo],b[lo],align_to(activeM+1,64));
                                if(r>0) Duplicate(workLocal[lo],0.0f,r);
                                ReduceSum(workLocal[lo],workLocal[lo],workLocal[lo],align_to(activeM+1,64));
                                const float scale=-tauLocal.GetValue(gi*8+i)*workLocal.GetValue(lo);
                                if(!degFlag[gi]) Axpy(a[kSpan*j+lo],b[lo],scale,align_to(activeM+1,64));
                            }
                        }
                    }
                    SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                    WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                    for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                        DataCopyParams cpTau{1,static_cast<uint16_t>(columns*4),0,0};
                        DataCopyPad(tau[tauOff[bidx]+blockIdx*columns+offsetM],
                                    tauLocal[(bidx-chunkStart)*8],cpTau);
                    }
                    CrossCoreSetFlag<0x0,PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);

                    for (int i=columns-1;i>=0;--i) {
                        for (int j=i-1;j>=0;--j) {
                            for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                                const int gi=bidx-chunkStart,lo=lineOffset[bidx];
                                const int activeM=m[bidx]-n[bidx]+blockIdx*columns+j;
                                Mul(workLocal[lo],a[kSpan*i+lo],a[kSpan*j+lo],align_to(activeM+1,64));
                                if(blockIdx*columns+i>0) Duplicate(workLocal[lo],0.0f,blockIdx*columns+i);
                                ReduceSum(workLocal[lo],workLocal[lo],workLocal[lo],align_to(activeM+1,64));
                                hvW.SetValue((gi*columns+i)*8+j,workLocal.GetValue(lo));
                            }
                        }
                        for (int bidx=chunkStart;bidx<chunkEnd;++bidx) {
                            const int gi=bidx-chunkStart;
                            DataCopy(W[bidx*WStride+blockDim*8*i+blockIdx*8+(blockIdx%2)*1024],
                                     hvW[(gi*columns+i)*8],8);
                        }
                    }
                    CrossCoreSetFlag<0x0,PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);
                } else {
                    // ==================== Phase 1: 载入整批 ====================
                    // 每矩阵每列各一次 DataCopyPad（blockCount=1，绕开 DataCopyPad 的
                    // dstStride 在新旧 CANN 版本里单位不一致的问题）
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int curM = m[bidx] - offsetM;
                        const int gPad = m[bidx];
                        for (int j = 0; j < columns; ++j) {
                            DataCopyParams cp{1, static_cast<uint16_t>(curM * sizeof(float)), 0, 0};
                            DataCopyPadParams pp{true, 0, 0, 0};
                            DataCopyPad(a[kSpan * j + lineOffset[bidx]],
                                        APad[baseOf[bidx] + gPad * offsetM + offsetM +
                                             gPad * (blockIdx * columns + j)], cp, pp);
                        }
                    }
                    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

                    // ========== Phase 2: 应用前序核的 Householder（批量 Mul）==========
                    for (int k = 0; k != blockIdx; k++) {
                        CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                        CrossCoreWaitFlag(0x0);
                        if (Gnum == 1) {
                            // ---- 单矩阵（本项目的情形）：一个 k 的 columns 列用一次多行 copy ----
                            const int curM1 = implicitIdentity
                                ? QdwhPanelActiveSpan(m[chunkStart], n[chunkStart], offsetM,
                                                      blockDim * columns)
                                : m[chunkStart] - offsetM;
                            const int gPad1 = m[chunkStart];
                            const int offsetY1 = flag * panelYSize + yOff[chunkStart];
                            DataCopyPadExtParams<float> noPad2{false, 0, 0, 0};
                            DataCopyExtParams cpY{static_cast<uint16_t>(columns),
                                                  static_cast<uint32_t>(curM1 * 4),
                                                  static_cast<uint32_t>((gPad1 - curM1) * 4),
                                                  0, 0};
                            const bool pairLoad = QdwhReflectorBatchColumns(curM1, columns) == columns;
                            if (!pairLoad) cpY.blockCount = 1;
                            DataCopyPad(b, Y[offsetY1 + gPad1 * k * columns], cpY, noPad2);
                            // tau 也走 MTE2（同一批）
                            DataCopyExtParams cpTau1{1, static_cast<uint32_t>(columns * 4), 0, 0, 0};
                            DataCopyPad(tauUb, tau[tauOff[chunkStart] + k * columns + offsetM], cpTau1, noPad2);
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                            for (int i = 0; i != columns; i++) {
                                if (!pairLoad && i > 0) {
                                    DataCopyPad(b, Y[offsetY1 + gPad1 * (k * columns + i)], cpY, noPad2);
                                    SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                                    WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                                }
                                const int vOff = pairLoad ? i * curM1 : 0;
                                const bool separateDots = columns * curM1 > kUbWorkFloats;
                                tau_k[chunkStart] = tauUb.GetValue(i);
                                // 【批量归约】同一个 Householder 向量 i 对 columns 列的点积
                                // 先把 Mul+ReduceSum 全部发出去（每个 j 占一个 workLocal slot），
                                // 再一次性读回标量，最后统一 Axpy —— 原来每个 (i,j) 都要一次
                                // GetValue 等向量流水（锁步），columns² 次 → columns 次。
                                // 注意不能跨 i 批：i 的 Axpy 会改 a，i+1 的点积必须用更新后的 a。
                                for (int j = 0; j != columns; j++) {
                                    const int off = separateDots ? 0 : j * curM1;
                                    Mul(workLocal[off], a[kSpan * j], b[vOff], curM1);
                                    ReduceSum(workLocal[off], workLocal[off], workLocal[off], curM1);
                                    if (separateDots) wdot[j] = workLocal.GetValue(off);
                                }
                                for (int j = 0; j != columns; j++) {
                                    if (!separateDots) wdot[j] = workLocal.GetValue(j * curM1);
                                }
                                for (int j = 0; j != columns; j++) {
                                    Axpy(a[kSpan * j], b[vOff],
                                         -tau_k[chunkStart] * wdot[j], curM1);
                                }
                                if (!pairLoad) {
                                    SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
                                    WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
                                }
                            }
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                    } else {
                        // tau: 每 (k, 矩阵) 一次 MTE2（columns 个 float），替代 per-i scalar 读
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            DataCopyExtParams cpTau{1, static_cast<uint32_t>(columns * 4), 0, 0, 0};
                            DataCopyPadExtParams<float> ppTau{false, 0, 0, 0};
                            DataCopyPad(tauUb[(bidx - chunkStart) * 8], tau[tauOff[bidx] + k * columns + offsetM],
                                        cpTau, ppTau);
                        }
                        for (int i = 0; i != columns; i++) {
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int curM = m[bidx] - offsetM;
                                const int gPad = m[bidx];
                                int offsetY = flag * panelYSize + yOff[bidx];
                                DataCopy(b[lineOffset[bidx]], Y[offsetY + gPad * k * columns + gPad * i], curM);
                            }
                            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                tau_k[bidx] = tauUb.GetValue((bidx - chunkStart) * 8 + i);
                            }
                            for (int j = 0; j != columns; j++) {
                                Mul(workLocal, a[kSpan * j], b, totallen);       // 批量
                                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                    const int curM = m[bidx] - offsetM;
                                    const int lo = lineOffset[bidx];
                                    ReduceSum(workLocal[lo], workLocal[lo], workLocal[lo], curM);
                                    Axpy(a[kSpan * j + lo], b[lo],
                                         -tau_k[bidx] * workLocal.GetValue(lo), curM);
                                }
                            }
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                        }
                        }
                    }

                    // ====== Phase 3: Householder 形成 + 本核两列互相更新（批量 Mul）======
                    for (int i = 0; i != columns; i++) {
                        const int m0 = blockIdx * columns + i;

                        // --- 列范数平方：批量 Mul + 逐矩阵分段规约 ---
                        Mul(workLocal, a[kSpan * i], a[kSpan * i], totallen);
                        if (m0 > 0) {
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                Duplicate<float>(workLocal[lineOffset[bidx]], 0, m0);
                            }
                        }
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int curM = m[bidx] - offsetM;
                            ReduceSum(workLocal[lineOffset[bidx]], workLocal[lineOffset[bidx]],
                                      workLocal[lineOffset[bidx]], curM);
                        }

                        // --- 逐矩阵标量处理（sqrt / tau），与原实现逐条对应 ---
                        // v0（= x0 + alpha，Householder 向量的首元）只用在那两处已删除的
                        // 死代码里（tau*v0^2 与 APad 归一化），所以整块 v0 缓冲也一起去掉。
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int gi = bidx - chunkStart;
                            const int lo = lineOffset[bidx];
                            float x0 = a.GetValue(kSpan * i + lo + m0);
                            rDiagonal[gi * columns + i] = x0;
                            float norm_2 = workLocal.GetValue(lo);
                            // Subnormal squared residuals can overflow the unnormalized
                            // Householder reciprocal. Their norm is below 1.1e-19
                            // after maxabs scaling, so treat them as zero in FP32.
                            if (norm_2 <= 1.1754943508222875e-38f || norm_2 == x0 * x0) {

                                PutPivot(tauLocal,gi*8+i,0.0f);
                                degFlag[gi] = 1;
                        } else {
                                degFlag[gi] = 0; // The flag belongs to this column.
                                float norm_x = sqrt(norm_2);
                                float al = x0 < 0 ? -norm_x : norm_x;
                                rDiagonal[gi * columns + i] = -al;

                                PutPivot(a[kSpan * i + lo],m0,x0+al);
                                PutPivot(tauLocal,gi*8+i,1.0f / (norm_2 + x0 * al));
                            }
                        }

                        // The last reflector has no consumer on an R-only panel.
                        if (rOnlyLast && blockIdx + 1 == blockDim && i + 1 == columns) continue;
                        // --- hv：复用 b，= a 本列，前 m0 个清 0；退化矩阵整段清 0 ---
                        CopyUbContiguousFloat(b, a[kSpan * i], totallen);
                        if (m0 > 0) {
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                Duplicate<float>(b[lineOffset[bidx]], 0, m0);
                            }
                        }
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int gi = bidx - chunkStart;
                            if (degFlag[gi]) {
                                Duplicate<float>(b[lineOffset[bidx]], 0, m[bidx] - offsetM);
                            }
                        }
                        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                        if (!rOnlyLast || blockIdx + 1 < blockDim) for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int curM = m[bidx] - offsetM;
                            int offsetY = flag * panelYSize + yOff[bidx];
                            DataCopy(Y[offsetY + m[bidx] * (blockIdx * columns + i)],
                                     b[lineOffset[bidx]], curM);
                        }
                        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);
                        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(eventIDMTE3ToV);

                        // --- 用本列更新后面的列：a_j -= tau * <a_j, hv> * hv ---
                        for (int j = i + 1; j != columns; j++) {
                            Mul(workLocal, a[kSpan * j], b, totallen);
                            if (m0 > 0) {
                                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                    Duplicate<float>(workLocal[lineOffset[bidx]], 0, m0);
                                }
                            }
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int curM = m[bidx] - offsetM;
                                ReduceSum(workLocal[lineOffset[bidx]], workLocal[lineOffset[bidx]],
                                          workLocal[lineOffset[bidx]], curM);
                            }
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int gi = bidx - chunkStart;
                                if (degFlag[gi]) { continue; }           // tau=0，等价于跳过
                                const int curM = m[bidx] - offsetM;
                                const int lo = lineOffset[bidx];
                                Axpy(a[kSpan * j + lo], b[lo],
                                     -tauLocal.GetValue(gi * 8 + i) * workLocal.GetValue(lo), curM);
                            }
                        }
                    }
                    // Partial DMA stores avoid scalar cache-line writeback collisions
                    // between AIVs owning adjacent tau values.
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                    if (!rOnlyLast || blockIdx + 1 < blockDim) for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int gi = bidx - chunkStart;
                        DataCopyParams cpTauOut{1, static_cast<uint16_t>(columns * sizeof(float)), 0, 0};
                        DataCopyPad(tau[tauOff[bidx] + blockIdx * columns + offsetM],
                                    tauLocal[gi * 8], cpTauOut);
                    }

                    // 等待本核 v 向量拷贝过去
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);

                    if (!rOnlyLast) {
                    // ========== Phase 4a: 本核 w_ij 计算 + 写 W（批量 Mul）==========
                    for (int i = columns - 1; i >= 0; i--) {
                        for (int j = i - 1; j >= 0; j--) {
                            Mul(workLocal, a[kSpan * i], a[kSpan * j], totallen);
                            if (blockIdx * columns + i > 0) {
                                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                    Duplicate<float>(workLocal[lineOffset[bidx]], 0, blockIdx * columns + i);
                                }
                            }
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int curM = m[bidx] - offsetM;
                                ReduceSum(workLocal[lineOffset[bidx]], workLocal[lineOffset[bidx]],
                                          workLocal[lineOffset[bidx]], curM);
                            }
                            for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                                const int gi = bidx - chunkStart;
                                hvW.SetValue((gi * columns + i) * 8 + j, workLocal.GetValue(lineOffset[bidx]));
                            }
                        }
                        for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                            const int gi = bidx - chunkStart;
                            DataCopy(W[bidx * WStride + blockDim * 8 * i + blockIdx * 8 + (blockIdx % 2) * 1024],
                                     hvW[(gi * columns + i) * 8], 8);
                        }
                    }
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);

                    }
                }

                if (!rOnlyLast) {
                // ============ Phase 4b: T 初始化（逐矩阵，标量为主）============
                for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                    const int gi = bidx - chunkStart;
                    LocalTensor<float> Tg = T_local[gi * TStride];
                    LocalTensor<float> wg = gi < localW
                        ? householder_v[wOffset + gi * TRowStride]
                        : workLocal[chunkSize + (gi - localW) * TRowStride];
                    Duplicate<float>(Tg, 0, blockDim * columns * columns);
                    Duplicate<float>(wg, 0, TRowStride);
                    // 设置为负，从而算出 -T；wg 存储“分散”的当前 T 的一行
                    for (int i = 0; i != columns; i++) {
                        float ti = tauLocal.GetValue(gi * 8 + i);
                        Tg.SetValue(blockDim * columns * i + i + blockIdx * columns, -ti);
                        wg.SetValue((blockDim * i * 8) + blockIdx * 8 + i, -ti);
                        for (int j = i + 1; j != columns; j++) {
                            Mul(tmp8, wg[blockDim * i * 8 + blockIdx * 8], hvW[(gi * columns + j) * 8], 8);
                            ReduceSum(tmp8, tmp8, tmp8, 8);
                            float tv = -tauLocal.GetValue(gi * 8 + j) * tmp8.GetValue(0);
                            Tg.SetValue(blockDim * columns * i + j + blockIdx * columns, tv);
                            wg.SetValue(blockDim * i * 8 + blockIdx * 8 + j, tv);
                        }
                    }
                }
                Duplicate<float>(hvW, 0.0f, scratchG * columns * 8);

                // ========== Phase 4c: W 交换 + T 累积（barrier 每 k 整批一次）==========
                for (int k = blockIdx + 1; k != blockDim; k++) {
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int gi = bidx - chunkStart;
                        const int curM = implicitIdentity ? align_to(m[bidx]-n[bidx]+(blockIdx+1)*columns,64) : m[bidx]-offsetM;
                        const bool pairLoad = (512 + columns * curM <= chunkSize);
                        const int offsetY = flag * panelYSize + yOff[bidx];
                        if (pairLoad) {
                            DataCopyExtParams cpPair{static_cast<uint16_t>(columns),
                                static_cast<uint32_t>(curM * 4),
                                static_cast<uint32_t>((m[bidx] - curM) * 4), 0, 0};
                            DataCopyPadExtParams<float> noPadPair{false, 0, 0, 0};
                            DataCopyPad(b[512], Y[offsetY + m[bidx] * k * columns],
                                        cpPair, noPadPair);
                            SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                            WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                        }
                        for (int i = 0; i != columns; i++) {
                            if (!pairLoad) {
                                DataCopy(b, Y[offsetY + m[bidx] * k * columns + m[bidx] * i], curM);
                                SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                                WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                            }
                            const int vOff = pairLoad ? 512 + i * curM : 0;
                            const bool separateDots = columns * curM > kUbWorkFloats;
                            for (int j = 0; j != columns; j++) {
                                const int off = separateDots ? 0 : j * curM;
                                if constexpr (implicitIdentity) {
                                    const int prefix=align_to(m[bidx]-n[bidx]+blockIdx*columns+j+1,64);
                                    Mul(workLocal[off],a[kSpan*j+lineOffset[bidx]],b[vOff],prefix);
                                    ReduceSum(workLocal[off],workLocal[off],workLocal[off],prefix);
                                } else {
                                    Mul(workLocal[off], a[kSpan * j + lineOffset[bidx]], b[vOff], curM);
                                    ReduceSum(workLocal[off], workLocal[off], workLocal[off], curM);
                                }
                                if (separateDots) wdot[j] = workLocal.GetValue(off);
                            }
                            // 【批量归约】columns 个点积已经全部算完，再一次性读回（原来每个
                            // j 一次 GetValue，锁步 columns 次 → 1 次）
                            for (int j = 0; j != columns; j++) {
                                // 写回中间结果 w（只能分开写，连续地址写冲突严重）
                                hvW.SetValue((gi * columns + i) * 8 + j,
                                    separateDots ? wdot[j] : workLocal.GetValue(j * curM));
                            }
                            // 【修正4】b 下一步会被覆盖，先等 V 读完，否则 MTE2 与 V 竞争
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            DataCopy(W[bidx * WStride + blockDim * 8 * i + blockIdx * 8 + (k % 2) * 1024],
                                     hvW[(gi * columns + i) * 8], 8);
                        }
                    }
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                    CrossCoreWaitFlag(0x0);

                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        DataCopyExtParams cpTau2{1, static_cast<uint32_t>(columns * 4), 0, 0, 0};
                        DataCopyPadExtParams<float> ppTau2{false, 0, 0, 0};
                        DataCopyPad(tauUb[(bidx - chunkStart) * 8], tau[tauOff[bidx] + k * columns + offsetM],
                                    cpTau2, ppTau2);
                    }
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int gi = bidx - chunkStart;
                        LocalTensor<float> Tg = T_local[gi * TStride];
                        LocalTensor<float> wg = gi < localW
                        ? householder_v[wOffset + gi * TRowStride]
                        : workLocal[chunkSize + (gi - localW) * TRowStride];
                        const int wCount = align_to(k * 8 + 8, 64);
                        DataCopyExtParams cpWPair{static_cast<uint16_t>(columns),
                            static_cast<uint32_t>(wCount * 4),
                            static_cast<uint32_t>((blockDim * 8 - wCount) * 4), 0, 0};
                        DataCopyPadExtParams<float> noPadW{false, 0, 0, 0};
                        DataCopyPad(b, W[bidx * WStride + (k % 2) * 1024], cpWPair, noPadW);
                        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
                        for (int i = 0; i != columns; i++) {
                            // Preserve the sequential i dependency through wg.
                            // （nT = k*8+8 <= 256，所以每个 j 占 workLocal 的 256 float slot）
                            const int nT = k * 8 + 8;
                            for (int j = 0; j != columns; j++) {
                                const int off = j * 256;
                                Mul(workLocal[off], b[i * wCount], wg[blockDim * 8 * j], nT);
                                ReduceSum(workLocal[off], workLocal[off], workLocal[off], nT);
                            }
                            const float tauv = tauUb.GetValue((bidx - chunkStart) * 8 + i);
                            for (int j = 0; j != columns; j++) {
                                float tv = -tauv * workLocal.GetValue(j * 256);
                                Tg.SetValue(blockDim * columns * j + i + k * columns, tv);
                                wg.SetValue(blockDim * 8 * j + k * 8 + i, tv);
                            }
                            // 【修正4】(第二处) 同上，b 下一轮会被覆盖
                            AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                            AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventIDVToMTE2);
                        }
                    }
                }
                } else {
                    // Match the 32 reflector publications on the short-panel path.
                    for (int k = blockIdx + 1; k < blockDim; ++k) {
                        CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                        CrossCoreWaitFlag(0x0);
                    }
                }

                // R column belongs to this AIV. Y/T preserve the reflectors;
                // APad is never read again for a completed column.
                if constexpr (!implicitIdentity) {
                    for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                        const int gi = bidx - chunkStart;
                        const int span = min(m[bidx], align_to(n[bidx], 128)) - offsetM;
                        for (int i = 0; i < columns; ++i) {
                            const int pivot = blockIdx * columns + i;
                            CopyUbContiguousFloat(b, a[kSpan * i + lineOffset[bidx]], span);
                            const int alignedPivot = (pivot + 8) / 8 * 8;
                            if (span > alignedPivot) Duplicate(b[alignedPivot], 0.0f, span - alignedPivot);
                            for (int z = pivot + 1; z < min(span, alignedPivot); ++z) PutPivot(b,z,0.0f);
                            PutPivot(b, pivot, rDiagonal[gi * columns + i]);
                            SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                            WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
                            DataCopy(APad[baseOf[bidx] + m[bidx] * (offsetM + pivot) + offsetM], b, span);
                            SetFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                            WaitFlag<HardEvent::MTE3_V>(eventIDMTE3ToV);
                        }
                    }
                }
                // ============ Phase 5: T 写回（逐矩阵）============
                if (!rOnlyLast) for (int bidx = chunkStart; bidx < chunkEnd; ++bidx) {
                    const int gi = bidx - chunkStart;
                    DataCopy(T[columns * columns * blockDim * blockIdx + flag * panelTSize + bidx * 256 * 128],
                             T_local[gi * TStride], blockDim * columns * columns);
                }
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
            }

            tQueueDst.FreeTensor<float>(T_local);
            aQueueOut.FreeTensor<float>(householder_v);
            bQueueIn.FreeTensor<float>(b);
            aQueueIn.FreeTensor<float>(a);
            // 等待下一个列块更新完毕
        }
    private:
        int M, N, padM, padN, panelYSize, panelTSize;
        int forcedM = 0, forcedN = 0;
        bool shapesForced = false;
        bool shapesBatch = false;      // SetDimsBatch 已就位（InitShapes 直接返回）
        bool computeQ_ = true, thinQ_ = false;
        const int chunkSize = kQrChunkSize;  // 8192：见 fused_batch_cfg.hpp
        // Historical UB allocation unit. Actual panel occupancy is computed
        // from the sizes of the T, Householder, and work buffers.
        const int kMaxG = kSdcBatchMax;
        TQue<QuePosition::VECIN, 1> aQueueIn;
        TQue<QuePosition::VECIN, 1> bQueueIn;
        TQue<QuePosition::VECOUT, 1> aQueueOut;
        TBuf<QuePosition::VECCALC> workQueue;
        TQue<QuePosition::VECOUT, 1> tQueueDst;

        GlobalTensor<float> APad;
        GlobalTensor<float> tau;
        GlobalTensor<float> T;
        GlobalTensor<float> W;
        GlobalTensor<float> Y;
        GlobalTensor<int32_t> P;
        float rDiagonal[2 * kSdcGroupMax];
        int max_M;
        int maxK;
        int batch;
        int size[kSdcGroupMax], m[kSdcGroupMax], n[kSdcGroupMax];
        int tauOff[kSdcGroupMax], yOff[kSdcGroupMax];
    };
}
