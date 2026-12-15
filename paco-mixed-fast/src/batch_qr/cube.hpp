// QR-only extraction from qdwh_sdc_fused_jacobi, 2026-11-25.
#pragma once
namespace AscendC {
class BatchQrCube {
public:
    __aicore__ inline void Init(GM_ADDR a, GM_ADDR t, GM_ADDR w, GM_ADDR y, GM_ADDR q,
                               int rows, int cols, int count, bool wantQ) {
        A.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(a));
        Tmat.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(t));
        W.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w) + kQdwhWVecTotal + kQdwhWGap);
        Y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        Q.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(q));
        computeQ = wantQ; batch = count; max_M = rows; max_N = cols; maxK = cols;
        panelYSize = 64 * rows * count;
        for (int b=0; b<count; ++b) {
            m[b]=rows; n[b]=cols; size[b]=b ? rows*cols : 0;
            yOff[b]=64*rows*b; qOff[b]=rows*rows*b;
        }
        opmm.Init(&pipe);
    }
            // Physical row-major update: C += (C*Y^T)*(T*Y).
            // Cache is beyond both AIV Y slots and has the same row strides.
            template<bool implicitIdentity = false, int panel = 64>
            __aicore__ inline void BuildQrTy(int qpoff, int pflag)
            {
                int tileBase=0;
                for(int b=0;b<batch;++b) {
                    if(qpoff>=min(m[b],n[b])) continue;
                    const int rows=m[b], curM=implicitIdentity
                        ? QdwhPanelActiveSpan(rows, n[b], qpoff, panel) : rows-qpoff;
                    const int nt=(curM+127)/128;
                    const int first=(blockIdx-tileBase%blockDim+blockDim)%blockDim;
                    opmm.SetMatrix(Tmat[pflag*128*128+b*256*128],
                                   Y[pflag*panelYSize+yOff[b]],
                                   Y[2*panelYSize+yOff[b]],rows,panel);
                    for(int t=first;t<nt;t+=blockDim) {
                        const int rc=t*128, rr=min(128,curM-rc);
                        opmm.Process(0,rc,rc,panel,rr,panel,-1,false,false);
                    }
                    tileBase+=nt;
                }
                CrossCoreSetFlag<0x0,PIPE_FIX>(0x3);
                CrossCoreWaitFlag(0x3);
            }

            // The next-panel projection partitions output rows, never K.
            // A core owns an 8x64 result and retains its ordered sum in L0C.
            template<bool implicitIdentity = false, int panel = 64>
            __aicore__ inline void UpdateNearProjection(int offset,int pflag)
            {
                const int ws=128*max(max_M,max_N);int abase=0,taskBase=0;
                for(int b=0;b<batch;++b) {
                    abase+=size[b];if(m[b]<=offset || n[b]<=offset) continue;
                    const int rows=m[b],rem=n[b]-offset,curM=rows-offset+panel;
                    const int near=(rem%128)?panel:min(128,rem),nt=(near+7)/8;
                    const int first=(blockIdx-taskBase%blockDim+blockDim)%blockDim;
                    opmm.SetMatrix(A[abase+offset*rows+offset-panel],Y[pflag*panelYSize+yOff[b]],W[b*ws],panel,rows);
                    for(int t=first;t<nt;t+=blockDim) {
                        const int c0=t*8;
                        opmm.ProjectLongK<panel>(c0*rows,0,c0*panel,min(8,near-c0),
                                          implicitIdentity?rows-n[b]:curM);
                    }
                    taskBase+=nt;
                }
            }

            // All independent row bands are projected first, then updated.
            // Both passes use identical ownership and disjoint A/Q halves of W.
            // A single local FIX->MTE2 fence publishes every private projection;
            // only completion of the entire panel needs an all-AIC barrier.
            template<bool implicitIdentity = false, int panel = 64>
            __aicore__ inline void UpdateOwnedPanels(int offset,int pflag,bool updateA)
            {
                const int ws=128*max(max_M,max_N),qs=panel*max(max_M,max_N);
                const int ev=static_cast<int>(pipe.FetchEventID(HardEvent::FIX_MTE2));
                for(int stage=0;stage<2;++stage) {
                    int taskBase=0;
                    for(int kind=updateA?0:1;kind<2;++kind) {
                        int abase=0;
                        for(int b=0;b<batch;++b) {
                            abase+=size[b];
                            const int qpoff=offset-panel;
                            if(qpoff>=min(m[b],n[b])) continue;
                            if(kind==0 && (m[b]<=offset || n[b]<=offset)) continue;
                            const int rows=m[b],curM=rows-qpoff;
                            const int rem=max(0,n[b]-offset);
                            const int near=(rem%128)?panel:min(128,rem);
                            const int cols=kind==0?rem-near:(computeQ ? rows : 0);
                            if(cols<=0) continue;
                            // Merge adjacent A-tail stripes under one owner, as
                            // for Q, to use up to 128 output rows per GEMM.
                            const int band=128;
                            const int nt=(cols+band-1)/band;
                            const int first=(blockIdx-taskBase%blockDim+blockDim)%blockDim;
                            // Near GEMM consumers may still be reading W's prefix.
                            // Keep tail projections behind it in the A half;
                            // the final panel barrier protects next-panel reuse.
                            const int wbase=b*ws+(kind==0?near*panel:qs);
                            const int cbase=kind==0?abase+(offset+near)*rows+qpoff:qOff[b]+qpoff;
                            GlobalTensor<float> C=kind==0?A[cbase]:Q[cbase];
                            for(int t=first;t<nt;t+=blockDim) {
                                const int c0=t*band,bn=min(band,cols-c0);
                                if(stage==0) {
                                    opmm.SetMatrix(C[c0*rows],Y[pflag*panelYSize+yOff[b]],
                                                   W[wbase+c0*panel],panel,rows);
                                    const int projectionM=implicitIdentity
                                        ? (kind==0 ? rows-n[b] : QdwhPanelActiveSpan(rows, n[b], qpoff, panel))
                                        : curM;
                                    // Preserve the original K partition and ordered sum.
                                    const int firstK=implicitIdentity
                                        ? min(projectionM,(kind==0 && curM%128)?panel:min(128,curM))
                                        : ((kind==0 && curM%128)?panel:min(128,curM));
                                    opmm.Process(0,0,0,bn,panel,firstK,-1,true,false);
                                    for(int kc=firstK;kc<projectionM;kc+=128) {
                                        opmm.Process(kc,kc,0,bn,panel,min(128,projectionM-kc),-1,true,true);
                                    }
                                } else {
                                    opmm.SetMatrix(W[wbase+c0*panel],Y[2*panelYSize+yOff[b]],
                                                   C[c0*rows],rows,panel);
                                    const int activeM=implicitIdentity
                                        ? (kind==0 ? rows-n[b] : QdwhPanelActiveSpan(rows, n[b], qpoff, panel))
                                        : curM;
                                    for(int rc=0;rc<activeM;rc+=256) {
                                        opmm.Process(0,rc,rc,bn,min(256,activeM-rc),panel,-1,false,true);
                                    }
                                    if(kind==0 && implicitIdentity) {
                                        // These panel bottom rows had logical value zero
                                        // at panel entry. First write must overwrite.
                                        opmm.Process(0,activeM,activeM,bn,panel,panel,-1,false,false);
                                    }
                                }
                            }
                            taskBase+=nt;
                        }
                    }
                    if(stage==0) {
                        SetFlag<HardEvent::FIX_MTE2>(ev);
                        WaitFlag<HardEvent::FIX_MTE2>(ev);
                    }
                }
                // Shared TY and W may be reused by the next panel only after
                // every core has finished reading them and writing A/Q.
                CrossCoreSetFlag<0x0,PIPE_FIX>(0x3);
                CrossCoreWaitFlag(0x3);
            }

            template<bool implicitIdentity = false, int panel = 64>
            __aicore__ inline void UpdateQPanel(int qpoff,int pflag)
            {
                UpdateOwnedPanels<implicitIdentity, panel>(qpoff+panel,pflag,false);
            }

            template<bool implicitIdentity = false, int panel = 64>
#if QDWH_FAST_PANEL_ONLY
            __aicore__ inline void qr_update(int qrFlag = 0x1){
#else
            __aicore__ inline void qr_update_panel(int qrFlag = 0x1){
#endif
                int panelTSize = 128 * 128;
                // W 中每矩阵要容纳 u_cubes*64 行（u_cubes 可远大于 2），
                // 不能只按 128 行预留，否则剩余列更新会写到下一个矩阵的 W。
                const int WStride = 128 * max(max_M, max_N);
                //int panelYSize = 128 * max_M;
                int vector_blockdim, loop, change_loop, M_tail, Cstart, remainingCols,MtoCompute;
                int batchOffset;
                int updateCols;
                int updateCols2,remainingCols2,MtoCompute2, Cstart2;
                int M;
                int stride = 128;

                vector_blockdim = panel;
                int flag = 0;
                int offset = vector_blockdim;

                for(; offset < maxK; offset += vector_blockdim) {
                    CrossCoreWaitFlag(qrFlag);
                    // Near projection and TY have independent outputs. The
                    // completion barrier inside BuildQrTy publishes both.
                    UpdateNearProjection<implicitIdentity, panel>(offset,flag);
                    BuildQrTy<implicitIdentity, panel>(offset-vector_blockdim,flag);

                    // 计算C = C - Y * W
                    int totalTiles = 0;
                    for (int b = 0; b < batch; ++b) {
                        M = m[b];
                        if (M <= offset || n[b] <= offset) {
                            continue;                       // 该 batch 不产生 tile
                        }
                        int MtoComputeB = implicitIdentity ? M - n[b] + vector_blockdim : M - offset + vector_blockdim;
                        totalTiles += (MtoComputeB + 63) / 64;
                    }

                    // ---- 按核号连续均分全局任务流 ----
                    int baseTiles   = totalTiles / blockDim;
                    int remainTiles = totalTiles % blockDim;
                    int myStartTile = blockIdx * baseTiles + min(blockIdx, remainTiles);
                    int myNumTiles  = baseTiles + (blockIdx < remainTiles ? 1 : 0);

                    // ---- Pass 2：只处理落在 [myStartTile, myStartTile + myNumTiles) 内的 tile ----
                    batchOffset = 0;
                    int globalTile = 0;   // 当前 batch 的第一个 tile 在全局任务流中的位置
                    for (int batchIdx = 0; batchIdx < batch; ++batchIdx) {
                        M = m[batchIdx];
                        batchOffset += size[batchIdx];
                        if (M <= offset || n[batchIdx] <= offset) {
                            continue;                       // 与原先一致
                        }

                        Cstart        = offset * M + offset - vector_blockdim + batchOffset;
                        remainingCols = n[batchIdx] - offset;
                        MtoCompute    = implicitIdentity ? M - n[batchIdx] + vector_blockdim : M - offset + vector_blockdim;
                        updateCols    = (remainingCols > 128) ? 128 : remainingCols;
                        if (remainingCols % 128) {
                            updateCols = vector_blockdim;
                        }
                        int m_cubes = (MtoCompute + 63) / 64;

                        // 本 batch 占据全局 tile 区间 [globalTile, globalTile + m_cubes)
                        int tileBegin = max(myStartTile, globalTile);
                        int tileEnd   = min(myStartTile + myNumTiles, globalTile + m_cubes);

                        if (tileBegin < tileEnd) {
                            // 对应原先的 my_start_m_block / my_num_m_blocks
                            int localStart = tileBegin - globalTile;
                            int localNum   = tileEnd - tileBegin;

                            // 计算 W = Y^T * C：每个核可能横跨多个 batch，切换 batch 时重设矩阵
                            opmm.SetMatrix(W[batchIdx * WStride],
                                        Y[2 * panelYSize + yOff[batchIdx]],
                                        A[Cstart], M, vector_blockdim);
                            int my_blockM = min(localNum * 64, MtoCompute - 64 * localStart);
                            if constexpr (implicitIdentity) {
                                const int rc=localStart*64;
                                const int activeM=M-n[batchIdx];
                                const int oldRows=max(0,min(my_blockM,activeM-rc));
                                if(oldRows>0) {
                                    opmm.Process(0,rc,rc,updateCols,oldRows,
                                                 vector_blockdim,-1,false,true);
                                }
                                if(oldRows<my_blockM) {
                                    opmm.Process(0,rc+oldRows,rc+oldRows,updateCols,my_blockM-oldRows,
                                                 vector_blockdim,-1,false,false);
                                }
                            } else {
                                opmm.Process(0, localStart * 64, localStart * 64, updateCols, my_blockM,
                                            vector_blockdim, -1, false, true);
                            }
                        }

                        globalTile += m_cubes;
                    }

                    // Each AIC publishes its completed near-panel writes.
                    // All AIVs rendezvous after their paired mode2 wait, before
                    // loading APad; no all-AIC publication barrier is needed.
                    CrossCoreSetFlag<0x2, PIPE_FIX>(qrFlag + 1);

                    UpdateOwnedPanels<implicitIdentity, panel>(offset,flag,true);
                    flag ^= 1;
                }
                CrossCoreWaitFlag(qrFlag);
                // The final panel has no A tail. Its Y/T are needed on Cube
                // only when accumulating the full QR orthogonal factor.
                if (!computeQ) return;
                BuildQrTy<implicitIdentity, panel>(maxK-vector_blockdim,((maxK/vector_blockdim)-1)&1);

                // ------------------------------------------------------------------
                // Q 的最后一个 panel：主循环 offset<maxK 只到 p=maxK/64-2，
                // 对 k==maxK 的矩阵，最后一个 panel 的 Q 更新不会执行。
                // 这里等 vec 全部完成后，用最后一个 panel 的 Y/T 补一次。
                // ------------------------------------------------------------------
                UpdateQPanel<implicitIdentity, panel>(maxK - vector_blockdim,
                             ((maxK / vector_blockdim) - 1) & 1);
            }
#if !QDWH_FAST_PANEL_ONLY
            template<bool implicitIdentity = false>
            __aicore__ inline void qr_update(int qrFlag = 0x1)
            {
                if (implicitIdentity && QdwhQrColumns(max_M) == kQrSingleColumns)
                    qr_update_panel<implicitIdentity, 32>(qrFlag);
                else
                    qr_update_panel<implicitIdentity, 64>(qrFlag);
            }
#endif
private:
    TPipe pipe;
    BatchQrMatmul<float,float,float> opmm;
    GlobalTensor<float> A,Tmat,W,Y,Q;
    int batch, max_M, max_N, maxK, panelYSize;
    int blockDim=GetBlockNum(), blockIdx=GetBlockIdx();
    int m[kSdcGroupMax],n[kSdcGroupMax],size[kSdcGroupMax],yOff[kSdcGroupMax],qOff[kSdcGroupMax];
    bool computeQ=false;
};
}
