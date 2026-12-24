#pragma once
#include "gemm.hpp"
static constexpr int MAX_PANEL_SIZE=128, PANEL_SIZE=32;
__aicore__ inline int align_to(int a,int b) { return (a+b-1)/b*b; }
namespace AscendC
{
    class HouseholderQR_VEC
    {
    private:
        TBufPool<TPosition::VECCALC, 16> *pipe;
        int M, N, padM, padN, panelYSize, panelTSize;
        const int chunkSize = 8192;
        TQue<QuePosition::VECIN, 1> aQueueIn; // 256 * 32 * 2 = 2 * 8192
        TQue<QuePosition::VECIN, 1> aQueueOut; // 256 * 3 * 2 = 1536
        TQue<QuePosition::VECOUT, 1> wQueueOut; // 32 * 32 * 2 = 2048
        TQue<QuePosition::VECIN, 1> normQueueIn; // 64
        TQue<QuePosition::VECOUT, 1> tmpQueueOut; // 8 * 32 * 3 = 768
        TQue<QuePosition::VECIN, 1> gatherQueueIn; // gatherN: 64, gatherW: 32
        TBuf<TPosition::VECCALC> workBuf; // 64 * 32 = 2048

        GlobalTensor<float> aGlobalReal, aGlobalImag;
        GlobalTensor<float> tau;
        GlobalTensor<float> tGlobalReal, tGlobalImag, tGlobalImagNeg;
        GlobalTensor<float> wGlobalReal, wGlobalImag;
        GlobalTensor<float> yGlobalReal, yGlobalImag, yGlobalImagNeg;
        GlobalTensor<float> tmpGlobal, v0Global;
        LocalTensor<uint32_t> gatherNLocal;
    public:
        __aicore__ inline HouseholderQR_VEC() : M(0), N(0), padM(0), padN(0) {}

        __aicore__ inline void Init(TBufPool<TPosition::VECCALC, 16> *pipe) {
            this->pipe = pipe;
        }
        __aicore__ inline void InitRow() {
            pipe->InitBuffer(aQueueIn, 1, 256 * 32 * sizeof(float) * 2);
            if(!GetBlockIdx()) pipe->InitBuffer(aQueueOut, 1, 64 * 2 * 32 * sizeof(float)); // only vec 0
            pipe->InitBuffer(wQueueOut, 1, 32 * 32 * sizeof(float) * 2);
            pipe->InitBuffer(normQueueIn, 1, 64 * sizeof(float));
            pipe->InitBuffer(tmpQueueOut, 2, 768 * sizeof(uint32_t));
            pipe->InitBuffer(gatherQueueIn, 1, 128 * sizeof(uint32_t));
            pipe->InitBuffer(workBuf, 64 * 32 * sizeof(float));
        }
        __aicore__ inline void InitColumn() {
            pipe->Reset();
            pipe->InitBuffer(aQueueIn, 1, 2 * chunkSize * sizeof(float));
            pipe->InitBuffer(normQueueIn, 1, chunkSize * sizeof(float));
            pipe->InitBuffer(aQueueOut, 1, chunkSize * sizeof(float));
            pipe->InitBuffer(tmpQueueOut, 1, 1024 * sizeof(float));
            pipe->InitBuffer(workBuf, (chunkSize + 1024) * sizeof(float)); 
        }

        __aicore__ inline void SetMatrix(GlobalTensor<float> aReal, GlobalTensor<float> aImag, GlobalTensor<float> tau_,
                                        GlobalTensor<float> tReal, GlobalTensor<float> tImag, GlobalTensor<float> tImagNeg, 
                                        GlobalTensor<float> wReal, GlobalTensor<float> wImag,
                                        GlobalTensor<float> yReal, GlobalTensor<float> yImag, GlobalTensor<float> yImagNeg,
                                        int M_, int N_, int padM_, int padN_) {
            this->aGlobalReal = aReal, this->aGlobalImag = aImag;
            this->tau = tau_;
            this->tGlobalReal = tReal, this->tGlobalImag = tImag, this->tGlobalImagNeg = tImagNeg;
            this->wGlobalReal = wReal, this->wGlobalImag = wImag;
            this->yGlobalReal = yReal, this->yGlobalImag = yImag, this->yGlobalImagNeg = yImagNeg;
            this->tmpGlobal = wGlobalReal[2048]; // 64
            this->v0Global = wGlobalImag[2048]; // 64
            this->M = M_;
            this->N = N_;
            this->padM = padM_;
            this->padN = padN_;
            // if (M > M_threshold)
            InitRow();
            // else InitColumn();
        }
        __aicore__ inline void InitGather(GlobalTensor<uint32_t> gatherGlobal, int panel_size = 32) {
            gatherNLocal = gatherQueueIn.AllocTensor<uint32_t>();
            DataCopy(gatherNLocal, gatherGlobal, 2 * panel_size);
        }
        __aicore__ inline void FreeGather() {gatherQueueIn.FreeTensor(gatherNLocal);}
        __aicore__ inline void Process(int blockDim, int blockIdx) {
            { // set zero
                LocalTensor<float> tmpZero = tmpQueueOut.AllocTensor<float>();
                Duplicate<float>(tmpZero, 0.0f, 64);
                tmpQueueOut.EnQue(tmpZero);
                tmpZero = tmpQueueOut.DeQue<float>();
                if (blockIdx < 16) DataCopy(wGlobalReal[blockIdx * 64], tmpZero, 64);
                else if (blockIdx < 32) DataCopy(wGlobalImag[(blockIdx - 16) * 64], tmpZero, 64);
                else if (blockIdx == 32) DataCopy(tmpGlobal, tmpZero, 32);

                tmpQueueOut.FreeTensor(tmpZero);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
            
            panelYSize = MAX_PANEL_SIZE * padM;
            panelTSize = MAX_PANEL_SIZE * MAX_PANEL_SIZE;
            int minMN = min(M, N);
            int offset = 0, curM = M;
            for (int i = 0; offset < minMN; ++i, offset += 32, curM -= 32) {
                int columns = min(32, minMN - offset);
                int offsetA = offset * padM + offset;
                if (!blockIdx) RowSplitProcessHead(blockDim, 0, offset, 0, min(64, curM), columns, i);
                else {
                    int remainRows = max(0, curM - 64);
                    int totalNum = (remainRows + 63) / 64;
                    int averageNum = totalNum / (blockDim - 1);
                    int remainNum = totalNum % (blockDim - 1);
                    int startIdx = 64 + (averageNum * (blockIdx - 1) + min(blockIdx - 1, remainNum)) * 64;
                    int calcLen = (averageNum + ((blockIdx - 1) < remainNum)) * 64;
                    calcLen = startIdx + calcLen > curM ? curM - startIdx : calcLen;
                    if (calcLen <= 0) EmptyRowProcess(blockDim, blockIdx, offset, columns, i);
                    else RowSplitProcess(blockDim, blockIdx, offset, startIdx, calcLen, columns, i);
                }
            }
        }
        __aicore__ inline void DupAndReduce2(LocalTensor<float> &aLocal, LocalTensor<float> &norm_2Local, int &columns, int &aligned_rows, int &offset, int &stride) {
            Duplicate<float>(aLocal[aligned_rows], 0, offset - aligned_rows, columns, 1, static_cast<uint8_t>(stride / 8));
            // int padColumns = columns / 8 * 8;
            for (int i = 0; i < offset; i += 64) {
                LocalTensor<float> workLocal = workBuf.Get<float>();
                Mul(workLocal, aLocal[i], aLocal[i], 64, columns, {1, 1, 1, 8, static_cast<uint8_t>(stride / 8), static_cast<uint8_t>(stride / 8)});
                WholeReduceSum<float>(workLocal, workLocal, 64, columns, 1, 1, 8);
                Add(norm_2Local, norm_2Local, workLocal, PANEL_SIZE);
            }
        }
        __aicore__ inline void CopyInAndProcessNorm(int &offsetA, int &offsetM, int &rows, int &columns, int &aligned_rows, int &offset, int &stride,
                                                    LocalTensor<float> &aLocalReal, LocalTensor<float> &aLocalImag, int &flag) {
            LocalTensor<float> norm_2Local = tmpQueueOut.AllocTensor<float>();
            Duplicate<float>(norm_2Local, 0.0f, PANEL_SIZE);
            if (rows & 7) {
                DataCopyExtParams aDataCopyInParams {
                    static_cast<uint16_t>(columns),
                    static_cast<uint32_t>(rows * sizeof(float)),
                    static_cast<uint32_t>((padM - rows) * sizeof(float)),
                    static_cast<uint32_t>((stride - aligned_rows) / 8),
                    0
                };
                DataCopyPadExtParams<float> aPadParams{true, 0, static_cast<uint8_t>(aligned_rows - rows), 0};
                DataCopyPad<float>(aLocalReal, aGlobalReal[offsetA], aDataCopyInParams, aPadParams);

                int32_t eventIDMTE2ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

                DupAndReduce2(aLocalReal, norm_2Local, columns, aligned_rows, offset, stride);

                DataCopyPad<float>(aLocalImag, aGlobalImag[offsetA], aDataCopyInParams, aPadParams);
                
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

                DupAndReduce2(aLocalImag, norm_2Local, columns, aligned_rows, offset, stride);
            }
            else {
                DataCopyParams aDataCopyInParams {
                    static_cast<uint16_t>(columns),
                    static_cast<uint16_t>(rows / 8),
                    static_cast<uint16_t>((padM - aligned_rows) / 8),
                    static_cast<uint16_t>((stride - aligned_rows) / 8)
                };
                DataCopy(aLocalReal, aGlobalReal[offsetA], aDataCopyInParams);
                // DumpTensor(aLocalReal, 0, 32);
                
                int32_t eventIDMTE2ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                
                DupAndReduce2(aLocalReal, norm_2Local, columns, aligned_rows, offset, stride);
                
                DataCopy(aLocalImag, aGlobalImag[offsetA], aDataCopyInParams);
                // DumpTensor(aLocalImag, 1, 32);

                AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
                AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

                
                DupAndReduce2(aLocalImag, norm_2Local, columns, aligned_rows, offset, stride);
            }
            tmpQueueOut.EnQue(norm_2Local);
            norm_2Local = tmpQueueOut.DeQue<float>();

            SetAtomicAdd<float>();
            DataCopy(tmpGlobal[(flag & 1) * PANEL_SIZE], norm_2Local, PANEL_SIZE); // columns % 8 == 0
            SetAtomicNone();
            tmpQueueOut.FreeTensor(norm_2Local);
        }
        __aicore__ inline void Update(int &k, int &offsetM, int &columns, int &offset, int &stride, LocalTensor<float> &vReal, LocalTensor<float> &vImag,
                                        LocalTensor<float> &aLocalReal, LocalTensor<float> &aLocalImag,
                                        LocalTensor<float> wLocalReal, LocalTensor<float> wLocalImag, int &flag) {
            // v^T * a = (v_r, -v_i) * (a_r, a_i)
            int offsetW = (flag & 1) * PANEL_SIZE * PANEL_SIZE + k * PANEL_SIZE;
            for (int i = 0; i < offset; i += 64) { // w_real = a_r * v_r
                LocalTensor<float> workLocal = workBuf.Get<float>();
                Mul(workLocal, aLocalReal[i], vReal[i], 64, columns, {1, 1, 1, 8, static_cast<uint8_t>(stride / 8), 0});
                if (i) {
                    WholeReduceSum<float>(workLocal, workLocal, 64, columns, 1, 1, 8);
                    Add(wLocalReal, wLocalReal, workLocal, PANEL_SIZE);
                }
                else WholeReduceSum<float>(wLocalReal, workLocal, 64, columns, 1, 1, 8);
            }
            for (int i = 0; i < offset; i += 64) { // w_real += a_i * v_i
                LocalTensor<float> workLocal = workBuf.Get<float>();
                Mul(workLocal, aLocalImag[i], vImag[i], 64, columns, {1, 1, 1, 8, static_cast<uint8_t>(stride / 8), 0});
                WholeReduceSum<float>(workLocal, workLocal, 64, columns, 1, 1, 8);
                Add(wLocalReal, wLocalReal, workLocal, PANEL_SIZE);
            }
            int32_t eventIDVToMTE3= static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

            SetAtomicAdd<float>();
            DataCopy(wGlobalReal[offsetW], wLocalReal, PANEL_SIZE);
            
            for (int i = 0; i < offset; i += 64) { // w_imag = a_i * v_r
                LocalTensor<float> workLocal = workBuf.Get<float>();
                Mul(workLocal, aLocalImag[i], vReal[i], 64, columns, {1, 1, 1, 8, static_cast<uint8_t>(stride / 8), 0});
                if (i) {
                    WholeReduceSum<float>(workLocal, workLocal, 64, columns, 1, 1, 8);
                    Add(wLocalImag, wLocalImag, workLocal, PANEL_SIZE);
                }
                else WholeReduceSum<float>(wLocalImag, workLocal, 64, columns, 1, 1, 8);
            }
            for (int i = 0; i < offset; i += 64) { // w_imag -= a_r * v_i
                LocalTensor<float> workLocal = workBuf.Get<float>();
                Mul(workLocal, aLocalReal[i], vImag[i], 64, columns, {1, 1, 1, 8, static_cast<uint8_t>(stride / 8), 0});
                WholeReduceSum<float>(workLocal, workLocal, 64, columns, 1, 1, 8);
                Sub(wLocalImag, wLocalImag, workLocal, PANEL_SIZE);
            }
            AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
            AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

            DataCopy(wGlobalImag[offsetW], wLocalImag, PANEL_SIZE);
            SetAtomicNone();

            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);

            DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(tau[(offsetM + k) * 2]);
            float tau_rawReal = -tau.GetValue((offsetM + k) * 2);
            float tau_rawImag = tau.GetValue((offsetM + k) * 2 + 1); // here -tau_raw.conj

            LocalTensor<float> tmpWReal = tmpQueueOut.AllocTensor<float>();
            LocalTensor<float> tmpWImag = tmpWReal[8 * PANEL_SIZE];
            LocalTensor<float> tmpWImagNeg = tmpWImag[8 * PANEL_SIZE];

            DataCopy(wLocalReal, wGlobalReal[offsetW], PANEL_SIZE);
            DataCopy(wLocalImag, wGlobalImag[offsetW], PANEL_SIZE);
            
            int32_t eventIDMTE2ToV = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_V));
            AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventIDMTE2ToV);

            Muls(tmpWImagNeg, wLocalReal, tau_rawReal, PANEL_SIZE);
            Axpy(tmpWImagNeg, wLocalImag, -tau_rawImag, PANEL_SIZE);
            Brcb(tmpWReal, tmpWImagNeg, (columns + 7) / 8, {1, 8});
            Muls(tmpWImagNeg, wLocalReal, tau_rawImag, PANEL_SIZE);
            Axpy(tmpWImagNeg, wLocalImag, tau_rawReal, PANEL_SIZE);
            Brcb(tmpWImag, tmpWImagNeg, (columns + 7) / 8, {1, 8});
            Muls(tmpWImagNeg, tmpWImag, -1.0f, 8 * columns);

            for (int i = 0; i < offset; i += 64) {
                AscendC::MulAddDst(aLocalReal[(k + 1) * stride + i], vReal[i], tmpWReal[8 * (k + 1)], 
                                        64, columns - (k + 1), {1, 1, 0, static_cast<uint8_t>(stride / 8), 0, 1}); // a_r += w_r * v_r
                AscendC::MulAddDst(aLocalReal[(k + 1) * stride + i], vImag[i], tmpWImagNeg[8 * (k + 1)], 
                                        64, columns - (k + 1), {1, 1, 0, static_cast<uint8_t>(stride / 8), 0, 1}); // a_r += -w_i * v_i
                AscendC::MulAddDst(aLocalImag[(k + 1) * stride + i], vImag[i], tmpWReal[8 * (k + 1)], 
                                        64, columns - (k + 1), {1, 1, 0, static_cast<uint8_t>(stride / 8), 0, 1}); // a_i += w_r * v_i
                AscendC::MulAddDst(aLocalImag[(k + 1) * stride + i], vReal[i], tmpWImag[8 * (k + 1)], 
                                        64, columns - (k + 1), {1, 1, 0, static_cast<uint8_t>(stride / 8), 0, 1}); // a_i += w_i * v_r
            }
            tmpQueueOut.FreeTensor(tmpWReal);
        }
        // The original norm downdate loses accuracy for almost diagonal
        // Gram panels. Recompute each live pivot from the current UB column.
        // Every AIV, including empty lanes, publishes one isolated cache line.
        __aicore__ inline float CurrentNorm(LocalTensor<float> ar, LocalTensor<float> ai,
                                             int rows, int prefix) {
            auto tmp=workBuf.Get<float>();
            auto shared=tau[2*M];
            Duplicate(tmp[1024],0.f,16);
            if(rows>0) {
                Mul(tmp,ar,ar,rows); Mul(tmp[512],ai,ai,rows);
                Add(tmp,tmp,tmp[512],rows);
                if(prefix>0) Duplicate(tmp,0.f,prefix);
                ReduceSum(tmp[1024],tmp,tmp[1152],rows);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopy(shared[GetBlockIdx()*16],tmp[1024],16);
            PipeBarrier<PIPE_ALL>();
            CrossCoreSetFlag<0,PIPE_MTE3>(0); CrossCoreWaitFlag(0);
            float result=0.f;
            if(GetBlockIdx()==0) {
                DataCopy(tmp,shared,2*GetBlockNum()*16);
                PipeBarrier<PIPE_ALL>();
                ReduceSum(tmp[1024],tmp,tmp[1152],2*GetBlockNum()*16);
                PipeBarrier<PIPE_ALL>(); result=tmp.GetValue(1024);
            }
            CrossCoreSetFlag<0,PIPE_MTE3>(0); CrossCoreWaitFlag(0);
            return result;
        }
        __aicore__ inline void RowSplitProcessHead(int blockDim, int blockIdx, int offsetM, int offsetIdx, int rows, int columns, int flag) {
            // assert(rows <= 64)
            int offsetA = offsetM * padM + offsetM + offsetIdx;
            int offsetY = ((flag & 4) ? panelYSize : 0) + (offsetM & 127) * (padM + 1) + offsetIdx;
            int offsetT = ((flag & 4) ? panelTSize : 0) + (offsetM & 127) * (MAX_PANEL_SIZE + 1);
            int aligned_rows = (rows + 7) / 8 * 8, offset = (aligned_rows + 63) / 64 * 64;
            int stride = 2 * offset;
            LocalTensor<float> aLocalReal = aQueueIn.AllocTensor<float>();
            LocalTensor<float> aLocalImag = aLocalReal[offset];
            LocalTensor<float> wLocalReal = wQueueOut.AllocTensor<float>();
            LocalTensor<float> wLocalImag = wLocalReal[PANEL_SIZE * PANEL_SIZE];
            LocalTensor<float> norm_2 = normQueueIn.AllocTensor<float>();
            LocalTensor<float> aUpper = aQueueOut.AllocTensor<float>();
            { // set zero
                Duplicate<float>(wLocalReal, 0.0f, 2 * PANEL_SIZE * PANEL_SIZE);
                Duplicate<float>(norm_2, 0.0f, PANEL_SIZE);

                int32_t eventIDVToMTE3= static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
                AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

                DataCopy(wGlobalReal[(~flag & 1) * PANEL_SIZE * PANEL_SIZE], wLocalReal, PANEL_SIZE * PANEL_SIZE);
                DataCopy(wGlobalImag[(~flag & 1) * PANEL_SIZE * PANEL_SIZE], wLocalImag, PANEL_SIZE * PANEL_SIZE);
                DataCopy(tmpGlobal[(~flag & 1) * PANEL_SIZE], norm_2, PANEL_SIZE);
            }
            
            if (offsetM) {
                CrossCoreWaitFlag(0x2); // wait Cube Flag
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
            }
            CopyInAndProcessNorm(offsetA, offsetM, rows, columns, aligned_rows, offset, stride, aLocalReal, aLocalImag, flag);

            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);

            DataCopy(norm_2, tmpGlobal[(flag & 1) * PANEL_SIZE], PANEL_SIZE);
            normQueueIn.EnQue(norm_2);

            norm_2 = normQueueIn.DeQue<float>();
            for (int k = 0; k < columns; ++k) {
                float currentNorm=CurrentNorm(aLocalReal[k*stride],aLocalImag[k*stride],aligned_rows,k);
                float x0Real = aLocalReal.GetValue(k * stride + k - offsetIdx);
                float x0Imag = aLocalImag.GetValue(k * stride + k - offsetIdx);
                float x02 = x0Real * x0Real + x0Imag * x0Imag;
                if (x0Imag == 0 && currentNorm == x02) {
                // if (0) {
                    // skip to next col
                    tau.SetValue((offsetM + k) * 2, 0.0f);
                    tau.SetValue((offsetM + k) * 2 + 1, 0.0f);
                    DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(tau[(offsetM + k) * 2]);
                    v0Global.SetValue(2 * k, 0.0f);
                    v0Global.SetValue(2 * k + 1, 0.0f);
                    DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(v0Global[2 * k]);
                    
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                    
                    LocalTensor<float> zeroLocal = tmpQueueOut.AllocTensor<float>();
                    Duplicate<float>(zeroLocal, 0.0f, aligned_rows);
                    tmpQueueOut.EnQue(zeroLocal);
                    zeroLocal = tmpQueueOut.DeQue<float>();
                    DataCopy(yGlobalReal[offsetY + k * padM], zeroLocal, aligned_rows);
                    DataCopy(yGlobalImag[offsetY + k * padM], zeroLocal, aligned_rows);
                    DataCopy(yGlobalImagNeg[offsetY + k * padM], zeroLocal, aligned_rows);
                    tmpQueueOut.FreeTensor(zeroLocal);
                    
                    CrossCoreWaitFlag(0x0);
                    
                    int offsetW = (flag & 1) * PANEL_SIZE * PANEL_SIZE + k * PANEL_SIZE;
                    DataCopy(wLocalReal[k * PANEL_SIZE], wGlobalReal[offsetW], PANEL_SIZE);
                    DataCopy(wLocalImag[k * PANEL_SIZE], wGlobalImag[offsetW], PANEL_SIZE);
                }
                else {
                    Copy(aUpper[k * stride], aLocalReal[k * stride], 64, 2, { 1, 1, 8, 8 });
                    float norm_2_k = max(x02, currentNorm);
                    float sqrx02 = sqrt(x02), beta = sqrt(norm_2_k) * (x0Real >= 0 ? -1 : 1);
                    float v0Real = x0Real - beta, v0Imag = x0Imag;
                    float v02 = v0Real * v0Real + v0Imag * v0Imag;
                    LocalTensor<float> tauOut = tmpQueueOut.AllocTensor<float>();
                    // tau.SetValue((offsetM + k) * 2, -v0Real / beta / v02);
                    // tau.SetValue((offsetM + k) * 2 + 1, -v0Imag / beta / v02);
                    tauOut.SetValue(0, -v0Real / beta / v02);
                    tauOut.SetValue(1, -v0Imag / beta / v02);
                    tmpQueueOut.EnQue(tauOut);
                    tauOut = tmpQueueOut.DeQue<float>();
                    DataCopyExtParams tauDataCopyParams {
                        static_cast<uint16_t>(1),
                        static_cast<uint32_t>(2 * sizeof(float)),
                        0,
                        0,
                        0
                    };
                    DataCopyPad(tau[(offsetM + k) * 2], tauOut, tauDataCopyParams);
                    tmpQueueOut.FreeTensor(tauOut);
                    
                    // debug((offsetM + k) * 2);
                    // debugf(-v0Real / beta / v02);
                    // debugf(-v0Imag / beta / v02);
                    DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(tau[(offsetM + k) * 2]);
                    v0Global.SetValue(2 * k, v0Real);
                    v0Global.SetValue(2 * k + 1, v0Imag);
                    DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(v0Global[2 * k]);

                    LocalTensor<float> vReal = aLocalReal[k * stride];
                    LocalTensor<float> vImag = aLocalImag[k * stride];
                    vReal.SetValue(k, v0Real);
                    vImag.SetValue(k, v0Imag);
                    Duplicate<float>(vReal, 0, k);
                    Duplicate<float>(vImag, 0, k);

                    int32_t eventIDVToMTE3 = static_cast<int32_t>(GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_MTE3));
                    AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);
                    AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(eventIDVToMTE3);

                    DataCopy(yGlobalReal[offsetY + k * padM], vReal, aligned_rows);
                    DataCopy(yGlobalImag[offsetY + k * padM], vImag, aligned_rows);
                    LocalTensor<float> tmpLocal = tmpQueueOut.AllocTensor<float>();
                    Muls(tmpLocal, vImag, -1.0f, aligned_rows);

                    tmpQueueOut.EnQue(tmpLocal);
                    tmpLocal = tmpQueueOut.DeQue<float>();

                    DataCopy(yGlobalImagNeg[offsetY + k * padM], tmpLocal, aligned_rows);
                    tmpQueueOut.FreeTensor(tmpLocal);
                    
                    Update(k, offsetM, columns, offset, stride, vReal, vImag, aLocalReal, aLocalImag, wLocalReal[k * PANEL_SIZE], wLocalImag[k * PANEL_SIZE], flag);
                    
                }
                LocalTensor<float> norm_dir = tmpQueueOut.AllocTensor<float>();
                Gather(norm_dir, aLocalReal, gatherNLocal, k * sizeof(float), 2 * PANEL_SIZE);
                Mul(norm_dir, norm_dir, norm_dir, 2 * PANEL_SIZE);
                Sub(norm_2, norm_2, norm_dir, PANEL_SIZE);
                Sub(norm_2, norm_2, norm_dir[PANEL_SIZE], PANEL_SIZE);
                tmpQueueOut.FreeTensor(norm_dir);
            }
            normQueueIn.FreeTensor(norm_2);

            LocalTensor<float> tauLocal = normQueueIn.AllocTensor<float>();
            DataCopyExtParams tauDataCopyParams {
                static_cast<uint16_t>(1),
                static_cast<uint32_t>(2 * columns * sizeof(float)),
                0,
                0,
                0
            };
            DataCopyPadExtParams<float> tauPadParams{0, 0, 0, 0};
            // DumpTensor(tau, 114514, 16);
            DataCopyPad(tauLocal, tau[2 * offsetM], tauDataCopyParams, tauPadParams);
            normQueueIn.EnQue(tauLocal);
            tauLocal = normQueueIn.DeQue<float>();
            if (blockIdx < columns) { // Process T
                LocalTensor<float> tLocalReal = tmpQueueOut.AllocTensor<float>();
                LocalTensor<float> tLocalImag = tLocalReal[PANEL_SIZE];
                LocalTensor<float> tLocalImagNeg = tLocalImag[PANEL_SIZE];
                Duplicate<float>(tLocalReal, 0, 2 * PANEL_SIZE);
                tLocalReal.SetValue(blockIdx, tauLocal.GetValue(blockIdx * 2));
                tLocalImag.SetValue(blockIdx, tauLocal.GetValue(blockIdx * 2 + 1));
                for (int i = blockIdx + 1; i < columns; ++i) {
                    // w[i,j] = v_i^H * v_j, need v_j^H * v_i = w[i,j].conj
                    float tauReal = tauLocal.GetValue(i * 2);
                    float tauImag = tauLocal.GetValue(i * 2 + 1);
                    LocalTensor<float> workLocal = workBuf.Get<float>();
                    Mul(workLocal, tLocalReal, wLocalReal[i * PANEL_SIZE], PANEL_SIZE);
                    MulAddDst(workLocal, tLocalImag, wLocalImag[i * PANEL_SIZE], PANEL_SIZE); // -1 comes from w_imag
                    ReduceSum<float>(workLocal, workLocal, workLocal, columns);
                    float sReal = workLocal.GetValue(0);
                    Mul(workLocal, tLocalReal, wLocalImag[i * PANEL_SIZE], PANEL_SIZE);
                    Muls(workLocal, workLocal, -1.0f, PANEL_SIZE); // -1 comes from w_imag
                    MulAddDst(workLocal, tLocalImag, wLocalReal[i * PANEL_SIZE], PANEL_SIZE);
                    ReduceSum<float>(workLocal, workLocal, workLocal, columns);
                    float sImag = workLocal.GetValue(0);
                    tLocalReal.SetValue(i, sImag * tauImag - sReal * tauReal);
                    tLocalImag.SetValue(i, -sImag * tauReal - sReal * tauImag);
                    // debugf(tauReal);
                    // debugf(tauImag);
                    // debugf(sImag * tauImag - sReal * tauReal);
                }
                // DumpTensor(tLocalReal, 114, 32);
                Muls(tLocalReal, tLocalReal, -1.0f, PANEL_SIZE);
                Muls(tLocalImagNeg, tLocalImag, -1.0f, PANEL_SIZE);
                tmpQueueOut.EnQue(tLocalReal);
                tLocalReal = tmpQueueOut.DeQue<float>();
                tLocalImag = tLocalReal[PANEL_SIZE];
                tLocalImagNeg = tLocalImag[PANEL_SIZE];
                DataCopy(tGlobalReal[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalReal, PANEL_SIZE);
                DataCopy(tGlobalImag[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalImag, PANEL_SIZE);
                DataCopy(tGlobalImagNeg[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalImagNeg, PANEL_SIZE); // T = -T^bar
                tmpQueueOut.FreeTensor(tLocalReal);
            }
            wQueueOut.FreeTensor(wLocalReal);

            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
            //CrossCoreSetFlag<0x2, PIPE_MTE3>(0x1);
            
            aQueueOut.EnQue(aUpper);
            aUpper = aQueueOut.DeQue<float>();
            
            // can optimize here
            for (int k = 0; k < columns; ++k) {
                LocalTensor<float> vReal = aLocalReal[k * stride];
                LocalTensor<float> vImag = aLocalImag[k * stride];
                uint64_t mask[2] = {(~0ULL) << (k + 1), 0};
                float v0Real = v0Global.GetValue(2 * k);
                float v0Imag = v0Global.GetValue(2 * k + 1);
                float v02 = v0Real * v0Real + v0Imag * v0Imag;
                if (v02 == 0.0f) {
                    tauLocal.SetValue(2 * k, 0);
                    tauLocal.SetValue(2 * k + 1, 0);
                    DataCopy(aGlobalReal[offsetA + k * padM], vReal, aligned_rows);
                    DataCopy(aGlobalImag[offsetA + k * padM], vImag, aligned_rows);
                    continue;
                }
                float invReal = v0Real / v02, invImag = -v0Imag / v02;
                tauLocal.SetValue(2 * k, tauLocal.GetValue(2 * k) * v02);
                tauLocal.SetValue(2 * k + 1, tauLocal.GetValue(2 * k + 1) * v02);
                
                LocalTensor<float> tmpLocal = tmpQueueOut.AllocTensor<float>();
                Muls(tmpLocal, vReal, invImag, aligned_rows); // [r, i, r * i]
                Muls(vReal, vReal, invReal, aligned_rows); // [r * r, i, r * i]
                Axpy(vReal, vImag, -invImag, aligned_rows); // [r * r - i * i, i, r * i]
                Muls(vImag, vImag, invReal, aligned_rows); // [r * r - i * i, i * r, r * i]
                Add(vImag, vImag, tmpLocal, aligned_rows); // [r * r - i * i, r * i + i * r, r * i]
                vReal.SetValue(k, -v0Real / tauLocal.GetValue(2 * k));
                vImag.SetValue(k, 0);
                Copy(vReal, aUpper[k * stride], k, 1, { 1, 1, 8, 8 });
                Copy(vImag, aUpper[k * stride + offset], k, 1, { 1, 1, 8, 8 });
                tmpQueueOut.EnQue(tmpLocal);
                tmpLocal = tmpQueueOut.DeQue<float>();
                DataCopy(aGlobalReal[offsetA + k * padM], vReal, aligned_rows);
                DataCopy(aGlobalImag[offsetA + k * padM], vImag, aligned_rows);
                tmpQueueOut.FreeTensor(tmpLocal);
            }
            aQueueOut.FreeTensor(aUpper);
            aQueueIn.FreeTensor(aLocalReal);

            DataCopyPad(tau[2 * offsetM], tauLocal, tauDataCopyParams);

            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(0x1);

            normQueueIn.FreeTensor(tauLocal);
        }
        __aicore__ inline bool CheckNorm(LocalTensor<float> tensor, int len) {
            LocalTensor<float> workLocal = workBuf.Get<float>();
            Mul(workLocal, tensor, tensor, len);
            ReduceSum<float>(workLocal, workLocal, workLocal, len);
            float norm_2val = workLocal.GetValue(0);
            return norm_2val > 0;
        }
        __aicore__ inline void RowSplitProcess(int blockDim, int blockIdx, int offsetM, int offsetIdx, int rows, int columns, int flag) {
            // debug(offsetM);
            // debug(rows);
            // debug(columns);
            int offsetA = offsetM * padM + offsetM + offsetIdx;
            int offsetY = ((flag & 4) ? panelYSize : 0) + (offsetM & 127) * (padM + 1) + offsetIdx;
            int offsetT = ((flag & 4) ? panelTSize : 0) + (offsetM & 127) * (MAX_PANEL_SIZE + 1);
            int aligned_rows = (rows + 7) / 8 * 8, offset = (aligned_rows + 63) / 64 * 64;
            int stride = 2 * offset;
            LocalTensor<float> aLocalReal = aQueueIn.AllocTensor<float>();
            LocalTensor<float> aLocalImag = aLocalReal[offset];
            LocalTensor<float> wLocalReal = wQueueOut.AllocTensor<float>();
            LocalTensor<float> wLocalImag = wLocalReal[PANEL_SIZE * PANEL_SIZE];
            Duplicate<float>(wLocalReal, 0.0f, 2 * PANEL_SIZE * PANEL_SIZE);

            if (offsetM) {
                CrossCoreWaitFlag(0x2); // wait Cube Flag
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
            }
            CopyInAndProcessNorm(offsetA, offsetM, rows, columns, aligned_rows, offset, stride, aLocalReal, aLocalImag, flag);

            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);


            for (int k = 0; k < columns; ++k) {
                LocalTensor<float> vReal = aLocalReal[k * stride];
                LocalTensor<float> vImag = vReal[offset];
                CurrentNorm(vReal,vImag,aligned_rows,0);
                
                if (vReal.GetValue(0) == 0 && !CheckNorm(aLocalReal[k * stride], stride)) {
                    // skip to next col
                    CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);

                    LocalTensor<float> zeroLocal = tmpQueueOut.AllocTensor<float>();
                    Duplicate<float>(zeroLocal, 0.0f, aligned_rows);
                    tmpQueueOut.EnQue(zeroLocal);
                    zeroLocal = tmpQueueOut.DeQue<float>();
                    DataCopy(yGlobalReal[offsetY + k * padM], zeroLocal, aligned_rows);
                    DataCopy(yGlobalImag[offsetY + k * padM], zeroLocal, aligned_rows);
                    DataCopy(yGlobalImagNeg[offsetY + k * padM], zeroLocal, aligned_rows);
                    tmpQueueOut.FreeTensor(zeroLocal);

                    CrossCoreWaitFlag(0x0);
                    
                    int offsetW = (flag & 1) * PANEL_SIZE * PANEL_SIZE + k * PANEL_SIZE;
                    DataCopy(wLocalReal[k * PANEL_SIZE], wGlobalReal[offsetW], PANEL_SIZE);
                    DataCopy(wLocalImag[k * PANEL_SIZE], wGlobalImag[offsetW], PANEL_SIZE);
                }
                else {
                    DataCopy(yGlobalReal[offsetY + k * padM], vReal, aligned_rows);
                    DataCopy(yGlobalImag[offsetY + k * padM], vImag, aligned_rows);

                    LocalTensor<float> tmpLocal = tmpQueueOut.AllocTensor<float>();
                    Muls(tmpLocal, vImag, -1.0f, aligned_rows);

                    tmpQueueOut.EnQue(tmpLocal);
                    tmpLocal = tmpQueueOut.DeQue<float>();
                    
                    DataCopy(yGlobalImagNeg[offsetY + k * padM], tmpLocal, aligned_rows);
                    tmpQueueOut.FreeTensor(tmpLocal);

                    Update(k, offsetM, columns, offset, stride, vReal, vImag, aLocalReal, aLocalImag, wLocalReal[k * PANEL_SIZE], wLocalImag[k * PANEL_SIZE], flag);
                }
            }
            
            LocalTensor<float> tauLocal = normQueueIn.AllocTensor<float>();
            DataCopyExtParams tauDataCopyParams {
                static_cast<uint16_t>(1),
                static_cast<uint32_t>(2 * columns * sizeof(float)),
                0,
                0,
                0
            };
            DataCopyPadExtParams<float> tauPadParams{0, 0, 0, 0};
            DataCopyPad(tauLocal, tau[2 * offsetM], tauDataCopyParams, tauPadParams);
            normQueueIn.EnQue(tauLocal);
            tauLocal = normQueueIn.DeQue<float>();
            // debug(blockIdx);
            // debug(columns);
            if (blockIdx < columns) { // Process T
                LocalTensor<float> tLocalReal = tmpQueueOut.AllocTensor<float>();
                LocalTensor<float> tLocalImag = tLocalReal[PANEL_SIZE];
                LocalTensor<float> tLocalImagNeg = tLocalImag[PANEL_SIZE];
                Duplicate<float>(tLocalReal, 0, 2 * PANEL_SIZE);
                tLocalReal.SetValue(blockIdx, tauLocal.GetValue(blockIdx * 2));
                tLocalImag.SetValue(blockIdx, tauLocal.GetValue(blockIdx * 2 + 1));
                for (int i = blockIdx + 1; i < columns; ++i) {
                    // w[i,j] = v_i^H * v_j, need v_j^H * v_i = w[i,j].conj
                    float tauReal = tauLocal.GetValue(i * 2);
                    float tauImag = tauLocal.GetValue(i * 2 + 1);
                    LocalTensor<float> workLocal = workBuf.Get<float>();
                    Mul(workLocal, tLocalReal, wLocalReal[i * PANEL_SIZE], PANEL_SIZE);
                    MulAddDst(workLocal, tLocalImag, wLocalImag[i * PANEL_SIZE], PANEL_SIZE); // -1 comes from w_imag
                    ReduceSum<float>(workLocal, workLocal, workLocal, columns);
                    float sReal = workLocal.GetValue(0);
                    Mul(workLocal, tLocalReal, wLocalImag[i * PANEL_SIZE], PANEL_SIZE);
                    Muls(workLocal, workLocal, -1.0f, PANEL_SIZE); // -1 comes from w_imag
                    MulAddDst(workLocal, tLocalImag, wLocalReal[i * PANEL_SIZE], PANEL_SIZE);
                    ReduceSum<float>(workLocal, workLocal, workLocal, columns);
                    float sImag = workLocal.GetValue(0);
                    tLocalReal.SetValue(i, sImag * tauImag - sReal * tauReal);
                    tLocalImag.SetValue(i, -sImag * tauReal - sReal * tauImag);
                    // debugf(tLocalReal.GetValue(i));
                    // debugf(tLocalImag.GetValue(i));
                }
                Muls(tLocalReal, tLocalReal, -1.0f, PANEL_SIZE);
                Muls(tLocalImagNeg, tLocalImag, -1.0f, PANEL_SIZE);
                tmpQueueOut.EnQue(tLocalReal);
                tLocalReal = tmpQueueOut.DeQue<float>();
                tLocalImag = tLocalReal[PANEL_SIZE];
                tLocalImagNeg = tLocalImag[PANEL_SIZE];
                DataCopy(tGlobalReal[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalReal, PANEL_SIZE);
                DataCopy(tGlobalImag[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalImag, PANEL_SIZE);
                DataCopy(tGlobalImagNeg[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalImagNeg, PANEL_SIZE); // T = -T^bar
                tmpQueueOut.FreeTensor(tLocalReal);
            }
            normQueueIn.FreeTensor(tauLocal);
            wQueueOut.FreeTensor(wLocalReal);

            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
            //CrossCoreSetFlag<0x2, PIPE_MTE3>(0x1);

            for (int k = 0; k < columns; ++k) {
                LocalTensor<float> vReal = aLocalReal[k * stride];
                // DumpTensor(vReal, 0, 16);
                LocalTensor<float> vImag = aLocalImag[k * stride];
                if (!(k & 7)) DataCacheCleanAndInvalid<float, AscendC::CacheLine::SINGLE_CACHE_LINE, AscendC::DcciDst::CACHELINE_OUT>(v0Global[2 * k]);
                float v0Real = v0Global.GetValue(2 * k);
                float v0Imag = v0Global.GetValue(2 * k + 1);
                float v02 = v0Real * v0Real + v0Imag * v0Imag;
                if (v02 == 0.0f) {
                    DataCopy(aGlobalReal[offsetA + k * padM], vReal, aligned_rows);
                    DataCopy(aGlobalImag[offsetA + k * padM], vImag, aligned_rows);
                    continue;
                }
                float invReal = v0Real / v02, invImag = -v0Imag / v02;
                LocalTensor<float> tmpLocal = tmpQueueOut.AllocTensor<float>();
                Muls(tmpLocal, vReal, invImag, aligned_rows); // [r, i, r * i]
                Muls(vReal, vReal, invReal, aligned_rows); // [r * r, i, r * i]
                Axpy(vReal, vImag, -invImag, aligned_rows); // [r * r - i * i, i, r * i]
                Muls(vImag, vImag, invReal, aligned_rows); // [r * r - i * i, i * r, r * i]
                Add(vImag, vImag, tmpLocal, aligned_rows); // [r * r - i * i, r * i + i * r, r * i]
                tmpQueueOut.EnQue(tmpLocal);
                tmpLocal = tmpQueueOut.DeQue<float>();
                // DumpTensor(vReal, 0, 16);
                DataCopy(aGlobalReal[offsetA + k * padM], vReal, aligned_rows);
                DataCopy(aGlobalImag[offsetA + k * padM], vImag, aligned_rows);
                tmpQueueOut.FreeTensor(tmpLocal);
            }
            aQueueIn.FreeTensor(aLocalReal);
            
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(0x1);
        }
        
        __aicore__ inline void EmptyRowProcess(int blockDim, int blockIdx, int offsetM, int columns, int flag) {
            int offsetT = ((flag & 4) ? panelTSize : 0) + (offsetM & 127) * (MAX_PANEL_SIZE + 1);
            LocalTensor<float> wLocalReal = wQueueOut.AllocTensor<float>();
            LocalTensor<float> wLocalImag = wLocalReal[PANEL_SIZE * PANEL_SIZE];

            if (offsetM) {
                CrossCoreWaitFlag(0x2); // wait Cube Flag
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
            }
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);

            for (int k = 0; k < columns; ++k) {
                CurrentNorm(workBuf.Get<float>(),workBuf.Get<float>(),0,0);
                CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
                CrossCoreWaitFlag(0x0);
                if (blockIdx < columns) {
                    int offsetW = (flag & 1) * PANEL_SIZE * PANEL_SIZE + k * PANEL_SIZE;
                    DataCopy(wLocalReal[k * PANEL_SIZE], wGlobalReal[offsetW], PANEL_SIZE);
                    DataCopy(wLocalImag[k * PANEL_SIZE], wGlobalImag[offsetW], PANEL_SIZE);
                }
            }
            
            if (blockIdx < columns) { // Process T
                LocalTensor<float> tauLocal = normQueueIn.AllocTensor<float>();
                DataCopyExtParams tauDataCopyParams {
                    static_cast<uint16_t>(1),
                    static_cast<uint32_t>(2 * columns * sizeof(float)),
                    0,
                    0,
                    0
                };
                DataCopyPadExtParams<float> tauPadParams{0, 0, 0, 0};
                DataCopyPad<float>(tauLocal, tau[2 * offsetM], tauDataCopyParams, tauPadParams);
                normQueueIn.EnQue(tauLocal);
                tauLocal = normQueueIn.DeQue<float>();
                LocalTensor<float> tLocalReal = tmpQueueOut.AllocTensor<float>();
                LocalTensor<float> tLocalImag = tLocalReal[PANEL_SIZE];
                LocalTensor<float> tLocalImagNeg = tLocalImag[PANEL_SIZE];
                Duplicate<float>(tLocalReal, 0, 2 * PANEL_SIZE);
                tLocalReal.SetValue(blockIdx, tauLocal.GetValue(blockIdx * 2));
                tLocalImag.SetValue(blockIdx, tauLocal.GetValue(blockIdx * 2 + 1));
                for (int i = blockIdx + 1; i < columns; ++i) {
                    // w[i,j] = v_i^H * v_j, need v_j^H * v_i = w[i,j].conj
                    float tauReal = tauLocal.GetValue(i * 2);
                    float tauImag = tauLocal.GetValue(i * 2 + 1);
                    LocalTensor<float> workLocal = workBuf.Get<float>();
                    Mul(workLocal, tLocalReal, wLocalReal[i * PANEL_SIZE], PANEL_SIZE);
                    MulAddDst(workLocal, tLocalImag, wLocalImag[i * PANEL_SIZE], PANEL_SIZE); // -1 comes from w_imag
                    ReduceSum<float>(workLocal, workLocal, workLocal, columns);
                    float sReal = workLocal.GetValue(0);
                    Mul(workLocal, tLocalReal, wLocalImag[i * PANEL_SIZE], PANEL_SIZE);
                    Muls(workLocal, workLocal, -1.0f, PANEL_SIZE); // -1 comes from w_imag
                    MulAddDst(workLocal, tLocalImag, wLocalReal[i * PANEL_SIZE], PANEL_SIZE);
                    ReduceSum<float>(workLocal, workLocal, workLocal, columns);
                    float sImag = workLocal.GetValue(0);
                    tLocalReal.SetValue(i, sImag * tauImag - sReal * tauReal);
                    tLocalImag.SetValue(i, -sImag * tauReal - sReal * tauImag);
                }
                Muls(tLocalReal, tLocalReal, -1.0f, PANEL_SIZE);
                Muls(tLocalImagNeg, tLocalImag, -1.0f, PANEL_SIZE);
                tmpQueueOut.EnQue(tLocalReal);
                tLocalReal = tmpQueueOut.DeQue<float>();
                tLocalImag = tLocalReal[PANEL_SIZE];
                tLocalImagNeg = tLocalImag[PANEL_SIZE];
                DataCopy(tGlobalReal[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalReal, PANEL_SIZE);
                DataCopy(tGlobalImag[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalImag, PANEL_SIZE);
                DataCopy(tGlobalImagNeg[offsetT + blockIdx * MAX_PANEL_SIZE], tLocalImagNeg, PANEL_SIZE); // T = -T^bar
                tmpQueueOut.FreeTensor(tLocalReal);
                normQueueIn.FreeTensor(tauLocal);
            }
            wQueueOut.FreeTensor(wLocalReal);

            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
            CrossCoreSetFlag<0x2, PIPE_MTE3>(0x1);
            
            CrossCoreSetFlag<0x0, PIPE_MTE3>(0x0);
            CrossCoreWaitFlag(0x0);
        }
    };
}

namespace AscendC
{
    class HouseholderQR_CUBE
    {
    private:
        CMatmulCustom<float> *opmm;

        GlobalTensor<float> aGlobalReal, aGlobalImag;
        GlobalTensor<float> tGlobalReal, tGlobalImag, tGlobalImagNeg;
        GlobalTensor<float> wGlobalReal, wGlobalImag;
        GlobalTensor<float> yGlobalReal, yGlobalImag, yGlobalImagNeg;
        GlobalTensor<float> eyeGlobal;

        int M, N, padM, coreNum;
        int offsetF, lenL, lenR, stepNum;
        int totalLenBlock, totalMBlock;
        int offsetAF, offsetYF, offsetTF;
    public:
        __aicore__ inline HouseholderQR_CUBE()
            : M(0), N(0), padM(0) {}

        __aicore__ inline void Init(CMatmulCustom<float> *opmm_,
                                    GlobalTensor<float> AReal, GlobalTensor<float> AImag,
                                    GlobalTensor<float> TReal, GlobalTensor<float> TImag, GlobalTensor<float> TImagNeg,
                                    GlobalTensor<float> WReal, GlobalTensor<float> WImag,
                                    GlobalTensor<float> YReal, GlobalTensor<float> YImag, GlobalTensor<float> YImagNeg,
                                    GlobalTensor<float> eyeGlobal,
                                    int M_, int padM_, int N_, int blockDim_) {
            this->opmm = opmm_;

            this->aGlobalReal = AReal;
            this->aGlobalImag = AImag;

            this->tGlobalReal    = TReal;
            this->tGlobalImag    = TImag;
            this->tGlobalImagNeg = TImagNeg;

            this->wGlobalReal = WReal;
            this->wGlobalImag = WImag;

            this->yGlobalReal    = YReal;
            this->yGlobalImag    = YImag;
            this->yGlobalImagNeg = YImagNeg;

            this->eyeGlobal = eyeGlobal;

            this->M        = M_;
            this->N        = N_;
            this->padM     = padM_;
            this->coreNum = blockDim_;
        }
        // _T 后缀表明这是一个列主序的矩阵
        __aicore__ inline void ConstructT(int offsetT1, int offset, int coreIdx, int i, int len) {
            int offsetInBlock = offset & 127, preOffset = offset - offsetInBlock;
            int offsetT2 = offsetT1 + offsetInBlock * 128 + offsetInBlock;
            int offsetT12 = offsetT1 + offsetInBlock;
            int offsetY1 = ((i & 4) ? MAX_PANEL_SIZE * padM : 0) + offsetInBlock;
            int offsetY2 = ((i & 4) ? MAX_PANEL_SIZE * padM : 0) + offsetInBlock * (padM + 1);
            if (coreIdx == coreNum - 1) {
                // debug(offsetT2 % 128);
                // debug(offsetInBlock);
                // debug(len);
                // debug(M - offset);
                // debug(offsetY1);
                // debug(offsetY2);

                // puts("aGlobalReal");
                // for (int i = 0; i < 2; ++i) {
                //     DumpTensor(yGlobalReal[offsetY1 + i * 256], i, 16);
                // }
                // puts("aGlobalImag");
                // for (int i = 0; i < 2; ++i) {
                //     DumpTensor(yGlobalImag[offsetY1 + i * 256], i, 16);
                // }
                // puts("bGlobalReal");
                // for (int i = 0; i < 2; ++i) {
                //     DumpTensor(yGlobalReal[offsetY2 + i * 256], i, 16);
                // }
                // puts("yGlobalImag");
                // for (int i = 0; i < 2; ++i) {
                //     DumpTensor(yGlobalImagNeg[offsetY2 + i * 256], i, 16);
                // }
                // for (int i = 0; i < 2; ++i) {
                //     DumpTensor(yGlobalImagNeg[offsetY2 + i * 256], i, 16);
                // }
                // DumpTensor(yGlobalImag[offsetY2], 0, 16);
                // DumpTensor(yGlobalImagNeg[offsetY2], 2, 16);

                opmm->SetMatrix(yGlobalReal, yGlobalImag,
                    yGlobalReal, yGlobalImagNeg, yGlobalImag,
                    tGlobalReal, tGlobalImag, padM, padM, 128);
                opmm->Process<false, true>(offsetY1, offsetY2, offsetT12, offsetInBlock, len, M - offset);
                // debug(M - offset);
                // opmm->Process<true, false>(offsetY1, offsetY2, offsetT12, offsetInBlock, len, 16);

                // puts("cGlobalReal");
                // for (int i = 0; i < 2; ++i) {
                //     DumpTensor(tGlobalReal[offsetT12 + i * 128], i, 32);
                // }
                // puts("cGlobalImag");
                // for (int i = 0; i < 2; ++i) {
                //     DumpTensor(tGlobalImag[offsetT12 + i * 128], i, 32);
                // }
                // DumpTensor(tGlobalImag[offsetT12], 1, 16);
                // DumpTensor(tGlobalImagNeg[offsetT12], 1, 16);
                // DumpTensor(eyeGlobal, 2, 16);

                opmm->SetMatrix(tGlobalImag, tGlobalReal,
                    eyeGlobal, eyeGlobal, eyeGlobal,
                    tGlobalImagNeg, tGlobalReal, 128, 32, 128);
                opmm->ProcessReal<false, false>(offsetT12, 0, offsetT12, offsetInBlock, len, len);
                // DumpTensor(tGlobalImag[offsetT12], 1, 16);
                // DumpTensor(tGlobalImag[offsetT12 + 128], 1, 16);
                // DumpTensor(tGlobalImagNeg[offsetT12 + 128], 1, 16);

                // DumpTensor(tGlobalReal[offsetT12], 0, 16);

                // opmm->SetMatrix(yGlobalReal, yGlobalImagNeg,
                //     yGlobalReal, yGlobalImag, yGlobalImagNeg,
                //     tGlobalReal, tGlobalImagNeg, 128, 128, 128);
                // opmm->Process<true, false>(offsetY1, offsetY2, offsetT12, offsetInBlock, len, M - offset);

                // puts("aGlobalReal");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalReal[offsetT1 + i * 128], i, 32);
                // }
                // puts("aGlobalImag");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalImag[offsetT1 + i * 128], i, 32);
                // }
                // puts("bGlobalReal");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalReal[offsetT12 + i * 128], i, 32);
                // }
                // puts("bGlobalImag");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalImag[offsetT12 + i * 128], i, 32);
                // }
                

                opmm->SetMatrix(tGlobalReal, tGlobalImag,
                    tGlobalReal, tGlobalImag, tGlobalImagNeg,
                    tGlobalReal, tGlobalImag, 128, 128, 128);
                opmm->Process<false, false>(offsetT1, offsetT12, offsetT12, offsetInBlock, len, offsetInBlock);
                

                // puts("cGlobalReal");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalReal[offsetT12 + i * 128], i, 32);
                // }
                // puts("cGlobalImag");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalImag[offsetT12 + i * 128], i, 32);
                // }

                // puts("aGlobalReal");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalReal[offsetT12 + i * 128], i, 32);
                // }
                // puts("aGlobalImag");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalImag[offsetT12 + i * 128], i, 32);
                // }
                // puts("bGlobalReal");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalReal[offsetT2 + i * 128], i, 32);
                // }
                // puts("bGlobalImag");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalImag[offsetT2 + i * 128], i, 32);
                // }

                opmm->SetMatrix(tGlobalReal, tGlobalImag,
                    tGlobalReal, tGlobalImag, tGlobalImagNeg,
                    tGlobalReal, tGlobalImag, 128, 128, 128);
                opmm->Process<false, false>(offsetT12, offsetT2, offsetT12, offsetInBlock, len, len);

                // puts("cGlobalReal");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalReal[offsetT12 + i * 128], i, 32);
                // }
                // puts("cGlobalImag");
                // for (int i = 0; i < 32; ++i) {
                //     DumpTensor(tGlobalImag[offsetT12 + i * 128], i, 32);
                // }

                // DumpTensor(tGlobalReal[offsetT12], 0, 16);

                opmm->SetMatrix(tGlobalImag, tGlobalReal,
                    eyeGlobal, eyeGlobal, eyeGlobal,
                    tGlobalImagNeg, tGlobalReal, 128, 32, 128);
                opmm->ProcessReal<false, false>(offsetT12, 0, offsetT12, offsetInBlock, len, len);
            }
        }
        __aicore__ inline void CurrentWork(GlobalTensor<float> AReal_T, GlobalTensor<float> AImag_T, int m, int n, // A^T[m x n]
                                        GlobalTensor<float> YReal_T, GlobalTensor<float> YImag_T, GlobalTensor<float> YImagNeg_T, int B, // Y^T[B x n]
                                        GlobalTensor<float> TReal, GlobalTensor<float> TImag, GlobalTensor<float> TImagNeg,
                                        int coreIdx) { // T[B x B]
            int totalNum = (n + 127) / 128;
            int p = totalNum / (coreNum - 1);
            int r = totalNum % (coreNum - 1);
            int startIdx = p * (coreIdx - 1) + min((coreIdx - 1), r);
            int calcNum = p + ((coreIdx - 1) < r);

            int calcN = min(n - 128 * startIdx, calcNum * 128);
            opmm->SetMatrix(AReal_T, AImag_T,
                YReal_T, YImagNeg_T, YImag_T,
                wGlobalReal, wGlobalImag, padM, padM, 128);
            if (coreIdx)  {
                // if (calcN > 0)
                //     opmm->Process<false, true, ATOMIC_SYNC::TAIL>(startIdx * 128, startIdx * 128, 0, m, B, calcN);
                CrossCoreSetFlag<0x0, PIPE_FIX>(0x3);
                CrossCoreWaitFlag(0x3);

                CrossCoreSetFlag<0x0, PIPE_FIX>(0x3);
                CrossCoreWaitFlag(0x3);
            }
            else {
                // opmm->Process<false, true, ATOMIC_SYNC::FIRST>(0, 0, 0, m, B, calcN);
                // if (!GetBlockIdx()) {
                //     debug(m);
                //     debug(n);
                //     debug(B);
                // }
                opmm->Process<false, true>(0, 0, 0, m, B, n);
                CrossCoreSetFlag<0x0, PIPE_FIX>(0x3);
                CrossCoreWaitFlag(0x3);

                // if (!GetBlockIdx()) {
                //     DumpTensor(wGlobalReal, 2, 16);
                // }

                opmm->SetMatrix(wGlobalReal, wGlobalImag,
                    TReal, TImag, TImagNeg,
                    wGlobalReal, wGlobalImag, 128, 128, 128);
                opmm->Process<false, false>(0, 0, 0, m, B, B);

                CrossCoreSetFlag<0x0, PIPE_FIX>(0x3);
                CrossCoreWaitFlag(0x3);
            }
            int cntm = (m + 127) / 128, cntn = (n + 127) / 128;
            totalNum = cntm * cntn;
            p = totalNum / coreNum;
            r = totalNum % coreNum;
            startIdx = p * coreIdx + min(coreIdx, r);
            calcNum = p + (coreIdx < r);

            SetAtomicAdd<float>();
            opmm->SetMatrix(wGlobalReal, wGlobalImag,
                YReal_T, YImag_T, YImagNeg_T,
                AReal_T, AImag_T, 128, padM, padM);
            for (int i = startIdx; i < startIdx + calcNum; ++i) {
                int im = i / cntn, in = i - im * cntn;
                int calcm = min(128, m - im * 128);
                int calcn = min(128, n - in * 128);

                // if (B == 128) {
                //     debug(im * 128 * 128);
                //     debug(in * 128);
                //     debug(im * 128 * padM + in * 128);
                //     debug(calcm);
                //     debug(calcn);
                //     debug(B);
                // }
                opmm->Process<false, false>(im * 128 * 128, in * 128, im * 128 * padM + in * 128, calcm, calcn, B);
            }
            SetAtomicNone();
            
            CrossCoreSetFlag<0x0, PIPE_FIX>(0x3);
            CrossCoreWaitFlag(0x3);
        }
        __aicore__ inline void FutureWork(int stepIdx, int coreIdx, int B = 128) {
            // debug(stepNum);
            if (!stepNum) return ;
            int averageGroupSize = totalLenBlock / stepNum;
            int remainGroupSize = totalLenBlock % stepNum;
            int startGroupBlockIdx = averageGroupSize * stepIdx + min(stepIdx, remainGroupSize);
            int groupBlockNum = averageGroupSize + (stepIdx < remainGroupSize);
            
            int p = groupBlockNum / coreNum;
            int r = groupBlockNum % coreNum;
            int startBlockIdx = startGroupBlockIdx + p * coreIdx + min(coreIdx, r);
            int calcBlockNum = p + (coreIdx < r);

            int curM = M - offsetF;
            // debug(calcBlockNum);
            if (calcBlockNum) {
                opmm->SetMatrix(aGlobalReal[offsetAF], aGlobalImag[offsetAF],
                    yGlobalReal[offsetYF], yGlobalImagNeg[offsetYF], yGlobalImag[offsetYF],
                    wGlobalReal, wGlobalImag, padM, padM, 128);
                int locateA = startBlockIdx * 128 * padM;
                int locateW = startBlockIdx * 128 * 128;
                int blockN = min(calcBlockNum * 128, lenR - (lenL + startBlockIdx * 128));
                // debug(locateA);
                // debug(locateW);
                opmm->Process<false, true>(locateA, 0, locateW, blockN, B, curM);

                opmm->SetMatrix(wGlobalReal, wGlobalImag,
                    tGlobalReal[offsetTF], tGlobalImag[offsetTF], tGlobalImagNeg[offsetTF],
                    wGlobalReal, wGlobalImag, 128, 128, 128);
                opmm->Process<false, false>(locateW, 0, locateW, blockN, B, B);
                
                SetAtomicAdd<float>();
                opmm->SetMatrix(wGlobalReal, wGlobalImag,
                    yGlobalReal[offsetYF], yGlobalImag[offsetYF], yGlobalImagNeg[offsetYF],
                    aGlobalReal[offsetAF], aGlobalImag[offsetAF], 128, padM, padM);
                opmm->Process<false, false>(locateW, 0, locateA, blockN, curM, B);
                // debug(offsetYF);
                // debug(offsetAF);
                // debug(locateW);
                // debug(locateA);
                // debug(blockN);
                // debug(curM);
                SetAtomicNone();
            }
            CrossCoreSetFlag<0x0, PIPE_FIX>(0x3);
            CrossCoreWaitFlag(0x3);
        }
        // Update A[offset:M, lenL:lenR]
        __aicore__ inline void FuturePlan(int offset_, int lenL_, int lenR_, int stepNum_, int panelId) {
            offsetF = offset_, lenL = lenL_, lenR = lenR_, stepNum = stepNum_;
            totalLenBlock = (lenR_ - lenL_ + 127) / 128;
            totalMBlock = (padM - offset_ + 127) / 128;
            // debug(totalLenBlock);
            // debug(padM);
            // debug(offset_);
            // debug(totalMBlock);
            offsetAF = lenL * padM + offset_;
            offsetYF = (panelId & 4) ? 0 : MAX_PANEL_SIZE * padM;
            offsetTF = (panelId & 4) ? 0 : MAX_PANEL_SIZE * MAX_PANEL_SIZE;
        }
        __aicore__ inline void Process(int blockIdx) {
            offsetF = lenL = lenR = stepNum = 0;
            int minMN = min(M, N);
            int panelNum = (minMN + 31) / 32;
            int offset = 32, curM = M, offsetY = 0, offsetInBlock = 0;

            CrossCoreWaitFlag(0x1);

            // if (!GetBlockIdx()) {
            //     for (int i = 0; i < 32; ++i) {
            //         DumpTensor(tGlobalReal[i * 128], i, 32);
            //         // DumpTensor(tGlobalImagNeg[i * 128], i, 32);
            //         // DumpTensor(tGlobalReal[128], 0, 32);
            //     }
            //     // DumpTensor(tGlobalImag, 1, 32);
            //     // DumpTensor(tGlobalImag[128], 1, 32);
            //     // DumpTensor(tGlobalImagNeg, 2, 32);
            //     // DumpTensor(tGlobalImagNeg[128], 2, 32);
            // }

            for (int i = 1; i < panelNum; ++i, offset += 32, curM -= 32) {
                if (i & 3) {
                    int preOffsetInBlock = (offset - 32) & 127;
                    int offsetA = offset * padM + (offset - 32);
                    int offsetY = ((i & 4) ? MAX_PANEL_SIZE * padM : 0) + preOffsetInBlock * (padM + 1);
                    int offsetT = ((i & 4) ? MAX_PANEL_SIZE * MAX_PANEL_SIZE : 0) + preOffsetInBlock * (MAX_PANEL_SIZE + 1);
                    int lenAnxt = min(32, minMN - offset);
                    // if (!blockIdx) {
                    //     debug(offsetA);
                    //     debug(offsetY);
                    //     debug(offsetT);
                    //     debug(lenAnxt);
                    // }
                    // if (i < 8) 
                    CurrentWork(aGlobalReal[offsetA], aGlobalImag[offsetA], lenAnxt, curM,
                        yGlobalReal[offsetY], yGlobalImag[offsetY], yGlobalImagNeg[offsetY], 32,
                        tGlobalReal[offsetT], tGlobalImag[offsetT], tGlobalImagNeg[offsetT],
                        blockIdx
                    );
                    CrossCoreSetFlag<0x2, PIPE_FIX>(0x2);
                    int offsetInBlock = offset & 127;
                    int lenAres = min(128 - offsetInBlock - lenAnxt, minMN - offset - lenAnxt);
                    // int offsetAres = (offset + lenAnxt + lenAres) * padM + offset - 32;
                    int offsetAres = (offset + lenAnxt) * padM + offset - 32;
                    // if (!GetBlockIdx()) {
                    //     debug(offset);
                    //     debug(lenAres);
                    //     debug(offset + lenAnxt + lenAres);
                    // }
                    // if (i < 8) 
                    CurrentWork(aGlobalReal[offsetAres], aGlobalImag[offsetAres], lenAres, curM,
                        yGlobalReal[offsetY], yGlobalImag[offsetY], yGlobalImagNeg[offsetY], 32,
                        tGlobalReal[offsetT], tGlobalImag[offsetT], tGlobalImagNeg[offsetT],
                        blockIdx
                    );
                    // if (i < 4) 
                    FutureWork(i & 3, blockIdx);
                    CrossCoreWaitFlag(0x1);
                    int offsetTpre = (i & 4) ? MAX_PANEL_SIZE * MAX_PANEL_SIZE : 0;
                    // if (i < 4) 
                    // if (i < 8) 
                    ConstructT(offsetTpre, offset, blockIdx, i, lenAnxt);
                    CrossCoreSetFlag<0x0, PIPE_FIX>(0x3);
                    CrossCoreWaitFlag(0x3);
                }
                else {
                    int offsetA = offset * padM + offset - 128;
                    int offsetY = ((i & 4) ? 0 : MAX_PANEL_SIZE * padM);
                    int offsetT = ((i & 4) ? 0 : MAX_PANEL_SIZE * MAX_PANEL_SIZE);
                    int lenAnxt = min(128, minMN - offset);
                    // if (!blockIdx) {
                    //     debug(offsetA);
                    //     debug(offsetY);
                    //     debug(offsetT);
                    //     debug(lenAnxt);
                    // }
                    CurrentWork(aGlobalReal[offsetA], aGlobalImag[offsetA], lenAnxt, curM + 96,
                        yGlobalReal[offsetY], yGlobalImag[offsetY], yGlobalImagNeg[offsetY], 128,
                        tGlobalReal[offsetT], tGlobalImag[offsetT], tGlobalImagNeg[offsetT],
                        blockIdx
                    );
                    // if (!blockIdx) {
                    //     puts("tReal");
                    //     for (int i = 64; i < 66; ++i) 
                    //         DumpTensor(tGlobalReal[i * 128], i, 128);
                    // }
                    // if (!blockIdx) {
                    //     puts("tImag");
                    //     for (int i = 64; i < 66; ++i) 
                    //         DumpTensor(tGlobalImag[i * 128], i, 128);
                    // }
                    // if (!blockIdx) {
                    //     puts("tImagNeg");
                    //     for (int i = 64; i < 66; ++i) 
                    //         DumpTensor(tGlobalImagNeg[i * 128], i, 128);
                    // }
                    CrossCoreSetFlag<0x2, PIPE_FIX>(0x2);
                    FuturePlan(offset-128, offset + lenAnxt, N, min(4, panelNum - i), i);
                    FutureWork(0, blockIdx);
                    CrossCoreWaitFlag(0x1);
                }
            }
            if (N > M) {
                offset = (offset - 32) / 128 * 128;
                // debug(offset);
                // debug((panelNum + 3) / 4 * 4);
                // debug(panelNum * 32 - offset);
                FuturePlan(offset, M, N, 1, (panelNum + 3) / 4 * 4);
                FutureWork(0, blockIdx, panelNum * 32 - offset);
            }
            CrossCoreSetFlag<0x2, PIPE_FIX>(0x2);
        }
    };
}


