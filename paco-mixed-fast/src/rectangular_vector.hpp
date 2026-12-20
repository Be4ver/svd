#pragma once
#include <kernel_operator.h>
#include "rectangular_row_schedule.hpp"
#include "sort_partition.hpp"
#include "small_vt_policy.hpp"
using namespace AscendC;

#ifdef __DAV_C220_VEC__
namespace {
class RectVector {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    LocalTensor<float> row, work, tmp;
    int m2v,v2m3,m3v,m2s,v2s,s2v,v2m2,m3m2,s2m3,m3s;
public:
    __aicore__ inline void Init(int maxDimension) {
        // Full rows are used by padding, Q initialization and output recovery.
        // Sort/MrgSort additionally needs the C220 record and merge ranges.
        const int capacity=maxDimension>4096?8192:4096;
        pipe.InitBuffer(storage, 180*1024);
        row=storage.Get<float>(); work=row[capacity]; tmp=row[2*capacity];
        m2v=pipe.FetchEventID(HardEvent::MTE2_V);
        v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
        m3v=pipe.FetchEventID(HardEvent::MTE3_V);
        m2s=pipe.FetchEventID(HardEvent::MTE2_S);
        v2s=pipe.FetchEventID(HardEvent::V_S);
        s2v=pipe.FetchEventID(HardEvent::S_V);
        v2m2=pipe.FetchEventID(HardEvent::V_MTE2);
        m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
        s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
        m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    }
    __aicore__ inline void Load(GlobalTensor<float> src,int64_t offset,int count,int padded) {
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
        Duplicate(row,0.0f,padded);
        SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyPadExtParams<float> pad{true,0,static_cast<uint8_t>((8-count%8)%8),0};
        DataCopyPad(row,src[offset],cp,pad);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
    }
    __aicore__ inline void Store(GlobalTensor<float> dst,int64_t offset,int count) {
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyPad(dst[offset],row,cp);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    __aicore__ inline void Store(GlobalTensor<float> dst,int64_t offset,
        LocalTensor<float> src,int count) {
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyExtParams cp{1,static_cast<uint32_t>(count*4),0,0,0};
        DataCopyPad(dst[offset],src,cp);
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    __aicore__ inline float Scalar(GlobalTensor<float> src,int64_t offset) {
        SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
        DataCopyExtParams cp{1,4,0,0,0};
        DataCopyPadExtParams<float> pad{false,0,0,0};
        DataCopyPad(tmp,src[offset],cp,pad);
        SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
        return tmp.GetValue(0);
    }
    __aicore__ inline void Prepare(GlobalTensor<float> input,GlobalTensor<float> packed,
        GlobalTensor<float> qrA,GlobalTensor<float> scale,GlobalTensor<float> qrQ,
        int m,int n,int batch,int mp,int np,bool wantQ) {
        const int cid=GetBlockIdx(), cores=(GetBlockNum() * 2);
        const bool tall=m>=n;
        // All 40 AIVs own disjoint contiguous input tiles. The partial records
        // live beyond the final scales and cannot alias another matrix's scale.
        const int64_t size=static_cast<int64_t>(m)*n;
        const int tiles=(size+4095)/4096;
        for(int b=0;b<batch;++b) {
            float s=0.0f;
            for(int tile=cid;tile<tiles;tile+=cores) {
                const int count=min(4096,static_cast<int>(size-tile*4096LL));
                const int padded=(count+7)/8*8;
                Load(input,b*size+tile*4096LL,count,padded);
                Abs(work,row,padded); ReduceMax(tmp,work,row,padded,false);
                SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
                s=max(s,tmp.GetValue(0));
            }
            SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
            Duplicate(row,s,8); Store(scale,(static_cast<int64_t>(batch)+b*cores+cid)*8,8);
        }
    }
    __aicore__ inline void RowNorms(GlobalTensor<float> input,GlobalTensor<float> scale,
        GlobalTensor<float> rowNorms,int m,int n,int batch,int np,bool scaled=false) {
        const int cid=GetBlockIdx(),cores=(GetBlockNum() * 2);
        const blocked_jacobi::RectRowRange own=blocked_jacobi::RectRowPartition(m,cid,cores);
        auto normOutput=row[40960];
        // Stage 0 publishes one maximum partial per AIV and matrix. Each AIV
        // independently derives the same safe scale after the phase barrier.
        for(int b=0;b<batch;++b) {
            float s=1.0f;
            if(!scaled) {
                Load(scale,(static_cast<int64_t>(batch)+b*cores)*8,cores*8,cores*8);
                ReduceMax(tmp,row,work,cores*8,false);
                SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
                s=tmp.GetValue(0);
                if(s==0.0f) s=1.0f;
                SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
                if(cid==0) { Duplicate(row,s,8); Store(scale,b*8,8); }
            }
            const float pre=s<1e-20f?18446744073709551616.0f:(s>1e20f?5.421010862427522e-20f:1.0f);
            const float inv=1.0f/(s*pre);
            int count=0;
            for(int r=own.begin;r<own.end;++r) {
                Load(input,(static_cast<int64_t>(b)*m+r)*n,n,np);
                if(!scaled) { Muls(row,row,pre,np); Muls(row,row,inv,np); }
                Mul(work,row,row,np);
                ReduceSum(tmp,work,row,np);
                SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
                const float sum=tmp.GetValue(0);
                normOutput.SetValue(count++,scaled?sum:sqrt(sum>0.0f?sum:0.0f));
            }
            if(count>0) {
                SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
                DataCopyExtParams out{1,static_cast<uint32_t>(count*4),0,0,0};
                DataCopyPad(rowNorms[static_cast<int64_t>(b)*m+own.begin],normOutput,out);
                SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
            }
        }
        DataSyncBarrier<MemDsbT::DDR>();
    }
    __aicore__ inline void SortRows(GlobalTensor<float> rowNorms,
        GlobalTensor<uint32_t> rowOrder,GlobalTensor<uint32_t> inverseRowOrder,
        GlobalTensor<float> packed,int m,int batch,int mp,int np,bool saveInverse=true) {
        const int cid=GetBlockIdx(),cores=GetBlockNum()*2;
        auto sortValues=row;
        auto sortIndices=row.ReinterpretCast<uint32_t>()[2048];
        auto sortRecords=row[4096];
        auto sortScratch=row[8192];
        // After merging, the sorted records occupy at most [0, 4*m_pad).
        // The inverse fits in the next 8192 uint32_t slots. Each sort
        // owner publishes its entire inverse with one DMA, so readers on
        // other AIVs do not depend on a producer's scalar GM cache.
        auto inverse=row.ReinterpretCast<uint32_t>()[32768];
        auto extractedValues=row[40960];
        auto extractedIndices=row.ReinterpretCast<uint32_t>()[40960+32];

        // Sort has no order argument. Probe each active sort owner once and
        // choose a score sign and padding sentinel that put large norms first.
        bool sortAscending=false;
        if(cid<batch) {
            for(int i=0;i<32;++i) {
                sortValues.SetValue(i,static_cast<float>(i));
                sortIndices.SetValue(i,static_cast<uint32_t>(i));
            }
            SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
            Sort<float,false>(sortRecords,sortValues,sortIndices,sortScratch,1);
            ::Extract<float>(extractedValues,extractedIndices,sortRecords,1);
            SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
            sortAscending=extractedValues.GetValue(0)<extractedValues.GetValue(31);
        }
        const float sign=sortAscending?-1.0f:1.0f;
        const float padValue=sortAscending?3.402823466e+38f:-3.402823466e+38f;
        const blocked_jacobi::SortPartitionPlan plan=blocked_jacobi::MakeSortPartitionPlan(m);
        for(int b=cid;b<batch;b+=cores) {
            const int64_t matrixBase=static_cast<int64_t>(b)*mp*np;
            for(int run=0;run<plan.runCount;++run) {
                const blocked_jacobi::SortRun part=plan.runs[run];
                SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
                if(part.validCount>0) {
                    DataCopyExtParams in{1,static_cast<uint32_t>(part.validCount*4),0,0,0};
                    DataCopyPadExtParams<float> normPad{true,0,
                        static_cast<uint8_t>((8-part.validCount%8)%8),0};
                    DataCopyPad(sortValues,rowNorms[static_cast<int64_t>(b)*m+part.begin],in,normPad);
                    SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
                    if(sign<0.0f) Muls(sortValues,sortValues,sign,part.validCount);
                }
                for(int i=0;i<part.paddedCount;++i) {
                    sortIndices.SetValue(i,i<part.validCount?
                        static_cast<uint32_t>(part.begin+i):0u);
                    if(i>=part.validCount) sortValues.SetValue(i,padValue);
                }
                SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
                Sort<float,true>(sortRecords,sortValues,sortIndices,sortScratch,
                                 part.paddedCount/32);
                SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
                DataCopy(packed[matrixBase+GetSortOffset<float>(part.begin)],sortRecords,
                         GetSortLen<float>(part.paddedCount));
                SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
            }

            LocalTensor<float> sortedRecords=sortRecords;
            if(plan.runCount>1) {
                auto mergeInput=row;
                auto mergeOutput=row[2*plan.paddedCount];
                SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
                for(int run=0;run<plan.runCount;++run) {
                    const blocked_jacobi::SortRun part=plan.runs[run];
                    DataCopy(mergeInput[GetSortOffset<float>(part.begin)],
                        packed[matrixBase+GetSortOffset<float>(part.begin)],
                        GetSortLen<float>(part.paddedCount));
                }
                SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
                LocalTensor<float> src0=mergeInput[GetSortOffset<float>(plan.runs[0].begin)];
                LocalTensor<float> src1=mergeInput[GetSortOffset<float>(plan.runs[1].begin)];
                LocalTensor<float> src2=plan.runCount>2?
                    mergeInput[GetSortOffset<float>(plan.runs[2].begin)]:mergeInput;
                LocalTensor<float> src3=plan.runCount>3?
                    mergeInput[GetSortOffset<float>(plan.runs[3].begin)]:mergeInput;
                MrgSortSrcList<float> mergeList(src0,src1,src2,src3);
                uint16_t runCounts[4]={0,0,0,0};
                for(int run=0;run<plan.runCount;++run)
                    runCounts[run]=static_cast<uint16_t>(plan.runs[run].paddedCount);
                uint32_t mergedCounts[4]={0,0,0,0};
                const uint16_t validMask=plan.runCount==2?3:plan.runCount==3?7:15;
                MrgSort<float,false>(mergeOutput,mergeList,runCounts,mergedCounts,validMask,1);
                sortedRecords=mergeOutput;
            }
            for(int base=0;base<m;base+=32) {
                const int count=min(32,m-base);
                ::Extract<float>(extractedValues,extractedIndices,
                    sortedRecords[GetSortOffset<float>(base)],1);
                SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
                if(saveInverse) for(int lane=0;lane<count;++lane) {
                    const uint32_t original=extractedIndices.GetValue(lane);
                    inverse.SetValue(original,static_cast<uint32_t>(base+lane));
                }
                SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
                DataCopyExtParams out{1,static_cast<uint32_t>(count*4),0,0,0};
                DataCopyPad(rowOrder[static_cast<int64_t>(b)*mp+base],extractedIndices,out);
                SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
                SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
            }
            if(saveInverse) {
                SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
                DataCopyExtParams out{1,static_cast<uint32_t>(m*4),0,0,0};
                DataCopyPad(inverseRowOrder[static_cast<int64_t>(b)*mp],inverse,out);
                SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
            }
        }
        DataSyncBarrier<MemDsbT::DDR>();
    }
    __aicore__ inline void PermuteRows(GlobalTensor<float> input,GlobalTensor<float> packed,
        GlobalTensor<float> qrA,GlobalTensor<float> qrQ,GlobalTensor<float> scale,
        GlobalTensor<uint32_t> rowOrder,int m,int n,int batch,int mp,int np,
        bool tall,bool wantQ) {
        const int cid=GetBlockIdx(),cores=GetBlockNum()*2;
        const blocked_jacobi::RectRowRange own=blocked_jacobi::RectRowPartition(mp,cid,cores);
        for(int b=0;b<batch;++b) {
            float s=Scalar(scale,b*8);
            if(s==0.0f) s=1.0f;
            const float pre=s<1e-20f?18446744073709551616.0f:(s>1e20f?5.421010862427522e-20f:1.0f);
            const float inv=1.0f/(s*pre);
            for(int dst=own.begin;dst<own.end;++dst) {
                if(dst<m) {
                    const uint32_t src= rowOrder.GetValue(static_cast<int64_t>(b)*mp+dst);
                    Load(input,(static_cast<int64_t>(b)*m+src)*n,n,np);
                    Muls(row,row,pre,np); Muls(row,row,inv,np);
                } else Duplicate(row,0.0f,np);
                const int64_t dstOffset=(static_cast<int64_t>(b)*mp+dst)*np;
                Store(packed,dstOffset,np);
                if(!tall) Store(qrA,dstOffset,np);
            }
        }
        // The tall QR implementation accumulates its orthogonal factor into
        // qrQ, so restore the identity seed that normalization used to create.
        if(tall && wantQ) for(int64_t job=cid;job<static_cast<int64_t>(batch)*mp;job+=cores) {
            Duplicate(row,0.0f,mp);
            SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
            row.SetValue(job%mp,1.0f);
            SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
            SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
            Store(qrQ,job*mp,mp);
        }
    }
    __aicore__ inline void Extract(GlobalTensor<float> src,GlobalTensor<float> dst,
        int k,int batch,int stride,int matrixStride) {
        for(int64_t job=GetBlockIdx();job<static_cast<int64_t>(batch)*k;job+=(GetBlockNum() * 2)) {
            const int b=job/k,r=job%k;
            Load(src,static_cast<int64_t>(b)*matrixStride+r*stride,k,(k+7)/8*8);
            Store(dst,job*k,k);
        }
    }
    __aicore__ inline void FinishQr2(GlobalTensor<float> transposedR,
        GlobalTensor<float> qrQ,GlobalTensor<float> r2,GlobalTensor<float> qvT,int n,int np) {
        for(int r=GetBlockIdx();r<n;r+=GetBlockNum()*2) {
            Load(transposedR,static_cast<int64_t>(r)*np,n,(n+7)/8*8);
            if(r) Duplicate(row,0.0f,r);
            Store(r2,static_cast<int64_t>(r)*n,n);
            Load(qrQ,static_cast<int64_t>(r)*np,n,(n+7)/8*8);
            Store(qvT,static_cast<int64_t>(r)*n,n);
        }
    }
    __aicore__ inline LocalTensor<uint32_t> NativeOrder(GlobalTensor<uint32_t> indices,int mp,bool sorted) {
        auto map=row.ReinterpretCast<uint32_t>()[24576];
        if(sorted) {
            DataCopy(map,indices,mp);
            SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
        }
        return map;
    }
    __aicore__ inline void Identity(GlobalTensor<float> eye,int size) {
        const int lane=GetBlockIdx(),workers=GetBlockNum()*2;
        // Device-generated transpose identity; host never constructs a matrix.
        for(int r=lane;r<size;r+=workers) {
            Duplicate(row,0.0f,size);
            SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
            row.SetValue(r,1.0f);
            SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
            Store(eye,static_cast<int64_t>(r)*size,size);
        }
    }
    __aicore__ inline void ExtractNativeR(GlobalTensor<float> transposedR,
        GlobalTensor<float> rOut,int n,int np) {
        const int lane=GetBlockIdx(),workers=GetBlockNum()*2;
        for(int r=lane;r<n;r+=workers) {
            Load(transposedR,static_cast<int64_t>(r)*np,n,(n+7)/8*8);
            if(r) Duplicate(row,0.0f,r);
            Store(rOut,static_cast<int64_t>(r)*n,n);
        }
    }
    __aicore__ inline void PrepareNativeQr(GlobalTensor<float> input,
        GlobalTensor<float> packed,GlobalTensor<float> qrQ,GlobalTensor<float> eye,
        int m,int n,int mp,int np,int inputLd,bool wantQ,GlobalTensor<uint32_t> order,
        bool sorted,bool thin,bool aligned) {
        const int lane=GetBlockIdx(),workers=GetBlockNum()*2;
        auto map=NativeOrder(order,mp,sorted);
        const int end=aligned?(wantQ?(thin?np:mp):0):mp;
        for(int r=lane;r<end;r+=workers) {
            if(!aligned) {
                if(r<m) Load(input,static_cast<int64_t>(sorted?map.GetValue(r):r)*inputLd,n,np);
                else Duplicate(row,0.0f,np);
                Store(packed,static_cast<int64_t>(r)*np,np);
            }
            if(wantQ && (!thin || r<np)) {
                Duplicate(row,0.0f,mp);
                SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
                row.SetValue(r,1.0f);
                SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
                Store(qrQ,static_cast<int64_t>(r)*mp,mp);
            }
        }
        Identity(eye,128);
    }
    __aicore__ inline void FinishNativeQr(GlobalTensor<float> transposedR,
        GlobalTensor<float> qrQ,GlobalTensor<float> rOut,GlobalTensor<float> qOut,
        int m,int n,int mp,int np,bool wantQ,GlobalTensor<uint32_t> order,
        bool sorted,bool thin,bool wantR,bool aligned) {
        const int lane=GetBlockIdx(),workers=GetBlockNum()*2;
        auto map=NativeOrder(order,mp,sorted && wantQ);
        if(wantR && aligned) {
            // Stage 1 has published the upper triangle at the final stride.
            // AIV r%workers owns only the prefix of row r, never its pivot.
            Duplicate(row,0.f,n);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            for(int r=lane;r<n;r+=workers) if(r) {
                DataCopyExtParams cp{1,static_cast<uint32_t>(r*4),0,0,0};
                DataCopyPad(rOut[static_cast<int64_t>(r)*n],row,cp);
            }
            SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
        } else if(wantR) ExtractNativeR(transposedR,rOut,n,np);
        if(wantQ && !(aligned && (thin || m==n))) for(int r=lane;r<m;r+=workers) {
            Load(qrQ,static_cast<int64_t>(r)*(thin?np:mp),n,(n+7)/8*8);
            Store(qOut,static_cast<int64_t>(sorted?map.GetValue(r):r)*n,n);
        }
    }
    // QR2 reads physical row-major B0 as column-major B0^T. Only an odd
    // dimension needs a row copy to add zero padding; there is no transpose.
    __aicore__ inline void PrepareQr2(GlobalTensor<float> input,GlobalTensor<float> qrA,
        GlobalTensor<float> qrQ,int n,int np) {
        const int lane=GetBlockIdx(),workers=GetBlockNum()*2;
        for(int r=lane;r<np;r+=workers) {
            if(n!=np) {
                if(r<n) Load(input,static_cast<int64_t>(r)*n,n,np);
                else Duplicate(row,0.0f,np);
                Store(qrA,static_cast<int64_t>(r)*np,np);
            }
            Duplicate(row,0.0f,np);
            SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
            row.SetValue(r,1.0f);
            SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
            Store(qrQ,static_cast<int64_t>(r)*np,np);
        }
    }
    __aicore__ inline void Finish(GlobalTensor<float> smallB,GlobalTensor<float> smallS,
        GlobalTensor<float> smallV,GlobalTensor<float> smallQ,GlobalTensor<int32_t> order,
        GlobalTensor<float> scale,GlobalTensor<float> wideB,GlobalTensor<float> finalQ,
        GlobalTensor<float> bout,GlobalTensor<float> sout,GlobalTensor<float> vtout,
        GlobalTensor<float> qout,GlobalTensor<uint32_t> inverseRowOrder,
        int m,int n,int batch,int mp,int np,bool computeU,bool preserveSmallVt,
                                   bool writeB,bool writeVt) {
        const int k=min(m,n),cid=GetBlockIdx(),cores=(GetBlockNum() * 2);
        const bool tall=m>=n;
        // Output owners are disjoint rows, not whole matrices: batch1 must
        // use all 40 AIVs for the long B and full Q transfers too.
        for(int b=cid;b<batch;b+=cores) {
            const float s=Scalar(scale,b*8);
            Load(smallS,static_cast<int64_t>(b)*k,k,(k+7)/8*8);
            Muls(row,row,s,k); Store(sout,static_cast<int64_t>(b)*k,k);
        }
        for(int b=0;b<batch;++b) {
            if(writeB) {
                const float s=Scalar(scale,b*8);
                for(int r=cid;r<(tall?k:m);r+=cores) {
                    Load(tall?smallB:wideB,tall?(static_cast<int64_t>(b)*k+r)*k:(static_cast<int64_t>(b)*mp+r)*np,n,(n+7)/8*8);
                    Muls(row,row,s,n); Store(bout,(static_cast<int64_t>(b)*m+r)*n,n);
                }
                if(tall) {
                    const int64_t tail=static_cast<int64_t>(m-k)*n;
                    for(int64_t off=cid*4096LL;off<tail;off+=cores*4096LL) {
                        const int count=min(4096,static_cast<int>(tail-off));
                        Duplicate(row,0.0f,(count+7)/8*8);
                        Store(bout,static_cast<int64_t>(b)*m*n+k*n+off,count);
                    }
                }
            }
            if(writeVt) {
                const float largest=tall?0.0f:Scalar(smallS,static_cast<int64_t>(b)*k);
                for(int r=cid;r<k;r+=cores) {
                    if(tall) Load(smallV,(static_cast<int64_t>(b)*k+r)*k,n,(n+7)/8*8);
                    else {
                        const float sigma=Scalar(smallS,static_cast<int64_t>(b)*k+r);
                        // Q_order is compact INT32; scalar GM reads are immutable
                        // and come from the completed Jacobi launch.
                        const int sourceRow=order.GetValue(static_cast<int64_t>(b)*k+r);
                        Load(wideB,(static_cast<int64_t>(b)*mp+sourceRow)*np,n,(n+7)/8*8);
                        if(blocked_jacobi::ShouldNormalizeSmallVt(sigma,largest,preserveSmallVt))
                            Muls(row,row,1.0f/sigma,n);
                        else Duplicate(row,0.0f,n);
                    }
                    Store(vtout,(static_cast<int64_t>(b)*k+r)*n,n);
                }
            }
            if(computeU) {
                // Pad source and indices to the aligned matrix width. C220
                // Gather uses byte offsets, while the GM map stores elements.
                const int gatherM=mp;
                const int mapPadded=(m+7)/8*8;
                auto inverseIndex=row.ReinterpretCast<uint32_t>()[24576];
                SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
                DataCopyExtParams mapBytes{1,static_cast<uint32_t>(m*4),0,0,0};
                DataCopyPadExtParams<uint32_t> mapPad{true,0,
                    static_cast<uint8_t>((8-m%8)%8),0};
                DataCopyPad(inverseIndex,inverseRowOrder[static_cast<int64_t>(b)*mp],
                            mapBytes,mapPad);
                SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
                auto signedIndex=inverseIndex.ReinterpretCast<int32_t>();
                Muls(signedIndex,signedIndex,4,mapPadded);
                for(int col=mapPadded;col<gatherM;++col) inverseIndex.SetValue(col,0u);
                SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
                for(int r=cid;r<m;r+=cores) {
                    Load(tall?finalQ:smallQ,
                        tall?(static_cast<int64_t>(b)*mp+r)*mp:(static_cast<int64_t>(b)*k+r)*k,
                        m,gatherM);
                    Gather(work,row,inverseIndex,0,gatherM);
                    Store(qout,(static_cast<int64_t>(b)*m+r)*m,work,m);
                }
            }
        }
    }
};
}
#endif

__aicore__ inline void RectangularVectorStage(
    GM_ADDR input,GM_ADDR packed,GM_ADDR qrA,GM_ADDR qrQ,GM_ADDR scale,
    GM_ADDR rowNorms,GM_ADDR rowOrder,GM_ADDR inverseRowOrder,
    GM_ADDR smallInput,GM_ADDR smallB,GM_ADDR smallS,GM_ADDR smallV,GM_ADDR smallQ,GM_ADDR order,
    GM_ADDR wideB,GM_ADDR finalQ,GM_ADDR bout,GM_ADDR sout,GM_ADDR vtout,GM_ADDR qout,
    int m,int n,int batch,int stage,int computeU,int preserveSmallVt,
    GM_ADDR eye=nullptr,int inputLd=0,bool thin=false,bool aligned=false)
{
#ifdef __DAV_C220_VEC__
    GlobalTensor<float> a,p,h,z,s,rn,ri,b,sv,v,q,wb,fq,bo,so,vo,qo,e;
    GlobalTensor<uint32_t> ro,iro;
    GlobalTensor<int32_t> oi;
    a.SetGlobalBuffer((__gm__ float*)input); p.SetGlobalBuffer((__gm__ float*)packed);
    h.SetGlobalBuffer((__gm__ float*)qrA); z.SetGlobalBuffer((__gm__ float*)qrQ);
    s.SetGlobalBuffer((__gm__ float*)scale); rn.SetGlobalBuffer((__gm__ float*)rowNorms);
    ro.SetGlobalBuffer((__gm__ uint32_t*)rowOrder);
    iro.SetGlobalBuffer((__gm__ uint32_t*)inverseRowOrder);
    ri.SetGlobalBuffer((__gm__ float*)smallInput);
    b.SetGlobalBuffer((__gm__ float*)smallB); sv.SetGlobalBuffer((__gm__ float*)smallS);
    v.SetGlobalBuffer((__gm__ float*)smallV); q.SetGlobalBuffer((__gm__ float*)smallQ);
    oi.SetGlobalBuffer((__gm__ int32_t*)order); wb.SetGlobalBuffer((__gm__ float*)wideB);
    fq.SetGlobalBuffer((__gm__ float*)finalQ); bo.SetGlobalBuffer((__gm__ float*)bout);
    so.SetGlobalBuffer((__gm__ float*)sout); vo.SetGlobalBuffer((__gm__ float*)vtout);
    qo.SetGlobalBuffer((__gm__ float*)qout);
    e.SetGlobalBuffer((__gm__ float*)eye);
    const int mp=(m+63)/64*64,np=(n+63)/64*64;
    RectVector op; op.Init(max(m,n));
    if(stage==0) op.Prepare(a,p,h,s,z,m,n,batch,mp,np,computeU!=0);
    else if(stage==3) op.RowNorms(a,s,rn,m,n,batch,np);
    else if(stage==4) op.SortRows(rn,ro,iro,p,m,batch,mp,np,inverseRowOrder!=nullptr);
    else if(stage==5) op.PermuteRows(a,p,h,z,s,ro,m,n,batch,mp,np,m>=n,computeU!=0);
    else if(stage==1) op.Extract(m>=n?wb:h,ri,min(m,n),batch,np,m>=n?np*np:mp*np);
    else if(stage==6) op.PrepareQr2(a,h,z,n,np);
    else if(stage==7) op.FinishQr2(wb,z,bo,qo,n,np);
    else if(stage==8) op.PrepareNativeQr(a,p,z,e,m,n,mp,np,inputLd,computeU!=0,ro,rowOrder!=nullptr,thin,aligned);
    else if(stage==9) op.FinishNativeQr(wb,thin?p:z,bo,qo,m,n,mp,np,computeU!=0,ro,rowOrder!=nullptr,thin,bout!=nullptr,aligned);
    else if(stage==10) op.RowNorms(a,s,rn,m,n,batch,np,true);
    else op.Finish(b,sv,v,q,oi,s,wb,fq,bo,so,vo,qo,iro,m,n,batch,mp,np,
                   computeU!=0,preserveSmallVt!=0,bout!=nullptr,vtout!=nullptr);
#endif
}
