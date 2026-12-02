#pragma once
#include <kernel_operator.h>
using namespace AscendC;

#ifdef __DAV_C220_VEC__
namespace {
class RectVector {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    LocalTensor<float> row, work, tmp;
    int m2v,v2m3,m3v,m2s,v2s,s2v,v2m2,m3m2,s2m3;
public:
    __aicore__ inline void Init(int maxDimension) {
        // Full rows are used by padding, Q initialization and output recovery.
        // Keep them disjoint from reduction work even for 8192-element rows.
        const int capacity=maxDimension>4096?8192:4096;
        pipe.InitBuffer(storage, 3*capacity*4);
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
    __aicore__ inline void Normalize(GlobalTensor<float> input,GlobalTensor<float> packed,
        GlobalTensor<float> qrA,GlobalTensor<float> scale,GlobalTensor<float> qrQ,
        int m,int n,int batch,int mp,int np,bool wantQ) {
        const int cid=GetBlockIdx(),cores=(GetBlockNum() * 2);
        const bool tall=m>=n;
        // The preceding all-endpoint barrier publishes every max partial.
        for(int b=0;b<batch;++b) {
            Load(scale,(static_cast<int64_t>(batch)+b*cores)*8,cores*8,cores*8);
            ReduceMax(tmp,row,work,cores*8,false);
            SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
            float s=tmp.GetValue(0);
            if(s==0.0f) s=1.0f;
            SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
            if(cid==0) { Duplicate(row,s,8); Store(scale,b*8,8); }
            const float pre=s<1e-20f?18446744073709551616.0f:(s>1e20f?5.421010862427522e-20f:1.0f);
            const float inv=1.0f/(s*pre);
            if(m==mp && n==np) {
                const int64_t size=static_cast<int64_t>(m)*n;
                for(int64_t off=cid*4096LL;off<size;off+=cores*4096LL) {
                    const int count=min(4096,static_cast<int>(size-off));
                    Load(input,b*size+off,count,count);
                    Muls(row,row,pre,count); Muls(row,row,inv,count);
                    Store(packed,b*size+off,count);
                    if(!tall) Store(qrA,b*size+off,count);
                }
            } else for(int r=cid;r<mp;r+=cores) {
                if(r<m) Load(input,(static_cast<int64_t>(b)*m+r)*n,n,np);
                else Duplicate(row,0.0f,np);
                Muls(row,row,pre,np); Muls(row,row,inv,np);
                Store(packed,(static_cast<int64_t>(b)*mp+r)*np,np);
                if(!tall) Store(qrA,(static_cast<int64_t>(b)*mp+r)*np,np);
            }
        }
        if(tall && wantQ) {
            for(int64_t job=cid;job<static_cast<int64_t>(batch)*mp;job+=cores) {
                Duplicate(row,0.0f,mp);
                SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
                row.SetValue(job%mp,1.0f);
                SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
                SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
                Store(qrQ,job*mp,mp);
            }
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
    __aicore__ inline void Finish(GlobalTensor<float> smallB,GlobalTensor<float> smallS,
        GlobalTensor<float> smallV,GlobalTensor<float> smallQ,GlobalTensor<int32_t> order,
        GlobalTensor<float> scale,GlobalTensor<float> wideB,GlobalTensor<float> finalQ,
        GlobalTensor<float> bout,GlobalTensor<float> sout,GlobalTensor<float> vtout,
        GlobalTensor<float> qout,int m,int n,int batch,int mp,int np,bool computeU) {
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
            const float largest=tall?0.0f:Scalar(smallS,static_cast<int64_t>(b)*k);
            for(int r=cid;r<k;r+=cores) {
                if(tall) Load(smallV,(static_cast<int64_t>(b)*k+r)*k,n,(n+7)/8*8);
                else {
                    const float sigma=Scalar(smallS,static_cast<int64_t>(b)*k+r);
                    // Q_order is compact INT32; scalar GM reads are immutable
                    // and come from the completed Jacobi launch.
                    const int sourceRow=order.GetValue(static_cast<int64_t>(b)*k+r);
                    Load(wideB,(static_cast<int64_t>(b)*mp+sourceRow)*np,n,(n+7)/8*8);
                    if(sigma>1e-6f*max(largest,1e-30f)) Muls(row,row,1.0f/sigma,n);
                    else Duplicate(row,0.0f,n);
                }
                Store(vtout,(static_cast<int64_t>(b)*k+r)*n,n);
            }
            if(computeU) for(int r=cid;r<m;r+=cores) {
                Load(tall?finalQ:smallQ,tall?(static_cast<int64_t>(b)*mp+r)*mp:(static_cast<int64_t>(b)*k+r)*k,m,(m+7)/8*8);
                Store(qout,(static_cast<int64_t>(b)*m+r)*m,m);
            }
        }
    }
};
}
#endif

__aicore__ inline void RectangularVectorStage(
    GM_ADDR input,GM_ADDR packed,GM_ADDR qrA,GM_ADDR qrQ,GM_ADDR scale,
    GM_ADDR smallInput,GM_ADDR smallB,GM_ADDR smallS,GM_ADDR smallV,GM_ADDR smallQ,GM_ADDR order,
    GM_ADDR wideB,GM_ADDR finalQ,GM_ADDR bout,GM_ADDR sout,GM_ADDR vtout,GM_ADDR qout,
    int m,int n,int batch,int stage,int computeU)
{
#ifdef __DAV_C220_VEC__
    GlobalTensor<float> a,p,h,z,s,ri,b,sv,v,q,wb,fq,bo,so,vo,qo;
    GlobalTensor<int32_t> oi;
    a.SetGlobalBuffer((__gm__ float*)input); p.SetGlobalBuffer((__gm__ float*)packed);
    h.SetGlobalBuffer((__gm__ float*)qrA); z.SetGlobalBuffer((__gm__ float*)qrQ);
    s.SetGlobalBuffer((__gm__ float*)scale); ri.SetGlobalBuffer((__gm__ float*)smallInput);
    b.SetGlobalBuffer((__gm__ float*)smallB); sv.SetGlobalBuffer((__gm__ float*)smallS);
    v.SetGlobalBuffer((__gm__ float*)smallV); q.SetGlobalBuffer((__gm__ float*)smallQ);
    oi.SetGlobalBuffer((__gm__ int32_t*)order); wb.SetGlobalBuffer((__gm__ float*)wideB);
    fq.SetGlobalBuffer((__gm__ float*)finalQ); bo.SetGlobalBuffer((__gm__ float*)bout);
    so.SetGlobalBuffer((__gm__ float*)sout); vo.SetGlobalBuffer((__gm__ float*)vtout);
    qo.SetGlobalBuffer((__gm__ float*)qout);
    const int mp=(m+63)/64*64,np=(n+63)/64*64;
    RectVector op; op.Init(max(m,n));
    if(stage==0) op.Prepare(a,p,h,s,z,m,n,batch,mp,np,computeU!=0);
    else if(stage==3) op.Normalize(a,p,h,s,z,m,n,batch,mp,np,computeU!=0);
    else if(stage==1) op.Extract(m>=n?wb:h,ri,min(m,n),batch,np,m>=n?np*np:mp*np);
    else op.Finish(b,sv,v,q,oi,s,wb,fq,bo,so,vo,qo,m,n,batch,mp,np,computeU!=0);
#endif
}

