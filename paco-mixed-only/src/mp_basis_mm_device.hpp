#pragma once
#include "basis_triangle.hpp"
using namespace AscendC;

namespace {
#ifdef __DAV_C220_CUBE__
// 20 independent tile owners. Four L1 slots, two slots for each L0
// operand and two FP32 accumulators. No inter-core waits or GM flags.
// General products read complete, zero-extended tiles. For digit products
// (int8 -> int32), one owner accumulates every digit pair i+j=t in L0C.
template<class T,int edge=128,class Out=float>
class RowProduct {
    static constexpr int c0=32/sizeof(T);
    static constexpr bool mixed=sizeof(T)==2;
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c;
    LocalTensor<T> ax,bx,la,lb;
    GlobalTensor<T> x,y;
    LocalTensor<Out> accum;
    GlobalTensor<Out> w;
    int n,width,depth,inner;
    int64_t xBase=0,yBase=0,outBase=0;
    int slot=0,bank=0,head=0;

    __aicore__ inline void Fetch(int row,int col,int k,int curDepth) {
        const int s=slot;
        slot=(s+1)&3;
        const int len=edge*depth;
        Nd2NzParams cp{1,edge,uint16_t(curDepth),0,uint16_t(mixed?curDepth:width),edge,1,1};
        const int64_t offset=mixed?static_cast<int64_t>(k)*edge:static_cast<int64_t>(k);
        WaitFlag<HardEvent::MTE1_MTE2>(s);
        DataCopy(ax[s*len],x[xBase+static_cast<int64_t>(row)*width+offset],cp);
        DataCopy(bx[s*len],y[yBase+static_cast<int64_t>(col)*width+offset],cp);
        SetFlag<HardEvent::MTE2_MTE1>(s);
    }
    __aicore__ inline void Multiply(int s,int off,int curDepth,int curInner,bool first,bool last) {
        const int t=bank;
        bank=1-t;
        const int base=(s*depth+off)*edge;
        auto a=la[t*inner*edge], b=lb[t*inner*edge];
        WaitFlag<HardEvent::M_MTE1>(3+t);
        LoadData2dParams pb;
        pb.startIndex=0;
        pb.repeatTimes=edge*curInner/(16*c0);
        pb.srcStride=1;
        LoadData(b,bx[base],pb);
        LoadData3DParamsV2Pro pa;
        pa.channelSize=curInner;
        pa.extConfig=(uint64_t(edge)<<16)|curInner;
        LoadData<T>(a,ax[base],pa);
        if(off+curInner==curDepth) SetFlag<HardEvent::MTE1_MTE2>(s);
        SetFlag<HardEvent::MTE1_M>(t);
        auto z=accum[head*edge*edge];
        MmadParams mm;
        mm.m=edge; mm.n=edge; mm.k=curInner; mm.unitFlag=last?3:2;
        WaitFlag<HardEvent::MTE1_M>(t);
        if(first) {
            WaitFlag<HardEvent::FIX_M>(head);
            Mmad(z,a,b,mm);
        } else {
            mm.cmatrixInitVal=false;
            Mmad(z,a,b,z,mm);
        }
        SetFlag<HardEvent::M_MTE1>(3+t);
    }
    __aicore__ inline void Tile(int row,int col,int start,int rows=0,int layer=0) {
        for(int plane=0;plane<=layer;++plane) {
            if constexpr(sizeof(T)==1) {
                xBase=static_cast<int64_t>(plane)*rows*width;
                yBase=static_cast<int64_t>(layer-plane)*n*width;
            }
            int s=slot;
            int next=start;
            for(int i=0;i<3 && next<width;++i,next+=depth)
                Fetch(row,col,next,min(depth,width-next));
            for(int k=start;k<width;k+=depth) {
                if(next<width) { Fetch(row,col,next,min(depth,width-next)); next+=depth; }
                const int curDepth=min(depth,width-k);
                WaitFlag<HardEvent::MTE2_MTE1>(s);
                for(int off=0;off<curDepth;off+=inner) {
                    const int curInner=min(inner,curDepth-off);
                    Multiply(s,off,curDepth,curInner,plane==0 && k+off==start,plane==layer && k+off+curInner==width);
                }
                s=(s+1)&3;
            }
        }
        FixpipeParamsV220 fix;
        fix.mSize=edge; fix.nSize=edge; fix.srcStride=edge; fix.dstStride=n; fix.unitFlag=3;
        Fixpipe(w[outBase+row*n+col],accum[head*edge*edge],fix);
        SetFlag<HardEvent::FIX_M>(head);
        head=1-head;
    }
public:
    __aicore__ inline void Run(TPipe& pipe,GM_ADDR left,GM_ADDR right,GM_ADDR result,int order,int d,int shape,
                                int rows=0,int k=0,int layer=0,int planes=1,bool hf32=false) {
        n=order; width=mixed?2*n:(k?k:n);
        if constexpr(sizeof(T)==1 && edge==128) {
            depth=width>=512?512:(width>=256?256:128);
            inner=width>=256?256:128;
        } else {
            depth=mixed?2*d:edge;
            inner=edge==64?64:32768/(sizeof(T)*edge);
        }
        x.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(left));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(right));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ Out*>(result));
        pipe.InitBuffer(a1,262144);pipe.InitBuffer(b1,262144);
        pipe.InitBuffer(a0,65536);pipe.InitBuffer(b0,65536);
        pipe.InitBuffer(c,131072);
        ax=a1.Get<T>();bx=b1.Get<T>();la=a0.Get<T>();lb=b0.Get<T>();accum=c.Get<Out>();
        static constexpr uint8_t pad[4]{};
        SetHF32Mode(hf32);
        Load3DSetFMatrixCal(1,edge,pad);
        for(int i=0;i<4;i++) SetFlag<HardEvent::MTE1_MTE2>(i);
        for(int i=0;i<2;i++) SetFlag<HardEvent::M_MTE1>(3+i);
        for(int i=0;i<2;i++) SetFlag<HardEvent::FIX_M>(i);
        const int tiles=n/edge;
        const int rowTiles=(rows?rows:n)/edge;
        const bool gram=shape==1 || shape==4;
        const int perPlane=tiles*rowTiles;
        const int count=gram?tiles*(tiles+1)/2:perPlane*planes;
        for(int id=GetBlockIdx(); id<count; id+=GetBlockNum()) {
            if(rows) {
                const int p=id/perPlane;
                const int local=id%perPlane;
                outBase=p*rows*n;
                int tr,tc;
                if(rowTiles>=4 && tiles>=4) {
                    // 4-row macro-block swizzle improves L2 reuse of both X and Y across 20 AICs.
                    const int groupH=4;
                    const int g=local/(groupH*tiles);
                    const int r0=g*groupH;
                    const int gh=min(groupH,rowTiles-r0);
                    const int rem=local-r0*tiles;
                    tc=rem/gh;
                    tr=r0+rem%gh;
                } else {
                    tr=local/tiles;
                    tc=local%tiles;
                }
                Tile(tr*edge,tc*edge,0,rows,layer+p);
                continue;
            }
            int i=id/tiles,j=id%tiles;
            if(gram) basis_product::Upper(id,tiles,i,j);
            // Traverse the full-height panels of one R tile together.
            // Otherwise a stride of 20 repeatedly assigns the longest
            // contractions to the same cores at e.g. 40 tiles.
            else if(shape==2) { i=id%tiles; j=id/tiles; }
            // The initial R is upper triangular. Skip full zero panels only.
            // For R R^T and tile i<=j, R[j,k] is zero when k<j.
            // This does not apply to Grams after the first iteration.
            const int skip=(shape==2 || shape==4)?j:(shape==3?i:0);
            Tile(i*edge,j*edge,skip*edge*(mixed?2:1));
        }
        for(int i=0;i<4;i++) WaitFlag<HardEvent::MTE1_MTE2>(i);
        for(int i=0;i<2;i++) WaitFlag<HardEvent::M_MTE1>(3+i);
        for(int i=0;i<2;i++) WaitFlag<HardEvent::FIX_M>(i);
        if(hf32) SetHF32Mode(false);
    }
};
#endif
} // namespace
