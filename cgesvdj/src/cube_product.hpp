#pragma once
#include "basis_triangle.hpp"
using namespace AscendC;

namespace {
#ifdef __DAV_C220_CUBE__
// The Gram operands are stored as rows. Updates instead take a row-major
// (depth x cols) right operand directly, including the immutable input.
// L0B performs the layout change. No full-size transpose or GM staging.
template<int edge,bool gram>
class CubeProduct {
    static constexpr int inner=64, tile=edge*edge;
    static_assert(edge==64 || edge==128);
    TBuf<TPosition::A1> a1;
    TBuf<TPosition::B1> b1;
    TBuf<TPosition::A2> a0;
    TBuf<TPosition::B2> b0;
    TBuf<TPosition::CO1> c;
    LocalTensor<float> ax,bx,la,lb,accum;
    GlobalTensor<float> x,y,w;
    int n,width;
    int slot=0,bank=0,head=0;

    __aicore__ inline void Fetch(int row,int col,int k) {
        const int s=slot;
        slot=(s+1)&3;
        Nd2NzParams cp{1,edge,edge,0,uint16_t(width),edge,1,1};
        WaitFlag<HardEvent::MTE1_MTE2>(s);
        DataCopy(ax[s*tile],x[row*width+k],cp);
        if constexpr(gram) {
            DataCopy(bx[s*tile],y[col*width+k],cp);
        } else {
            cp.srcDValue=n;
            DataCopy(bx[s*tile],y[k*n+col],cp);
        }
        SetFlag<HardEvent::MTE2_MTE1>(s);
    }
    __aicore__ inline void Multiply(int s,int off,bool first,bool last) {
        const int t=bank;
        bank=1-t;
        const int base=s*tile+off*edge;
        auto a=la[t*inner*edge], b=lb[t*inner*edge];
        WaitFlag<HardEvent::M_MTE1>(3+t);
        if constexpr(gram) {
            LoadData2dParams pb;
            pb.repeatTimes=edge*inner/(16*8);
            pb.srcStride=1;
            LoadData(b,bx[base],pb);
        } else {
            LoadData3DParamsV2Pro pb;
            pb.fMatrixCtrl=true;
            pb.channelSize=edge;
            // The L1 tile is (K,N). Select the next K rows of all N columns.
            pb.extConfig=(uint64_t(off)<<48)|(uint64_t(inner)<<16)|edge;
            LoadData(b,bx[s*tile],pb);
        }
        LoadData3DParamsV2Pro pa;
        pa.channelSize=inner;
        pa.extConfig=(uint64_t(edge)<<16)|inner;
        LoadData(a,ax[base],pa);
        if(off+inner==edge) SetFlag<HardEvent::MTE1_MTE2>(s);
        SetFlag<HardEvent::MTE1_M>(t);
        auto z=accum[head*tile];
        MmadParams mm;
        mm.m=edge; mm.n=edge; mm.k=inner; mm.unitFlag=last?3:2;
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
    __aicore__ inline void Tile(int row,int col) {
        int s=slot, next=0;
        for(int i=0;i<3 && next<width;++i,next+=edge) Fetch(row,col,next);
        for(int k=0;k<width;k+=edge) {
            if(next<width) { Fetch(row,col,next); next+=edge; }
            WaitFlag<HardEvent::MTE2_MTE1>(s);
            for(int off=0;off<edge;off+=inner)
                Multiply(s,off,k+off==0,k+off+inner==width);
            s=(s+1)&3;
        }
        FixpipeParamsV220 fix;
        fix.mSize=edge; fix.nSize=edge; fix.srcStride=edge; fix.dstStride=n; fix.unitFlag=3;
        Fixpipe(w[row*n+col],accum[head*tile],fix);
        SetFlag<HardEvent::FIX_M>(head);
        head=1-head;
    }
public:
    __aicore__ inline void Run(TPipe& pipe,GM_ADDR left,GM_ADDR right,GM_ADDR result,
                               int rows,int cols,int depth,bool upper=false) {
        n=cols; width=depth;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(left));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(result));
        pipe.InitBuffer(a1,262144);pipe.InitBuffer(b1,262144);
        pipe.InitBuffer(a0,65536);pipe.InitBuffer(b0,65536);
        pipe.InitBuffer(c,131072);
        ax=a1.Get<float>();bx=b1.Get<float>();la=a0.Get<float>();lb=b0.Get<float>();accum=c.Get<float>();
        static constexpr uint8_t pad[4]{};
        SetHF32Mode(false);
        SetFmatrix(1,edge,pad,FmatrixMode::FMATRIX_LEFT);
        if constexpr(!gram) SetFmatrix(1,edge,pad,FmatrixMode::FMATRIX_RIGHT);
        for(int i=0;i<4;i++) SetFlag<HardEvent::MTE1_MTE2>(i);
        for(int i=0;i<2;i++) SetFlag<HardEvent::M_MTE1>(3+i);
        for(int i=0;i<2;i++) SetFlag<HardEvent::FIX_M>(i);
        const int tiles=n/edge;
        const int count=upper?tiles*(tiles+1)/2:tiles*(rows/edge);
        for(int id=GetBlockIdx();id<count;id+=GetBlockNum()) {
            int i=id/tiles,j=id%tiles;
            if(upper) basis_product::Upper(id,tiles,i,j);
            Tile(i*edge,j*edge);
        }
        for(int i=0;i<4;i++) WaitFlag<HardEvent::MTE1_MTE2>(i);
        for(int i=0;i<2;i++) WaitFlag<HardEvent::M_MTE1>(3+i);
        for(int i=0;i<2;i++) WaitFlag<HardEvent::FIX_M>(i);
    }
};

__aicore__ inline void ProjectRows(TPipe& pipe,GM_ADDR x,GM_ADDR y,GM_ADDR w,
                                   int rows,int cols,int depth,bool wideTiles) {
    if(wideTiles && (rows|cols|depth)%128==0)
        CubeProduct<128,false>().Run(pipe,x,y,w,rows,cols,depth);
    else CubeProduct<64,false>().Run(pipe,x,y,w,rows,cols,depth);
}
#endif
} // namespace
