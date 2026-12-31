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
    int64_t xBase=0,yBase=0;
    int slot=0,bank=0,head=0;

    __aicore__ inline void Fetch(int row,int col,int k) {
        const int s=slot;
        slot=(s+1)&3;
        Nd2NzParams cp{1,edge,edge,0,uint16_t(width),edge,1,1};
        WaitFlag<HardEvent::MTE1_MTE2>(s);
        DataCopy(ax[s*tile],x[xBase+int64_t(row)*width+k],cp);
        if constexpr(gram) {
            DataCopy(bx[s*tile],y[yBase+int64_t(col)*width+k],cp);
        } else {
            cp.srcDValue=n;
            DataCopy(bx[s*tile],y[yBase+int64_t(k)*n+col],cp);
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
    __aicore__ inline void Tile(int row,int col,int planes,int64_t xPlane,int64_t yPlane) {
        for(int p=0;p<planes;++p) {
            xBase=p*xPlane;
            yBase=p*yPlane;
            int s=slot, next=0;
            for(int i=0;i<3 && next<width;++i,next+=edge) Fetch(row,col,next);
            for(int k=0;k<width;k+=edge) {
                if(next<width) { Fetch(row,col,next); next+=edge; }
                WaitFlag<HardEvent::MTE2_MTE1>(s);
                for(int off=0;off<edge;off+=inner)
                    Multiply(s,off,p==0 && k+off==0,p+1==planes && k+off+inner==width);
                s=(s+1)&3;
            }
        }
        FixpipeParamsV220 fix;
        fix.mSize=edge; fix.nSize=edge; fix.srcStride=edge; fix.dstStride=n; fix.unitFlag=3;
        Fixpipe(w[int64_t(row)*n+col],accum[head*tile],fix);
        SetFlag<HardEvent::FIX_M>(head);
        head=1-head;
    }
public:
    __aicore__ __attribute__((noinline)) void Run(TPipe& pipe,GM_ADDR left,GM_ADDR right,GM_ADDR result,
                               int rows,int cols,int depth,bool upper=false,
                               bool hf32=false,int planes=1,int64_t xPlane=0,int64_t yPlane=0) {
        n=cols; width=depth;
        x.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(left));
        y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(right));
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(result));
        pipe.InitBuffer(a1,262144);pipe.InitBuffer(b1,262144);
        pipe.InitBuffer(a0,65536);pipe.InitBuffer(b0,65536);
        pipe.InitBuffer(c,131072);
        ax=a1.Get<float>();bx=b1.Get<float>();la=a0.Get<float>();lb=b0.Get<float>();accum=c.Get<float>();
        static constexpr uint8_t pad[4]{};
        SetHF32Mode(hf32);
        SetFmatrix(1,edge,pad,FmatrixMode::FMATRIX_LEFT);
        if constexpr(!gram) SetFmatrix(1,edge,pad,FmatrixMode::FMATRIX_RIGHT);
        for(int i=0;i<4;i++) SetFlag<HardEvent::MTE1_MTE2>(i);
        for(int i=0;i<2;i++) SetFlag<HardEvent::M_MTE1>(3+i);
        for(int i=0;i<2;i++) SetFlag<HardEvent::FIX_M>(i);
        const int tiles=n/edge, rowTiles=rows/edge;
        const int count=upper?tiles*(tiles+1)/2:tiles*rowTiles;
        for(int id=GetBlockIdx();id<count;id+=GetBlockNum()) {
            int i,j;
            if(upper) {
                basis_product::Upper(id,tiles,i,j);
            } else if(rowTiles>=4 && tiles>=4) {
                // 4-row macro-block swizzle improves L2 reuse of both operands across 20 AICs.
                const int g=id/(4*tiles);
                const int r0=g*4;
                const int gh=min(4,rowTiles-r0);
                const int rem=id-r0*tiles;
                j=rem/gh;
                i=r0+rem%gh;
            } else {
                i=id/tiles; j=id%tiles;
            }
            Tile(i*edge,j*edge,planes,xPlane,yPlane);
        }
        for(int i=0;i<4;i++) WaitFlag<HardEvent::MTE1_MTE2>(i);
        for(int i=0;i<2;i++) WaitFlag<HardEvent::M_MTE1>(3+i);
        for(int i=0;i<2;i++) WaitFlag<HardEvent::FIX_M>(i);
        if(hf32) SetHF32Mode(false);
    }
};

// Fused complex row projection:
//   Or = Lr * Rr + Lin * Ri   (where Lin = -Li)
//   Oi = Lr * Ri + Li  * Rr
// Uses AscendC TQue double-buffering across L1/L0/L0C for zero auto-sync
// event collisions while loading each complex tile once per K-step and
// writing both FP32 output planes directly to GM.
template<int edgeN>
class ComplexProjectCube {
    static constexpr int edgeM=64, inner=64;
    static constexpr int tileA=edgeM*inner;      // 4096 floats (16 KiB)
    static constexpr int tileB=inner*edgeN;      // 8192 or 4096 floats (32 or 16 KiB)
    static constexpr int tileC=edgeM*edgeN;      // 8192 or 4096 floats (32 or 16 KiB)
    static_assert(edgeN==64 || edgeN==128);
    TQue<TPosition::A1,2> a1;
    TQue<TPosition::B1,2> b1;
    TQue<TPosition::A2,1> a2;
    TQue<TPosition::B2,1> b2;
    TQue<TPosition::CO1,2> c0;
    GlobalTensor<float> lr,li,lin,rr,ri,outr,outi;
    int cols,depth;

    __aicore__ inline void Fetch(int row,int col,int k) {
        Nd2NzParams cpA{1,edgeM,inner,0,uint16_t(depth),edgeM,1,1};
        Nd2NzParams cpB{1,inner,edgeN,0,uint16_t(cols),inner,1,1};
        const int64_t offA=int64_t(row)*depth+k;
        const int64_t offB=int64_t(k)*cols+col;
        auto ax=a1.AllocTensor<float>();
        DataCopy(ax,lr[offA],cpA);
        DataCopy(ax[tileA],li[offA],cpA);
        DataCopy(ax[2*tileA],lin[offA],cpA);
        a1.EnQue(ax);
        auto bx=b1.AllocTensor<float>();
        DataCopy(bx,rr[offB],cpB);
        DataCopy(bx[tileB],ri[offB],cpB);
        b1.EnQue(bx);
    }
    __aicore__ inline void Drain(int row,int col) {
        auto z=c0.DeQue<float>();
        FixpipeParamsV220 fix;
        fix.mSize=edgeM; fix.nSize=edgeN; fix.srcStride=edgeM; fix.dstStride=cols;
        const int64_t dstOff=int64_t(row)*cols+col;
        Fixpipe(outr[dstOff],z,fix);
        Fixpipe(outi[dstOff],z[tileC],fix);
        c0.FreeTensor(z);
    }
    __aicore__ inline void ComputeTile(int row,int col) {
        auto z=c0.AllocTensor<float>();
        auto zi=z[tileC];
        Fetch(row,col,0);
        for(int k=0;k<depth;k+=inner) {
            auto ax=a1.DeQue<float>();
            auto bx=b1.DeQue<float>();
            if(k+inner<depth) Fetch(row,col,k+inner);
            auto la=a2.AllocTensor<float>();
            auto lb=b2.AllocTensor<float>();
            LoadData3DParamsV2Pro pa;
            pa.channelSize=inner;
            pa.extConfig=(uint64_t(edgeM)<<16)|inner;
            LoadData3DParamsV2Pro pb;
            pb.fMatrixCtrl=true;
            pb.channelSize=edgeN;
            pb.extConfig=(uint64_t(inner)<<16)|edgeN;
            LoadData(la,ax,pa);
            LoadData(la[tileA],ax[tileA],pa);
            LoadData(la[2*tileA],ax[2*tileA],pa);
            a2.EnQue(la);
            LoadData(lb,bx,pb);
            LoadData(lb[tileB],bx[tileB],pb);
            b2.EnQue(lb);
            a1.FreeTensor(ax);
            b1.FreeTensor(bx);
            la=a2.DeQue<float>();
            lb=b2.DeQue<float>();
            MmadParams mm;
            mm.m=edgeM; mm.n=edgeN; mm.k=inner;
            if(k==0) {
                Mmad(z,la,lb,mm);
                Mmad(zi,la,lb[tileB],mm);
            } else {
                mm.cmatrixInitVal=false;
                Mmad(z,la,lb,z,mm);
                Mmad(zi,la,lb[tileB],zi,mm);
            }
            mm.cmatrixInitVal=false;
            Mmad(z,la[2*tileA],lb[tileB],z,mm);
            Mmad(zi,la[tileA],lb,zi,mm);
            a2.FreeTensor(la);
            b2.FreeTensor(lb);
        }
        c0.EnQue(z);
    }
public:
    __aicore__ __attribute__((noinline)) void Run(TPipe& pipe,GM_ADDR leftR,GM_ADDR leftI,GM_ADDR leftINeg,
                               GM_ADDR rightR,GM_ADDR rightI,GM_ADDR outR,GM_ADDR outI,
                               int rows,int width,int kDepth) {
        cols=width; depth=kDepth;
        lr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(leftR));
        li.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(leftI));
        lin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(leftINeg));
        rr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rightR));
        ri.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rightI));
        outr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outR));
        outi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outI));
        pipe.InitBuffer(a1,2,3*tileA*4);  // 96 KiB
        pipe.InitBuffer(b1,2,2*tileB*4);  // 128 KiB (or 64 KiB)
        pipe.InitBuffer(a2,1,3*tileA*4);  // 48 KiB
        pipe.InitBuffer(b2,1,2*tileB*4);  // 64 KiB (or 32 KiB)
        pipe.InitBuffer(c0,2,2*tileC*4);  // 128 KiB (or 64 KiB)
        static constexpr uint8_t pad[4]{};
        SetHF32Mode(false);
        SetFmatrix(1,edgeM,pad,FmatrixMode::FMATRIX_LEFT);
        SetFmatrix(1,inner,pad,FmatrixMode::FMATRIX_RIGHT);
        const int rowTiles=rows/edgeM, colTiles=cols/edgeN;
        const int count=rowTiles*colTiles;
        bool hasPending=false;
        int pendR=0, pendC=0;
        for(int id=GetBlockIdx();id<count;id+=GetBlockNum()) {
            int i,j;
            if(rowTiles>=4 && colTiles>=4) {
                const int g=id/(4*colTiles);
                const int r0=g*4;
                const int gh=min(4,rowTiles-r0);
                const int rem=id-r0*colTiles;
                j=rem/gh;
                i=r0+rem%gh;
            } else {
                i=id/colTiles; j=id%colTiles;
            }
            ComputeTile(i*edgeM,j*edgeN);
            if(hasPending) Drain(pendR,pendC);
            pendR=i*edgeM; pendC=j*edgeN; hasPending=true;
        }
        if(hasPending) Drain(pendR,pendC);
    }
};

// Full 128x128x64 double-buffered complex Cube GEMM:
//   O_r = L_r R_r + (-L_i) R_i,   O_i = L_r R_i + L_i R_r.
// Uses all 128 KiB L0C (cr 64 KiB + ci 64 KiB), depth-2 a1/b1 (320 KiB L1),
// and depth-2 a2/b2 (64 KiB L0A + 64 KiB L0B) for full MTE2/MTE1/Cube overlap.
class ComplexProjectCube128 {
    static constexpr int edgeM=128, edgeN=128, inner=64;
    static constexpr int tileA=edgeM*inner, tileB=inner*edgeN, tileC=edgeM*edgeN;
    TQue<TPosition::A1,2> a1;
    TQue<TPosition::B1,2> b1;
    TQue<TPosition::A2,2> a2;
    TQue<TPosition::B2,2> b2;
    TQue<TPosition::CO1,2> c0;
    GlobalTensor<float> lr,li,lin,rr,ri,outr,outi;
    int cols,depth;

    __aicore__ inline void Fetch(int row,int col,int k) {
        Nd2NzParams cpA{1,edgeM,inner,0,uint16_t(depth),edgeM,1,1};
        Nd2NzParams cpB{1,inner,edgeN,0,uint16_t(cols),inner,1,1};
        const int64_t offA=int64_t(row)*depth+k;
        const int64_t offB=int64_t(k)*cols+col;
        auto ax=a1.AllocTensor<float>();
        DataCopy(ax,lr[offA],cpA);
        DataCopy(ax[tileA],li[offA],cpA);
        DataCopy(ax[2*tileA],lin[offA],cpA);
        a1.EnQue(ax);
        auto bx=b1.AllocTensor<float>();
        DataCopy(bx,rr[offB],cpB);
        DataCopy(bx[tileB],ri[offB],cpB);
        b1.EnQue(bx);
    }
    __aicore__ inline void ComputeAndDrain(int row,int col) {
        auto cr=c0.AllocTensor<float>();
        auto ci=c0.AllocTensor<float>();
        Fetch(row,col,0);
        LoadData3DParamsV2Pro pa;
        pa.channelSize=inner;
        pa.extConfig=(uint64_t(edgeM)<<16)|inner;
        LoadData3DParamsV2Pro pb;
        pb.fMatrixCtrl=true;
        pb.channelSize=edgeN;
        pb.extConfig=(uint64_t(inner)<<16)|edgeN;
        for(int k=0;k<depth;k+=inner) {
            auto ax=a1.DeQue<float>();
            auto bx=b1.DeQue<float>();
            if(k+inner<depth) Fetch(row,col,k+inner);
            auto ar=a2.AllocTensor<float>(); LoadData(ar,ax,pa); a2.EnQue(ar);
            auto br=b2.AllocTensor<float>(); LoadData(br,bx,pb); b2.EnQue(br);
            auto bi=b2.AllocTensor<float>(); LoadData(bi,bx[tileB],pb); b2.EnQue(bi);
            auto ai=a2.AllocTensor<float>(); LoadData(ai,ax[tileA],pa); a2.EnQue(ai);
            b1.FreeTensor(bx);
            MmadParams mm; mm.m=edgeM; mm.n=edgeN; mm.k=inner;
            ar=a2.DeQue<float>(); br=b2.DeQue<float>();
            if(k==0) {
                Mmad(cr,ar,br,mm);
                bi=b2.DeQue<float>();
                Mmad(ci,ar,bi,mm);
            } else {
                mm.cmatrixInitVal=false;
                Mmad(cr,ar,br,cr,mm);
                bi=b2.DeQue<float>();
                Mmad(ci,ar,bi,ci,mm);
            }
            a2.FreeTensor(ar);
            // Overlap loading -L_i into freed L0A slot while Cube executes L_i * R_r.
            auto an=a2.AllocTensor<float>(); LoadData(an,ax[2*tileA],pa); a2.EnQue(an);
            a1.FreeTensor(ax);
            mm.cmatrixInitVal=false;
            ai=a2.DeQue<float>();
            Mmad(ci,ai,br,ci,mm);
            a2.FreeTensor(ai); b2.FreeTensor(br);
            an=a2.DeQue<float>();
            Mmad(cr,an,bi,cr,mm);
            a2.FreeTensor(an); b2.FreeTensor(bi);
        }
        c0.EnQue(cr); c0.EnQue(ci);
        cr=c0.DeQue<float>(); ci=c0.DeQue<float>();
        FixpipeParamsV220 fix;
        fix.mSize=edgeM; fix.nSize=edgeN; fix.srcStride=edgeM; fix.dstStride=cols;
        const int64_t dstOff=int64_t(row)*cols+col;
        Fixpipe(outr[dstOff],cr,fix);
        Fixpipe(outi[dstOff],ci,fix);
        c0.FreeTensor(cr); c0.FreeTensor(ci);
    }
public:
    __aicore__ __attribute__((noinline)) void Run(TPipe& pipe,GM_ADDR leftR,GM_ADDR leftI,GM_ADDR leftINeg,
                               GM_ADDR rightR,GM_ADDR rightI,GM_ADDR outR,GM_ADDR outI,
                               int rows,int width,int kDepth) {
        cols=width; depth=kDepth;
        lr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(leftR));
        li.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(leftI));
        lin.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(leftINeg));
        rr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rightR));
        ri.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rightI));
        outr.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outR));
        outi.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outI));
        pipe.InitBuffer(a1,2,3*tileA*4);  // 2 * 96 KiB = 192 KiB
        pipe.InitBuffer(b1,2,2*tileB*4);  // 2 * 64 KiB = 128 KiB
        pipe.InitBuffer(a2,2,tileA*4);    // 2 * 32 KiB = 64 KiB
        pipe.InitBuffer(b2,2,tileB*4);    // 2 * 32 KiB = 64 KiB
        pipe.InitBuffer(c0,2,tileC*4);    // 2 * 64 KiB = 128 KiB
        static constexpr uint8_t pad[4]{};
        SetHF32Mode(false);
        SetFmatrix(1,edgeM,pad,FmatrixMode::FMATRIX_LEFT);
        SetFmatrix(1,inner,pad,FmatrixMode::FMATRIX_RIGHT);
        const int rowTiles=rows/edgeM, colTiles=cols/edgeN;
        const int count=rowTiles*colTiles;
        for(int id=GetBlockIdx();id<count;id+=GetBlockNum()) {
            int i,j;
            if(rowTiles>=4 && colTiles>=4) {
                const int g=id/(4*colTiles);
                const int r0=g*4;
                const int gh=min(4,rowTiles-r0);
                const int rem=id-r0*colTiles;
                j=rem/gh;
                i=r0+rem%gh;
            } else {
                i=id/colTiles; j=id%colTiles;
            }
            ComputeAndDrain(i*edgeM,j*edgeN);
        }
    }
};

static __aicore__ __attribute__((noinline)) void ProjectRowsComplex(TPipe& pipe,GM_ADDR lr,GM_ADDR li,GM_ADDR lin,
                                          GM_ADDR rr,GM_ADDR ri,GM_ADDR outr,GM_ADDR outi,
                                          int rows,int cols,int depth) {
    if((rows|cols)%128==0) ComplexProjectCube128().Run(pipe,lr,li,lin,rr,ri,outr,outi,rows,cols,depth);
    else ComplexProjectCube<64>().Run(pipe,lr,li,lin,rr,ri,outr,outi,rows,cols,depth);
}

__aicore__ inline void ProjectRows(TPipe& pipe,GM_ADDR x,GM_ADDR y,GM_ADDR w,
                                   int rows,int cols,int depth,bool wideTiles) {
    if(wideTiles && (rows|cols|depth)%128==0)
        CubeProduct<128,false>().Run(pipe,x,y,w,rows,cols,depth);
    else CubeProduct<64,false>().Run(pipe,x,y,w,rows,cols,depth);
}
#endif
} // namespace
