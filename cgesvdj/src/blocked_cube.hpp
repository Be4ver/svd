#pragma once
// Queue and NZ/L0 transfer patterns adapted from the validated
// paco-mixed-only/src/paco_gemm.hpp FP32 resident paired kernels.
#ifdef __DAV_C220_CUBE__
namespace cgesvdj {
class ComplexBlockCube {
    TPipe pipe;
    TQue<TPosition::A1,2> a1;
    TQue<TPosition::B1,2> b1;
    TQue<TPosition::A2,2> a2;
    TQue<TPosition::B2,2> b2;
    TQue<TPosition::CO1,2> c0;
    Plan p;
    GlobalTensor<float> b,v,scratch;
    GlobalTensor<int64_t> rowVersions,pairCache,lanes;
    int row0,row1;
    int64_t skipped=0;
    bool coarse=false;
    static constexpr int d=64, block=32, area=d*d;
    __aicore__ inline void Pair(int pair,int round,int nb) {
        if(p->bandPasses && (nb&(nb-1))==0) {
            const int mask=round+1;
            const int bit=mask&-mask,x=pair+(pair&-bit);
            row0=x*block; row1=(x^mask)*block;
        } else {
            row0=(pair==0?nb-1:(round+pair)%(nb-1))*block;
            row1=(pair==0?round:(round+nb-1-pair)%(nb-1))*block;
        }
    }
    __aicore__ inline int CacheIndex(int nb) const {
        const int lo=min(row0,row1)/block, hi=max(row0,row1)/block;
        return (lo*nb+hi)*8;
    }
    __aicore__ inline bool SkipPair(int pair,int round,int nb,bool checkOnly) {
        if(!p->pairCache) return false;
        const int lo=min(row0,row1)/block*8, hi=max(row0,row1)/block*8;
        const int64_t a=Read(rowVersions,lo), b=Read(rowVersions,hi);
        const int64_t stamp=(a&0xffffffffLL)|((b&0xffffffffLL)<<32);
        const int index=CacheIndex(nb);
        const int64_t certificate=Read(pairCache,index+1);
        const int64_t mode=certificate&3;
        const bool skip=Read(pairCache,index)==stamp && (certificate>>2)==int(coarse) &&
                        (mode==1 || (mode==2 && round>0 && !checkOnly));
        if(skip) ++skipped;
        Write(lanes,(2*p->cores+pair)*8,skip?-1:0);
        return skip;
    }
    __aicore__ inline void CopyPair(LocalTensor<float> dst,GlobalTensor<float> src,
                                   int width,int col,int count) {
        Nd2NzParams cp;
        cp.ndNum=1; cp.nValue=block; cp.dValue=count;
        cp.srcDValue=width; cp.dstNzC0Stride=d; cp.dstNzNStride=1;
        DataCopy(dst,src[row0*width+col],cp);
        DataCopy(dst[block*8],src[row1*width+col],cp);
    }
    __aicore__ inline void GramFused(GlobalTensor<float> out) {
        static constexpr uint8_t pad[4]{};
        auto real=c0.AllocTensor<float>(), cross=c0.AllocTensor<float>();
        bool prefetched=false;
        // The NZ layout is unchanged across all K tiles of one Gram. Set it
        // once per pair instead of repeating the same control programming for
        // every 512-column chunk.
        SetFmatrix(1,512,pad,FmatrixMode::FMATRIX_RIGHT);
        SetFmatrix(1,d,pad,FmatrixMode::FMATRIX_LEFT);
        for(int k=0;k<p->hp;k+=512) {
            const int nk=min(512,p->hp-k);
            LocalTensor<float> x,y;
            if(prefetched) {
                y=b1.DeQue<float>();
                x=a1.DeQue<float>();
                prefetched=false;
            } else {
                x=a1.AllocTensor<float>(); CopyPair(x,b,p->hp,k,nk); a1.EnQue(x);
                y=b1.AllocTensor<float>(); CopyPair(y,b[p->kp*p->hp],p->hp,k,nk); b1.EnQue(y);
                x=a1.DeQue<float>(); y=b1.DeQue<float>();
            }
            if(k+512<p->hp && min(512,p->hp-k-512)==nk) {
                auto nextA=a1.AllocTensor<float>(); CopyPair(nextA,b,p->hp,k+512,nk); a1.EnQue(nextA);
                auto nextB=b1.AllocTensor<float>(); CopyPair(nextB,b[p->kp*p->hp],p->hp,k+512,nk); b1.EnQue(nextB);
                prefetched=true;
            }
            for(int off=0;off<nk;off+=128) {
                const int kc=min(128,nk-off);
                auto ax=a2.AllocTensor<float>(), ay=a2.AllocTensor<float>();
                LoadData3DParamsV2Pro ap;
                ap.channelSize=nk;
                short (&ext)[4]=*reinterpret_cast<short (*)[4]>(&ap.extConfig);
                ext[0]=kc; ext[1]=d; ext[2]=off; ext[3]=0;
                LoadData(ax,x,ap); a2.EnQue(ax);
                LoadData(ay,y,ap); a2.EnQue(ay);
                auto bx=b2.AllocTensor<float>(), by=b2.AllocTensor<float>();
                LoadData2dParams bp;
                bp.startIndex=d*off/(16*8); bp.repeatTimes=d/16*(kc/8); bp.srcStride=1;
                LoadData(bx,x,bp); b2.EnQue(bx);
                LoadData(by,y,bp); b2.EnQue(by);
                ax=a2.DeQue<float>(); ay=a2.DeQue<float>();
                bx=b2.DeQue<float>(); by=b2.DeQue<float>();
                MmadParams mm; mm.m=d; mm.n=d; mm.k=kc; mm.cmatrixInitVal=k==0 && off==0;
                Mmad(real,ax,bx,mm); Mmad(cross,ay,bx,mm);
                mm.cmatrixInitVal=false; Mmad(real,ay,by,mm);
                a2.FreeTensor(ax); a2.FreeTensor(ay); b2.FreeTensor(bx); b2.FreeTensor(by);
            }
            a1.FreeTensor(x); b1.FreeTensor(y);
        }
        c0.EnQue(real); c0.EnQue(cross);
        real=c0.DeQue<float>(); cross=c0.DeQue<float>();
        FixpipeParamsV220 fix; fix.mSize=d; fix.nSize=d; fix.srcStride=d; fix.dstStride=d;
        Fixpipe(out,real,fix); Fixpipe(out[2*area],cross,fix);
        c0.FreeTensor(real); c0.FreeTensor(cross);
    }
    __aicore__ inline void CopyComplex(LocalTensor<float> dst,GlobalTensor<float> x,
                                      int width,int col,int count) {
        CopyPair(dst,x,width,col,count);
        CopyPair(dst[d*count],x[p->kp*width],width,col,count);
    }
    __aicore__ inline void Scatter(GlobalTensor<float> dst,LocalTensor<float> out,
                                  int width,int col,int count) {
        FixpipeParamsV220 fix;
        fix.mSize=block; fix.nSize=count; fix.srcStride=d; fix.dstStride=width;
        Fixpipe(dst[row0*width+col],out,fix);
        Fixpipe(dst[row1*width+col],out[block*16],fix);
    }
    __aicore__ inline void ApplyMatrixResident(GlobalTensor<float> x,int width,
                                               LocalTensor<float> ri,LocalTensor<float> rn) {
        bool prefetched=false;
        for(int col=0;col<width;col+=256) {
            const int count=min(256,width-col);
            LocalTensor<float> tile;
            if(prefetched) { tile=b1.DeQue<float>(); prefetched=false; }
            else {
                tile=b1.AllocTensor<float>(); CopyComplex(tile,x,width,col,count);
                b1.EnQue(tile); tile=b1.DeQue<float>();
            }
            if(col+256<width) {
                auto next=b1.AllocTensor<float>();
                CopyComplex(next,x,width,col+256,min(256,width-col-256)); b1.EnQue(next); prefetched=true;
            }
            LocalTensor<float> pendingR;
            LocalTensor<float> pendingI;
            int pendingOff=0, pendingNc=0;
            bool hasPending=false;
            bool prefetchedL0=false;
            for(int off=0;off<count;off+=128) {
                const int nc=min(128,count-off);
                LocalTensor<float> xr,xi;
                if(prefetchedL0) {
                    xr=b2.DeQue<float>(); xi=b2.DeQue<float>();
                    prefetchedL0=false;
                } else {
                    xr=b2.AllocTensor<float>(); xi=b2.AllocTensor<float>();
                    LoadData3DParamsV2Pro xp; xp.channelSize=count; xp.fMatrixCtrl=true;
                    short (&ext)[4]=*reinterpret_cast<short (*)[4]>(&xp.extConfig);
                    ext[0]=nc; ext[1]=d; ext[2]=off; ext[3]=0;
                    LoadData(xr,tile,xp); b2.EnQue(xr);
                    LoadData(xi,tile[d*count],xp); b2.EnQue(xi);
                    xr=b2.DeQue<float>(); xi=b2.DeQue<float>();
                }
                const int nextOff=off+128;
                if(nextOff<count) {
                    const int nextNc=min(128,count-nextOff);
                    auto nextR=b2.AllocTensor<float>(), nextI=b2.AllocTensor<float>();
                    LoadData3DParamsV2Pro xp; xp.channelSize=count; xp.fMatrixCtrl=true;
                    short (&ext)[4]=*reinterpret_cast<short (*)[4]>(&xp.extConfig);
                    ext[0]=nextNc; ext[1]=d; ext[2]=nextOff; ext[3]=0;
                    LoadData(nextR,tile,xp); b2.EnQue(nextR);
                    LoadData(nextI,tile[d*count],xp); b2.EnQue(nextI);
                    prefetchedL0=true;
                }
                // Keep Fixpipe behind the next Cube launch.  The PACO
                // resident tile loops use the same one-slot lookahead so the
                // independent Fixpipe engine can drain the previous result
                // while Cube consumes the current operands.
                if(hasPending) {
                    Scatter(x,pendingR,width,col+pendingOff,pendingNc);
                    Scatter(x[p->kp*width],pendingI,width,col+pendingOff,pendingNc);
                    c0.FreeTensor(pendingR); c0.FreeTensor(pendingI);
                    hasPending=false;
                }
                auto zr=c0.AllocTensor<float>(), zi=c0.AllocTensor<float>();
                MmadParams mm; mm.m=d; mm.n=nc; mm.k=d; mm.cmatrixInitVal=true;
                Mmad(zr,ri,xr,mm); Mmad(zi,ri,xi,mm);
                mm.cmatrixInitVal=false;
                Mmad(zr,rn,xi,mm); Mmad(zi,ri[area],xr,mm);
                c0.EnQue(zr); c0.EnQue(zi);
                pendingR=c0.DeQue<float>(); pendingI=c0.DeQue<float>();
                pendingOff=off; pendingNc=nc; hasPending=true;
                b2.FreeTensor(xr); b2.FreeTensor(xi);
            }
            if(hasPending) {
                Scatter(x,pendingR,width,col+pendingOff,pendingNc);
                Scatter(x[p->kp*width],pendingI,width,col+pendingOff,pendingNc);
                c0.FreeTensor(pendingR); c0.FreeTensor(pendingI);
            }
            b1.FreeTensor(tile);
        }
    }
public:
    __aicore__ inline ComplexBlockCube(Plan plan):p(plan) {
        pipe.InitBuffer(a1,2,131072); pipe.InitBuffer(b1,2,131072);
        pipe.InitBuffer(a2,2,32768); pipe.InitBuffer(b2,2,32768);
        pipe.InitBuffer(c0,2,65536);
        b=Global<float>(p->b); v=Global<float>(p->v); scratch=Global<float>(p->scratch);
        rowVersions=Global<int64_t>(p->rowVersions); pairCache=Global<int64_t>(p->pairCache);
        lanes=Global<int64_t>(p->lanes);
        SetHF32Mode(false);
    }
    __aicore__ inline void SetCoarse(bool enabled) { coarse=enabled; }
    __aicore__ inline int64_t Skipped() const { return skipped; }
    __aicore__ inline void WaitRows(int pair,int round,int64_t epoch) {
        Pair(pair,round,p->kp/block);
        WaitEpoch(rowVersions,row0/block*8+1,epoch);
        WaitEpoch(rowVersions,row1/block*8+1,epoch);
    }
    __aicore__ inline void PublishRows(int pair,int round,int64_t epoch) {
        Pair(pair,round,p->kp/block);
        // ApplyJob drains both B and V Fixpipe consumers before this release.
        Write(rowVersions,row0/block*8+1,epoch);
        Write(rowVersions,row1/block*8+1,epoch);
    }
    __aicore__ inline void GramJob(int pair,int round,bool checkOnly) {
        const int nb=p->kp/block;
        Pair(pair,round,nb);
        if(SkipPair(pair,round,nb,checkOnly)) return;
        auto g=scratch[pair*6*area];
        // Reduced mantissa is confined to coarse Gram construction.
        // The complete Gram drains before restoring FP32 for B/V Apply.
        SetHF32Mode(coarse && (p->reserved2&4u));
        GramFused(g);
        PipeBarrier<PIPE_ALL>();
        SetHF32Mode(false);
    }
    __aicore__ inline void Gram(int round,bool checkOnly=false) {
        for(int pair=GetBlockIdx();pair<p->kp/64;pair+=p->cores) GramJob(pair,round,checkOnly);
    }
    __aicore__ inline void ApplyJob(int pair,int round) {
        const int nb=p->kp/block;
        Pair(pair,round,nb);
        const int64_t flag=Read(lanes,(2*p->cores+pair)*8);
        if(flag<0) return;
        auto r=scratch[(pair*6+3)*area];
        if(flag>0) {
            static constexpr uint8_t pad[4]{};
            SetFmatrix(1,d,pad,FmatrixMode::FMATRIX_RIGHT);
            SetFmatrix(1,d,pad,FmatrixMode::FMATRIX_LEFT);
            auto r1=a1.AllocTensor<float>();
            Nd2NzParams cp;
            cp.ndNum=1; cp.nValue=d; cp.dValue=d; cp.srcDValue=d;
            cp.dstNzC0Stride=d; cp.dstNzNStride=1;
            for(int part=0;part<3;++part) DataCopy(r1[part*area],r[part*area],cp);
            a1.EnQue(r1); r1=a1.DeQue<float>();
            auto ri=a2.AllocTensor<float>();
            auto rn=a2.AllocTensor<float>();
            LoadData3DParamsV2Pro rp; rp.channelSize=d; rp.extConfig=(uint64_t(d)<<16)|d;
            LoadData(ri,r1,rp); LoadData(ri[area],r1[area],rp); a2.EnQue(ri);
            LoadData(rn,r1[2*area],rp); a2.EnQue(rn);
            ri=a2.DeQue<float>(); rn=a2.DeQue<float>();
            ApplyMatrixResident(b,p->hp,ri,rn);
            ApplyMatrixResident(v,p->kp,ri,rn);
            a2.FreeTensor(ri); a2.FreeTensor(rn); a1.FreeTensor(r1);
        }
        PipeBarrier<PIPE_ALL>();
        if(!p->pairCache) return;
        const int lo=min(row0,row1)/block*8, hi=max(row0,row1)/block*8;
        const int64_t va=Read(rowVersions,lo), vb=Read(rowVersions,hi);
        const int64_t na=flag>0?va+1:va, nbv=flag>0?vb+1:vb;
        if(flag>0) { Write(rowVersions,lo,na); Write(rowVersions,hi,nbv); }
        // A changed pair needs another local check. Only an unchanged
        // check certifies the current versions for this rotation mode.
        if(flag==0) {
            const int64_t stamp=(na&0xffffffffLL)|((nbv&0xffffffffLL)<<32);
            const int index=CacheIndex(nb);
            Write(pairCache,index,stamp);
            Write(pairCache,index+1,(round==0?1:2)+(coarse?4:0));
        }
    }
    __aicore__ inline void Apply(int round) {
        for(int pair=GetBlockIdx();pair<p->kp/64;pair+=p->cores) ApplyJob(pair,round);
    }
};
}
#endif
