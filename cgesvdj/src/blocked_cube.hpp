#pragma once
#include "../../svd_pairs.hpp"
// Queue and NZ/L0 transfer patterns adapted from the validated
// paco-mixed-only/src/paco_gemm.hpp FP32 resident paired kernels.
#ifdef __DAV_C220_CUBE__
namespace cgesvdj {
template<class T> class ComplexBlockCube {
    TPipe pipe;
    TQue<TPosition::A1,2> a1;
    TQue<TPosition::B1,2> b1;
    TQue<TPosition::A2,2> a2;
    TQue<TPosition::B2,2> b2;
    TQue<TPosition::CO1,2> c0;
    Plan p;
    GlobalTensor<T> b,v;
    GlobalTensor<float> scratch;
    GlobalTensor<int64_t> rowVersions,pairCache,lanes;
    int row0,row1;
    int64_t skipped=0;
    bool coarse=false;
    bool needV=true;
    bool leftFmatrixConfigured=false;
    static constexpr int d=64, block=32, area=d*d, nz=32/sizeof(T);
    // The same encoded matching is used for wait, Gram, Apply and
    // publication. A padding request has real owners and an idle payload.
    __aicore__ inline bool Pair(int pair,int round,int nb) {
        if(p->reserved2&kLargePipeline) {
            const auto task=svd_pairs::Large(pair,round,nb,p->reserved2&kCompactBand);
            row0=task.a*block; row1=task.b*block;
            return task.padding;
        } else if(p->bandPasses && (nb&(nb-1))==0) {
            const int mask=round+1,low=mask&-mask;
            const int x=pair+(pair&-low);
            row0=x*block; row1=(x^mask)*block;
        } else {
            row0=(pair==0?nb-1:(round+pair)%(nb-1))*block;
            row1=(pair==0?round:(round+nb-1-pair)%(nb-1))*block;
        }
        return false;
    }
    __aicore__ inline int CacheIndex(int nb) const {
        const int lo=min(row0,row1)/block, hi=max(row0,row1)/block;
        return (lo*nb+hi)*8;
    }
    __aicore__ inline bool SkipPair(int pair,int round,int nb,bool checkOnly) {
        if(!p->pairCache) return false;
        const int lo=min(row0,row1)/block*8, hi=max(row0,row1)/block*8;
        const int index=CacheIndex(nb);
        // The stamp and certificate occupy one private cache line. Acquire
        // it once, and only read both row versions for a usable certificate.
        const int64_t certificate=Read(pairCache,index+1);
        const int64_t mode=certificate&3;
        bool skip=false;
        if((certificate>>2)==int(coarse) && (mode==1 || (mode==2 && round>0 && !checkOnly))) {
            // Under pipeline==2, WaitRows/RowsReady just invalidated both row
            // cache lines (version, epoch, diagonal-valid share one 64B line).
            const int64_t a=p->pipeline==2?rowVersions.GetValue(lo):Read(rowVersions,lo);
            const int64_t b=p->pipeline==2?rowVersions.GetValue(hi):Read(rowVersions,hi);
            const int64_t stamp=(a&0xffffffffLL)|((b&0xffffffffLL)<<32);
            skip=pairCache.GetValue(index)==stamp;
        }
        if(skip) ++skipped;
        if(!(p->reserved2&kLargePipeline)) Write(lanes,(2*p->cores+pair)*8,skip?-1:0);
        return skip;
    }
    __aicore__ inline void CopyPair(LocalTensor<T> dst,GlobalTensor<T> src,
                                   int width,int col,int count) {
        Nd2NzParams cp;
        cp.ndNum=1; cp.nValue=block; cp.dValue=count;
        cp.srcDValue=width; cp.dstNzC0Stride=d; cp.dstNzNStride=1;
        DataCopy(dst,src[row0*width+col],cp);
        DataCopy(dst[block*nz],src[row1*width+col],cp);
    }
    // Only X Y^H is missing. Keep the two 32-row operands contiguous in L1.
    // Two mixed products have different signs and are subtracted on AIV.
    // The 3 planes fit in one CO1 allocation and in the dead Gram scratch.
    __aicore__ inline void FetchCross(LocalTensor<T> dst,int row,int k,int width) {
        Nd2NzParams cp;
        cp.ndNum=1; cp.nValue=block; cp.dValue=width;
        cp.srcDValue=p->hp; cp.dstNzC0Stride=block; cp.dstNzNStride=1;
        const int at=row*p->hp+k;
        DataCopy(dst,b[at],cp);
        DataCopy(dst[block*width],b[at+p->kp*p->hp],cp);
    }
    __aicore__ inline void GramCross(GlobalTensor<float> out) {
        static constexpr uint8_t pad[4]{};
        constexpr int step=block*block, tileK=512,innerK=256;
        auto acc=c0.AllocTensor<float>();
        SetFmatrix(1,tileK,pad,FmatrixMode::FMATRIX_RIGHT);
        SetFmatrix(1,block,pad,FmatrixMode::FMATRIX_LEFT);
        bool prefetched=false;
        for(int k=0;k<p->hp;k+=tileK) {
            const int nk=min(tileK,p->hp-k);
            if(!prefetched) {
                auto a=a1.AllocTensor<T>(); FetchCross(a,row0,k,nk); a1.EnQue(a);
                auto b0=b1.AllocTensor<T>(); FetchCross(b0,row1,k,nk); b1.EnQue(b0);
            }
            auto x=a1.DeQue<T>(), y=b1.DeQue<T>();
            prefetched=k+tileK<p->hp;
            if(prefetched) {
                const int next=min(tileK,p->hp-k-tileK);
                auto a=a1.AllocTensor<T>(); FetchCross(a,row0,k+tileK,next); a1.EnQue(a);
                auto b0=b1.AllocTensor<T>(); FetchCross(b0,row1,k+tileK,next); b1.EnQue(b0);
            }
            for(int off=0;off<nk;off+=innerK) {
                const int kc=min(innerK,nk-off);
                auto ar=a2.AllocTensor<T>(),ai=a2.AllocTensor<T>();
                auto br=b2.AllocTensor<T>(),bi=b2.AllocTensor<T>();
                LoadData3DParamsV2Pro ap;
                ap.channelSize=nk;
                short (&ext)[4]=*reinterpret_cast<short (*)[4]>(&ap.extConfig);
                ext[0]=kc; ext[1]=block; ext[2]=off; ext[3]=0;
                LoadData2dParams bp;
                bp.startIndex=block*off/(16*nz); bp.repeatTimes=block/16*(kc/nz); bp.srcStride=1;
                LoadData(ar,x,ap); a2.EnQue(ar);
                LoadData(br,y,bp); b2.EnQue(br);
                LoadData(ai,x[block*nk],ap); a2.EnQue(ai);
                LoadData(bi,y[block*nk],bp); b2.EnQue(bi);
                MmadParams mm; mm.m=block; mm.n=block; mm.k=kc; mm.cmatrixInitVal=k==0 && off==0;
                ar=a2.DeQue<T>(); br=b2.DeQue<T>();
                Mmad(acc,ar,br,mm);
                ai=a2.DeQue<T>(); Mmad(acc[step],ai,br,mm); b2.FreeTensor(br);
                bi=b2.DeQue<T>(); Mmad(acc[2*step],ar,bi,mm); a2.FreeTensor(ar);
                mm.cmatrixInitVal=false; Mmad(acc,ai,bi,mm);
                a2.FreeTensor(ai); b2.FreeTensor(bi);
            }
            a1.FreeTensor(x); b1.FreeTensor(y);
        }
        // A 32-row NZ tile has half the L1 pitch of GramFused. Restore
        // the 64-row mode before the next resident rotation or full Gram.
        SetFmatrix(1,d,pad,FmatrixMode::FMATRIX_LEFT);
        leftFmatrixConfigured=true;
        c0.EnQue(acc); acc=c0.DeQue<float>();
        FixpipeParamsV220 fix; fix.mSize=block; fix.nSize=block;
        fix.srcStride=block; fix.dstStride=block;
        Fixpipe(out,acc,fix); Fixpipe(out[step],acc[step],fix);
        Fixpipe(out[2*step],acc[2*step],fix);
        c0.FreeTensor(acc);
    }
    __aicore__ inline void GramFused(GlobalTensor<float> out) {
        static constexpr uint8_t pad[4]{};
        auto real=c0.AllocTensor<float>(), cross=c0.AllocTensor<float>();
        bool prefetched=false;
        // The NZ layout is unchanged across all K tiles of one Gram. Set it
        // once per pair instead of repeating the same control programming for
        // every chunk. Half tiles fit twice as many columns in the same L1/L0.
        constexpr int tileK=131072/(d*sizeof(T)), innerK=32768/(d*sizeof(T));
        SetFmatrix(1,tileK,pad,FmatrixMode::FMATRIX_RIGHT);
        if(!leftFmatrixConfigured) {
            SetFmatrix(1,d,pad,FmatrixMode::FMATRIX_LEFT);
            leftFmatrixConfigured=true;
        }
        for(int k=0;k<p->hp;k+=tileK) {
            const int nk=min(tileK,p->hp-k);
            LocalTensor<T> x,y;
            if(prefetched) {
                y=b1.DeQue<T>();
                x=a1.DeQue<T>();
                prefetched=false;
            } else {
                x=a1.AllocTensor<T>(); CopyPair(x,b,p->hp,k,nk); a1.EnQue(x);
                y=b1.AllocTensor<T>(); CopyPair(y,b[p->kp*p->hp],p->hp,k,nk); b1.EnQue(y);
                x=a1.DeQue<T>(); y=b1.DeQue<T>();
            }
            if(k+tileK<p->hp && min(tileK,p->hp-k-tileK)==nk) {
                auto nextA=a1.AllocTensor<T>(); CopyPair(nextA,b,p->hp,k+tileK,nk); a1.EnQue(nextA);
                auto nextB=b1.AllocTensor<T>(); CopyPair(nextB,b[p->kp*p->hp],p->hp,k+tileK,nk); b1.EnQue(nextB);
                prefetched=true;
            }
            for(int off=0;off<nk;off+=innerK) {
                const int kc=min(innerK,nk-off);
                auto ax=a2.AllocTensor<T>(), ay=a2.AllocTensor<T>();
                LoadData3DParamsV2Pro ap;
                ap.channelSize=nk;
                short (&ext)[4]=*reinterpret_cast<short (*)[4]>(&ap.extConfig);
                ext[0]=kc; ext[1]=d; ext[2]=off; ext[3]=0;
                LoadData(ax,x,ap); a2.EnQue(ax);
                auto bx=b2.AllocTensor<T>(), by=b2.AllocTensor<T>();
                LoadData2dParams bp;
                bp.startIndex=d*off/(16*nz); bp.repeatTimes=d/16*(kc/nz); bp.srcStride=1;
                LoadData(bx,x,bp); b2.EnQue(bx);
                LoadData(ay,y,ap); a2.EnQue(ay);
                LoadData(by,y,bp); b2.EnQue(by);
                // Let Cube start on the real plane while MTE1 loads the imaginary one.
                MmadParams mm; mm.m=d; mm.n=d; mm.k=kc; mm.cmatrixInitVal=k==0 && off==0;
                ax=a2.DeQue<T>(); bx=b2.DeQue<T>();
                Mmad(real,ax,bx,mm); a2.FreeTensor(ax);
                ay=a2.DeQue<T>();
                Mmad(cross,ay,bx,mm); b2.FreeTensor(bx);
                by=b2.DeQue<T>();
                mm.cmatrixInitVal=false; Mmad(real,ay,by,mm);
                a2.FreeTensor(ay); b2.FreeTensor(by);
            }
            a1.FreeTensor(x); b1.FreeTensor(y);
        }
        c0.EnQue(real); c0.EnQue(cross);
        real=c0.DeQue<float>(); cross=c0.DeQue<float>();
        FixpipeParamsV220 fix; fix.mSize=d; fix.nSize=d; fix.srcStride=d; fix.dstStride=d;
        Fixpipe(out,real,fix); Fixpipe(out[2*area],cross,fix);
        c0.FreeTensor(real); c0.FreeTensor(cross);
    }
    __aicore__ inline void CopyComplex(LocalTensor<T> dst,GlobalTensor<T> x,
                                      int width,int col,int count) {
        CopyPair(dst,x,width,col,count);
        CopyPair(dst[d*count],x[p->kp*width],width,col,count);
    }
    __aicore__ inline void Scatter(GlobalTensor<T> dst,LocalTensor<float> out,
                                  int width,int col,int count) {
        FixpipeParamsV220 fix;
        fix.mSize=block; fix.nSize=count; fix.srcStride=d; fix.dstStride=width;
        if constexpr(sizeof(T)==2) fix.quantPre=QuantMode_t::F322F16;
        Fixpipe(dst[row0*width+col],out,fix);
        Fixpipe(dst[row1*width+col],out[block*16],fix);
    }
    // A 64 KiB CO1 slot holds both FP32 planes, even for a full 128-column tile.
    static constexpr int applyCols=128, plane=d*applyCols;
    __aicore__ inline void StoreApply(GlobalTensor<T> x,int width,int col,int count) {
        auto z=c0.DeQue<float>();
        Scatter(x,z,width,col,count);
        Scatter(x[p->kp*width],z[plane],width,col,count);
        c0.FreeTensor(z);
    }
    __aicore__ inline void ApplyMatrixResident(GlobalTensor<T> x,int width,
                                               LocalTensor<T> ri,LocalTensor<T> rn,
                                               bool hasNext=false,GlobalTensor<T> nextX=GlobalTensor<T>(),
                                               int nextWidth=0,bool preloaded=false) {
        bool prefetched=preloaded;
        int pendingCol=0, pendingNc=0;
        constexpr int tileCols=131072/(2*d*sizeof(T));
        for(int col=0;col<width;col+=tileCols) {
            const int count=min(tileCols,width-col);
            LocalTensor<T> tile;
            if(prefetched) { tile=b1.DeQue<T>(); prefetched=false; }
            else {
                tile=b1.AllocTensor<T>(); CopyComplex(tile,x,width,col,count);
                b1.EnQue(tile); tile=b1.DeQue<T>();
            }
            if(col+tileCols<width) {
                auto next=b1.AllocTensor<T>();
                CopyComplex(next,x,width,col+tileCols,min(tileCols,width-col-tileCols)); b1.EnQue(next); prefetched=true;
            } else if(hasNext) {
                auto next=b1.AllocTensor<T>();
                CopyComplex(next,nextX,nextWidth,0,min(tileCols,nextWidth)); b1.EnQue(next);
            }
            for(int off=0;off<count;off+=applyCols) {
                const int nc=min(applyCols,count-off);
                LoadData3DParamsV2Pro xp; xp.channelSize=count; xp.fMatrixCtrl=true;
                short (&ext)[4]=*reinterpret_cast<short (*)[4]>(&xp.extConfig);
                ext[0]=nc; ext[1]=d; ext[2]=off; ext[3]=0;
                auto xr=b2.AllocTensor<T>();
                LoadData(xr,tile,xp); b2.EnQue(xr);
                auto xi=b2.AllocTensor<T>();
                LoadData(xi,tile[d*count],xp); b2.EnQue(xi);
                auto zr=c0.AllocTensor<float>(), zi=zr[plane];
                MmadParams mm; mm.m=d; mm.n=nc; mm.k=d; mm.cmatrixInitVal=true;
                // Execute both Xr products while MTE1 loads Xi into L0B.
                xr=b2.DeQue<T>();
                Mmad(zr,ri,xr,mm);
                Mmad(zi,ri[area],xr,mm);
                b2.FreeTensor(xr);
                mm.cmatrixInitVal=false;
                xi=b2.DeQue<T>();
                Mmad(zr,rn,xi,mm);
                Mmad(zi,ri,xi,mm);
                b2.FreeTensor(xi);
                c0.EnQue(zr);
                // The FIFO's older slot can drain while Cube works on this one.
                // Keep it live across L1 tile boundaries, never across B and V.
                if(pendingNc) StoreApply(x,width,pendingCol,pendingNc);
                pendingCol=col+off; pendingNc=nc;
            }
            b1.FreeTensor(tile);
        }
        if(pendingNc) StoreApply(x,width,pendingCol,pendingNc);
    }
public:
    __aicore__ inline ComplexBlockCube(Plan plan):p(plan) {
        pipe.InitBuffer(a1,2,131072); pipe.InitBuffer(b1,2,131072);
        pipe.InitBuffer(a2,2,32768); pipe.InitBuffer(b2,2,32768);
        pipe.InitBuffer(c0,2,2*plane*sizeof(float));
        // The low precision stage owns only a disposable copy of B in uout.
        b=Global<T>(sizeof(T)==2?p->uout:p->b);
        v=Global<T>(p->v); scratch=Global<float>(p->scratch);
        rowVersions=Global<int64_t>(p->rowVersions); pairCache=Global<int64_t>(p->pairCache);
        lanes=Global<int64_t>(p->lanes);
        SetHF32Mode(false);
    }
    __aicore__ inline void SetCoarse(bool enabled) { coarse=enabled; }
    __aicore__ inline void SetNeedV(bool enabled) { needV=enabled; }
    __aicore__ inline int64_t Skipped() const { return skipped; }
    __aicore__ inline bool RowsReady(int pair,int round,int64_t epoch) {
        Pair(pair,round,p->kp/block);
        return Read(rowVersions,row0/block*8+1)==epoch && Read(rowVersions,row1/block*8+1)==epoch;
    }
    __aicore__ inline void WaitRows(int pair,int round,int64_t epoch) {
        Pair(pair,round,p->kp/block);
        WaitEpoch(rowVersions,row0/block*8+1,epoch);
        WaitEpoch(rowVersions,row1/block*8+1,epoch);
    }
    __aicore__ inline void PublishRows(int pair,int round,int64_t epoch,int state) {
        Pair(pair,round,p->kp/block);
        // The valid bit and epoch live in the same cache line. Unchanged
        // skipped rows retain their previous bits. The two MTE3 diagonal
        // stores have drained before the AIV returned kCached.
        if((p->reserved2&kDiagonal) && state!=kPairSkipped) {
            rowVersions.SetValue(row0/block*8+2,int64_t(state==kCached));
            rowVersions.SetValue(row1/block*8+2,int64_t(state==kCached));
        }
        // ApplyJob drains both B and V Fixpipe consumers before this release.
        Write(rowVersions,row0/block*8+1,epoch);
        Write(rowVersions,row1/block*8+1,epoch);
    }
    __aicore__ inline int GramJob(int pair,int round,bool checkOnly) {
        const int nb=p->kp/block;
        if(Pair(pair,round,nb)) {
            ++skipped;
            return kPairSkipped;
        }
        // Remote blocks skipped in the coarse prefix receive no cache
        // certificate. Every fine sweep visits all physical block pairs.
        if(coarse && p->coarseRadius && abs(row1-row0)>int(p->coarseRadius)*block) {
            ++skipped;
            return kPairSkipped;
        }
        if(SkipPair(pair,round,nb,checkOnly)) return kPairSkipped;
        auto g=scratch[pair*6*area];
        int request=0;
        if constexpr(sizeof(T)==4) {
            if((p->reserved2&kDiagonal) && !coarse) {
                const int64_t d0=p->pipeline==2?rowVersions.GetValue(row0/block*8+2):Read(rowVersions,row0/block*8+2);
                const int64_t d1=p->pipeline==2?rowVersions.GetValue(row1/block*8+2):Read(rowVersions,row1/block*8+2);
                if(d0 && d1) {
                    GramCross(g);
                    PipeBarrier<PIPE_ALL>();
                    return kCrossGram;
                }
                request=kSaveDiagonal;
            }
        }
        // Reduced mantissa is confined to coarse Gram construction.
        // The complete Gram drains before restoring FP32 for B/V Apply.
        if constexpr(sizeof(T)==4) SetHF32Mode(coarse && (p->reserved2&4u));
        GramFused(g);
        PipeBarrier<PIPE_ALL>();
        SetHF32Mode(false);
        return request;
    }
    __aicore__ inline void Gram(int round,bool checkOnly=false) {
        for(int pair=GetBlockIdx();pair<p->kp/64;pair+=p->cores) GramJob(pair,round,checkOnly);
    }
    __aicore__ inline void ApplyJob(int pair,int round,int state=0) {
        const int nb=p->kp/block;
        Pair(pair,round,nb);
        const int64_t flag=(p->reserved2&kLargePipeline)?state:Read(lanes,(2*p->cores+pair)*8);
        if(flag<0) return;
        auto r=Global<T>(p->scratch)[(pair*6+3)*area*(4/sizeof(T))];
        if(flag>0) {
            static constexpr uint8_t pad[4]{};
            SetFmatrix(1,d,pad,FmatrixMode::FMATRIX_RIGHT);
            auto r1=a1.AllocTensor<T>();
            Nd2NzParams cp;
            cp.ndNum=1; cp.nValue=d; cp.dValue=d; cp.srcDValue=d;
            cp.dstNzC0Stride=d; cp.dstNzNStride=1;
            for(int part=0;part<3;++part) DataCopy(r1[part*area],r[part*area],cp);
            a1.EnQue(r1); r1=a1.DeQue<T>();
            auto ri=a2.AllocTensor<T>();
            auto rn=a2.AllocTensor<T>();
            LoadData3DParamsV2Pro rp; rp.channelSize=d; rp.extConfig=(uint64_t(d)<<16)|d;
            LoadData(ri,r1,rp); LoadData(ri[area],r1[area],rp); a2.EnQue(ri);
            LoadData(rn,r1[2*area],rp); a2.EnQue(rn);
            ri=a2.DeQue<T>(); rn=a2.DeQue<T>();
            const bool applyV=(sizeof(T)==4) && needV;
            ApplyMatrixResident(b,p->hp,ri,rn,applyV,v,p->kp,false);
            if constexpr(sizeof(T)==4) {
                if(needV) ApplyMatrixResident(v,p->kp,ri,rn,false,v,0,true);
            }
            a2.FreeTensor(ri); a2.FreeTensor(rn); a1.FreeTensor(r1);
            PipeBarrier<PIPE_ALL>();
        }
        if(!p->pairCache) return;
        const int lo=min(row0,row1)/block*8, hi=max(row0,row1)/block*8;
        const bool owned=p->pipeline==2;
        const int64_t va=owned?rowVersions.GetValue(lo):Read(rowVersions,lo);
        const int64_t vb=owned?rowVersions.GetValue(hi):Read(rowVersions,hi);
        const int64_t na=flag>0?va+1:va, nbv=flag>0?vb+1:vb;
        if(flag>0) {
            if(owned) {
                // PublishRows immediately flushes both 64-byte row cache lines.
                rowVersions.SetValue(lo,na);
                rowVersions.SetValue(hi,nbv);
            } else {
                Write(rowVersions,lo,na);
                Write(rowVersions,hi,nbv);
            }
        }
        // A changed pair needs another local check. Only an unchanged
        // check certifies the current versions for this rotation mode.
        if(flag==0) {
            const int64_t stamp=(na&0xffffffffLL)|((nbv&0xffffffffLL)<<32);
            const int index=CacheIndex(nb);
            pairCache.SetValue(index,stamp);
            Write(pairCache,index+1,(round==0?1:2)+(coarse?4:0));
        }
    }
    __aicore__ inline void Apply(int round) {
        for(int pair=GetBlockIdx();pair<p->kp/64;pair+=p->cores) ApplyJob(pair,round);
    }
};
}
#endif
