#include "kernel_operator.h"
#include "micro_batch_policy.hpp"

// Single-AIV specialization of the row waves and Jacobi ring used by
// BatchedGesvdj. At orders <=32 the default recomputes Q*A with
// compensation before Jacobi. Order 64 consumes the original pipeline's
// compensated square factor and returns its ordered left transform as Q^T.
using namespace AscendC;
#ifdef __DAV_C220_VEC__
namespace {
template<int N> class MicroJacobi {
    static_assert(N==8 || N==16 || N==24 || N==32 || N==64);
    static constexpr int nn=N*N, pairs=N/2, pitch=N==64?32:16;
    // Only N=64 consumes an already projected square matrix. Its row
    // panels need 8192 FP32 elements each, followed by parameters and scratch.
    static constexpr int fieldsAt=N==64?16384:5312, masksAt=N==64?17024:6208,
        indexAt=N==64?17152:6400, offsetsAt=N==64?17280:6656, tempAt=N==64?17408:8192,
        matrixAt=N==64?22272:10240, tailAt=N==64?37056:15104, doneAt=N==64?38784:16384;
    static_assert(fieldsAt+16*pitch<=masksAt && masksAt+32<=indexAt);
    static_assert(indexAt+128<=offsetsAt && offsetsAt+N<=tempAt);
    static_assert(tempAt+nn+8*N<=matrixAt);
    static_assert(tempAt+3*nn/2+3*pairs*8<=tailAt);
    static_assert(tempAt+3*nn+4*N+3*((nn/2+63)/64*64)<=tailAt);
    static_assert(tailAt+(nn/2+31)/32<=doneAt);
    static_assert(matrixAt+(N==64?4:5)*nn<=doneAt && doneAt+8<=(N==64?152:96)*256);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    LocalTensor<float> u;
    int s2v,v2s,m2v,v2m3,s2m3,m3s;
    // One participating AIV. Publish each independent set of vector
    // producers before dependent instructions or reuse of the same UB range.
    __aicore__ inline void VectorReady() {
#if SVD_MICRO_MANUAL
        PipeBarrier<PIPE_V>();
#endif
    }
    __aicore__ inline void ScalarReads() {
        SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
    }
    __aicore__ inline void VectorReads() {
        SetFlag<HardEvent::S_V>(s2v); WaitFlag<HardEvent::S_V>(s2v);
    }
    __aicore__ inline void Store(GM_ADDR out,LocalTensor<float> src,int count) {
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out));
        DataCopy(dst,src,count);
    }
    __aicore__ inline void Indices(LocalTensor<float> norm,LocalTensor<uint32_t> order) {
        // Sort32 sees up to two runs. The temporaries are free between
        // the norm reduction and the first use of broadcast coefficients.
        // Preserve stable ties even if the sort primitive reorders equals.
        if constexpr(N>=24) {
            constexpr int count=N==64?64:32;
            static_assert(tempAt+6*count<=matrixAt);
            auto keys=u[tempAt];
            auto ids=keys[count].template ReinterpretCast<uint32_t>();
            auto records=keys[2*count], merged=records[2*count];
            for(int i=0;i<count;++i) ids.SetValue(i,i);
            VectorReads();
            Copy(keys,norm,uint64_t(N),1,{1,1,8,8});
            if constexpr(count>N) Duplicate(keys[N],-1.f,count-N);
            VectorReady();
            Sort32<float>(records,keys,ids,count/32);
            VectorReady();
            if constexpr(N==64) {
                LocalTensor<float> second=records[64];
                MrgSortSrcList<float> runs(records,second,records,records);
                uint16_t lengths[4]={32,32,0,0};
                uint32_t counts[4]={};
                MrgSort<float,false>(merged,runs,lengths,counts,3,1);
                VectorReady();
                Extract<float>(keys,order,merged,2);
            } else Extract<float>(keys,order,records,1);
            ScalarReads();
            bool unique=true;
            for(int i=1;i<N;++i) {
                if(!(keys.GetValue(i-1)>keys.GetValue(i))) {
                    unique=false;
                    break;
                }
            }
            if(unique) return;
        }
        // Ascending original row number breaks exact ties.
        for(int i=0;i<N;++i) {
            int j=i;
            const float x=norm.GetValue(i);
            while(j>0 && norm.GetValue(order.GetValue(j-1))<x) {
                order.SetValue(j,order.GetValue(j-1));
                --j;
            }
            order.SetValue(j,i);
        }
    }
    // All inputs are consecutive, full rows. BlockReduceSum first
    // reduces each 32-byte chunk. Consecutive chunk sums belonging to
    // one row then fold into a single FP32 value without row padding.
    template<int rows>
    __aicore__ inline void RowSums(LocalTensor<float> dst,LocalTensor<float> src,
                                  LocalTensor<float> tmp) {
        if constexpr (N==64) {
            static_assert(rows%8==0);
            BlockReduceSum(tmp,src,rows,64,1,1,8);
            VectorReady();
            BlockReduceSum(dst,tmp,rows/8,64,1,1,8);
        } else if constexpr (N==32) {
            static_assert(rows%16==0 && rows<=48);
            auto halves=tmp[4*rows];
            BlockReduceSum(tmp,src,rows/2,64,1,1,8);
            VectorReady();
            PairReduceSum(halves,tmp,rows/16,64,1,1,8);
            VectorReady();
            if constexpr(rows>=32) PairReduceSum(dst,halves,1,64,1,1,8);
            if constexpr(rows%32) PairReduceSum(dst[rows-16],halves[2*(rows-16)],1,32,1,1,8);
        } else if constexpr(N==16) {
            static_assert(rows==16);
            BlockReduceSum(tmp,src,4,64,1,1,8);
            VectorReady();
            PairReduceSum(dst,tmp,1,32,1,1,8);
        } else if constexpr(N==8) {
            static_assert(rows==8);
            BlockReduceSum(dst,src,1,64,1,1,8);
        } else {
            WholeReduceSum(dst,src,N,rows,1,1,N/8);
        }
    }
    template<int G=1>
    __aicore__ inline void Precondition(bool sorted) {
        // A row of G consecutive matrices is interleaved only along
        // the vector dimension. The Householder-free QR pivots never
        // read a column belonging to another member.
        constexpr int width=G*N, plane=G*nn, stride=G==1?128:width>64?512:256;
        constexpr bool wide=width>64;
        static_assert(width<=128 && plane<=4096 && G>=1);
        auto a=u, b=u[G==1?1024:wide?4096:2048], temp=u[G==1?3136:wide?12288:6144], x=u[G==1?5312:wide?20480:10240], y=x[64], inv=x[128];
        auto cs=x[192], sn=x[256], neg=x[320], one=x[384];
        // Compare the live lanes only. The threshold and zero vector
        // occupy the former mask region until the final QR wave.
        auto zero=u[G==1?masksAt:wide?20992:10752], tiny=zero[64];
        static_assert(masksAt+128<=indexAt);
        Duplicate(zero,0.f,64);
        Duplicate(tiny,1.e-17f,64);
        auto idx=u[G==1?6400:wide?21120:11008].template ReinterpretCast<uint32_t>();
        auto order=idx[64];
        auto coeff=u[G==1?8192:wide?21248:11520];
        Duplicate(b,0.f,2*plane);
        Duplicate(one,1.f,64);
        Duplicate(x,0.f,128);
        Duplicate(cs,0.f,128);
        if(G==1 && sorted) {
            Mul(temp,a,a,nn);
            VectorReady();
            RowSums<N>(inv,temp,temp[nn]);
        }
        ScalarReads();
        if(G==1 && sorted) Indices(inv,order);
        for(int i=0;i<pairs*G;++i) idx.SetValue(i,4u*(i*2*N+i/G));
        for(int i=0;i<N;++i) {
            const int row=sorted?order.GetValue(i):i;
            const int dst=(i/2+(i%2)*pairs)*2*N;
            for(int g=0;g<G;++g) b.SetValue(dst*G+2*N*g+N+row,1.f);
        }
        VectorReads();
        if(G==1 && sorted) {
            for(int i=0;i<N;++i)
                Copy(b[(i/2+(i%2)*pairs)*2*N],a[order.GetValue(i)*N],uint64_t(N),1,{1,1,8,8});
        } else {
            for(int side=0;side<2;++side) for(int g=0;g<G;++g)
                Copy(b[side*plane+2*g*N],a[side*width+g*N],uint64_t(N),pairs,{1,1,width/4,width/4});
        }
        VectorReady();  // All initial row copies precede the first pivot loads.
        const BinaryRepeatParams wave{1,1,0,N/4,N/4,1};
        for(int t=0;t<2*N-3;++t) {
            int first=max(0,t-N+2), row=N-2-t+2*first, cnt=t/2+1-first;
            cnt*=G;
            auto top=b[(t%2)*plane+row/2*2*N*G];
            auto bot=b[(1-t%2)*plane+(row+1)/2*2*N*G];
            Gather(x,top,idx,first*4,cnt);
            Gather(y,bot,idx,first*4,cnt);
            const uint64_t maskWave=cnt;
            const UnaryRepeatParams un{1,1,8,8};
            const BinaryRepeatParams bin{1,1,1,8,8,8};
            auto safe=x[448], lower=temp[G==1?1024:wide?4096:2048];
            VectorReady();
            Muls(x,x,0x1p40f,maskWave,1,un);
            Muls(y,y,0x1p40f,maskWave,1,un);
            VectorReady();
            Mul(inv,x,x,maskWave,1,bin);
            VectorReady();
            MulAddDst(inv,y,y,maskWave,1,bin);
            VectorReady();
            Sqrt(inv,inv,maskWave,1,un);
            VectorReady();
            Compare(inv,tiny,CMPMODE::GT,maskWave,bin);
            Maxs(safe,inv,1e-17f,maskWave,1,un);
            VectorReady();
            Div(inv,one,safe,maskWave,1,bin);
            VectorReady();
            Mul(cs,x,inv,maskWave,1,bin);
            Mul(sn,y,inv,maskWave,1,bin);
            VectorReady();
            Select<float,SELMODE::VSEL_CMPMASK_SPR>(cs,cs,one,1,bin);
            Select<float,SELMODE::VSEL_CMPMASK_SPR>(sn,sn,zero,1,bin);
            VectorReady();
            Muls(neg,sn,-1.f,maskWave,1,un);
            Brcb(coeff,cs,(cnt+7)/8,{1,8});
            Brcb(coeff[stride],sn,(cnt+7)/8,{1,8});
            VectorReady();
            Brcb(coeff[2*stride],neg,(cnt+7)/8,{1,8});
            Mul(temp,top,coeff,uint64_t(2*N),cnt,wave);
            Mul(lower,bot,coeff,uint64_t(2*N),cnt,wave);
            VectorReady();
            MulAddDst(temp,bot,coeff[stride],uint64_t(2*N),cnt,wave);
            MulAddDst(lower,top,coeff[2*stride],uint64_t(2*N),cnt,wave);
            VectorReady();
            Copy(top,temp,uint64_t(2*N),cnt,{1,1,N/4,N/4});
            Copy(bot,lower,uint64_t(2*N),cnt,{1,1,N/4,N/4});
            VectorReady();
        }
    }

    __aicore__ inline void Split(LocalTensor<float> a,LocalTensor<float> hi,
                                  LocalTensor<float> lo,LocalTensor<float> tmp,int count) {
        Muls(tmp,a,4097.f,count);
        VectorReady();
        Sub(hi,tmp,a,count);
        VectorReady();
        Sub(hi,tmp,hi,count);
        VectorReady();
        Sub(lo,a,hi,count);
    }
    template<int G=1,bool preload=false>
    __aicore__ inline void Refresh() {
        // Vectorize all N^2 output entries across each outer product. Dekker
        // TwoProduct plus TwoSum recovers the small directions lost by QR.
        constexpr int t=N*G, plane=nn*G, base=G==1?15360:16384;
        auto a=u,b=u[G==1?1024:2048],sum=u[G==1?3136:2048];
        auto ah=u[G==1?8192:6144],al=ah[plane],qt=u[10240],qh=qt[plane],ql=qh[plane];
        auto offsets=u[G==1?13312:34816].template ReinterpretCast<uint32_t>();
        auto scalars=u[G==1?13504:35008],coeff=u[G==1?13696:35200];
        constexpr int blocks=G==1?1:N/8;
        auto hi=coeff[8*t*blocks],lo=hi[8*t*blocks];
        auto prod=u[base],err=prod[plane],v=err[plane],w=v[plane],add=w[plane],correction=add[plane];
        if constexpr(!preload) Copy(qt,b[N],uint64_t(N),t,{1,1,N/8,N/4});
        VectorReady();
        Split(qt,qh,ql,v,plane);
        Split(a,ah,al,v,plane);
        Duplicate(sum,0.f,plane);
        Duplicate(correction,0.f,plane);
        for(int i=0;i<3*t;++i) offsets.SetValue(i,4u*i*N);
        if constexpr(G==1) {
            auto index=u[6656].ReinterpretCast<uint32_t>();
            for(int i=0;i<N;++i) index.SetValue(i,i*4);
        }
        VectorReads();
        VectorReady();
        const BinaryRepeatParams outer{1,1,uint8_t(G==1?0:1),t/8,0,uint8_t(G==1?1:t/8)};
        const BinaryRepeatParams full{1,1,1,8,8,8};
        auto ll=correction[plane], dif=ll[plane], residual=dif[plane];
        static_assert(base+9*plane<=(G==1?24576:34816));
        static_assert(G==1 || (10240+3*plane<=base && 34816+3*t<=35008 &&
                               35008+3*t<=35200 && 35200+3*plane<=41472));
        for(int k=0;k<N;++k) {
            Gather(scalars,qt,offsets,k*4,3*t);
            VectorReady();
            for(int i=0;i<blocks;++i) Brcb(coeff[8*i],scalars,3*t/8,{blocks,8*blocks});
            VectorReady();
            Mul(prod,a[k*t],coeff,uint64_t(t),N,outer);
            Mul(err,ah[k*t],hi,uint64_t(t),N,outer);
            Mul(v,ah[k*t],lo,uint64_t(t),N,outer);
            Mul(w,al[k*t],hi,uint64_t(t),N,outer);
            Mul(ll,al[k*t],lo,uint64_t(t),N,outer);
            VectorReady();
            Sub(err,err,prod,uint64_t(64),plane/64,full);
            Add(add,sum,prod,uint64_t(64),plane/64,full);
            VectorReady();
            Add(err,err,v,uint64_t(64),plane/64,full);
            Sub(dif,add,sum,uint64_t(64),plane/64,full);
            VectorReady();
            Add(err,err,w,uint64_t(64),plane/64,full);
            Sub(v,add,dif,uint64_t(64),plane/64,full);
            Sub(residual,prod,dif,uint64_t(64),plane/64,full);
            VectorReady();
            Add(err,err,ll,uint64_t(64),plane/64,full);
            Sub(w,sum,v,uint64_t(64),plane/64,full);
            VectorReady();
            Add(v,w,residual,uint64_t(64),plane/64,full);
            Copy(sum,add,uint64_t(N),t,{1,1,N/8,N/8});
            VectorReady();
            Add(err,err,v,uint64_t(64),plane/64,full);
            VectorReady();
            Add(correction,correction,err,uint64_t(64),plane/64,full);
            VectorReady();
        }
        Add(sum,sum,correction,uint64_t(64),plane/64,full);
        VectorReady();
    }

    template<int Slots=pitch,bool reuse=false>
    __aicore__ inline void Angles(float tol,int len) {
        const uint64_t mask=Slots;
        const UnaryRepeatParams un{1,1,Slots/8,Slots/8};
        const BinaryRepeatParams bin{1,1,1,Slots/8,Slots/8,Slots/8};
        auto a=u[fieldsAt], b=a[Slots], c=b[Slots], d=c[Slots], ad=d[Slots], ac=ad[Slots];
        auto limit=ac[Slots], h=limit[Slots], v=h[Slots], den=v[Slots], t=den[Slots];
        auto cs=t[Slots],sn=cs[Slots],one=sn[Slots],sums=one[Slots],active=sums[Slots];
        // A dense round compares at most 64 independent pairs and can
        // keep its predicate in the AIV CMPMASK through both selects.
        auto zero=u[Slots>32?indexAt-64:masksAt];
        Mul(limit,a,b,mask,1,bin);
        Sub(d,b,a,mask,1,bin);
        Muls(v,c,0x1p40f,mask,1,un);
        Abs(ac,c,mask,1,un);
        VectorReady();
        Sqrt(limit,limit,mask,1,un);
        Muls(d,d,0x1p39f,mask,1,un);
        Mul(h,v,v,mask,1,bin);
        Muls(t,v,-1.f,mask,1,un);
        VectorReady();
        Muls(limit,limit,tol,mask,1,un);
        MulAddDst(h,d,d,mask,1,bin);
        Abs(ad,d,mask,1,un);
        Compare(d,zero,CMPMODE::GE,mask,bin);
        VectorReady();
        Adds(limit,limit,1e-30f,mask,1,un);
        Sqrt(h,h,mask,1,un);
        Select<float,SELMODE::VSEL_CMPMASK_SPR>(v,v,t,1,bin);
        VectorReady();
        Add(den,ad,h,mask,1,bin);
        Compare(ac,limit,CMPMODE::GT,mask,bin);
        VectorReady();
        Maxs(den,den,1e-30f*0x1p40f,mask,1,un);
        Select<float,SELMODE::VSEL_CMPMASK_SPR>(v,v,zero,1,bin);
        Select<float,SELMODE::VSEL_CMPMASK_SPR>(active,one,zero,1,bin);
        VectorReady();
        Div(d,v,den,mask,1,bin);
        Add(sums,sums,active,mask,1,bin);
        VectorReady();
        // cs = 1 - t^2 / (1 + t^2 + sqrt(1+t^2)). Avoid the
        // accumulation of rounded-to-one cosines at small tangents.
        // The new norms can retire in parallel with the stable cosine.
        auto after=u[tempAt];
        if constexpr(reuse) Mul(limit,d,c,mask,1,bin);
        Mul(ac,d,d,mask,1,bin);
        Muls(v,d,-1.f,mask,1,un);
        VectorReady();
        if constexpr(reuse) {
            Sub(after,a,limit,mask,1,bin);
            Add(after[Slots],b,limit,mask,1,bin);
        }
        Adds(ad,ac,1.f,mask,1,un);
        VectorReady();
        if constexpr(reuse) Maxs(after,after,0.f,2*Slots);
        Sqrt(h,ad,mask,1,un);
        VectorReady();
        if constexpr(reuse) {
            auto normMap=u[offsetsAt+12*Slots].template ReinterpretCast<uint32_t>();
            Gather(a,after,normMap,0,2*Slots);
        }
        Add(den,h,ad,mask,1,bin);
        VectorReady();
        Div(h,ac,den,mask,1,bin);
        VectorReady();
        Sub(cs,one,h,mask,1,bin);
        VectorReady();
        Mul(sn,cs,d,mask,1,bin);
        Mul(t,cs,v,mask,1,bin);
        VectorReady();
        if constexpr (N==64) if (len==128) {
            // A row contains both B and its 64-column left transform.
            // Give consecutive repeats the same coefficient (two disjoint
            // 32-byte blocks). Each broadcast only reads [ -s | c | s ].
            Brcb(u[tempAt],t,3*Slots/8,{2,16});
            Brcb(u[tempAt+8],t,3*Slots/8,{2,16});
            VectorReady();
            return;
        }
        Brcb(u[tempAt],t,3*Slots/8,{1,8});
        VectorReady();
    }
    template<int parts,int G=1>
    __aicore__ inline void RotateSegment(LocalTensor<float> x, LocalTensor<float> out,int len) {
        const uint64_t width=N==64?64:len;
        const uint8_t step=width/8;
        const BinaryRepeatParams r{1,1,0,step,step,1};
        constexpr int stride=8*parts, slots=G==1?pitch:pairs*G;
        auto neg=u[tempAt], cs=neg[stride*slots],sn=cs[stride*slots];
        auto y=x[pairs*G*len], other=out[pairs*G*len];
        constexpr int last=(pairs-1)*G;
        // Fix the first row and rotate the other N-1 in a closed ring.
        // x' = c*x - s*y, y' = c*y + s*x.
        Mul(out[last*len],y[last*len],cs[last*stride],width,G*parts,r);
        Mul(other[G*len],y,cs,width,last*parts,r);
        Mul(out,x,cs,width,G*parts,r);
        Mul(other,x[G*len],cs[G*stride],width,G*parts,r);
        Mul(out[G*len],x[2*G*len],cs[2*G*stride],width,(last-G)*parts,r);
        // Both products have disjoint destinations. Only the final
        // panel sum waits on them. After the ring starts, the initial
        // Q below tailAt is dead until Finish materializes new rows.
        static_assert(tempAt+3*stride*slots+2*nn*G<=(G==1?tailAt:20480));
        auto tmp=u[tempAt+3*stride*slots], rhs=tmp[pairs*G*len];
        Mul(tmp[last*len],x[last*len],sn[last*stride],width,G*parts,r);
        Mul(rhs[G*len],x,sn,width,last*parts,r);
        Mul(tmp,y,neg,width,G*parts,r);
        Mul(rhs,y[G*len],neg[G*stride],width,G*parts,r);
        Mul(tmp[G*len],y[2*G*len],neg[2*G*stride],width,(last-G)*parts,r);
        VectorReady();
        Add(out,out,tmp,len*N*G);
        VectorReady();
    }
    __aicore__ inline void Rotate(LocalTensor<float> x,LocalTensor<float> out,int len) {
        if constexpr(N==64) if(len==128) {
            RotateSegment<2>(x,out,len);
            return;
        }
        RotateSegment<1>(x,out,len);
    }
    // Check all cyclic distances. Rows i and i+delta use the exact same
    // row reduction and threshold as the dense ring. The farthest pair
    // appears twice. A 64-bit ownership mask admits it at most once.
    __aicore__ inline int Tail(LocalTensor<float> src,int len,float tol,int budget) {
        constexpr int count=nn/2, padded=(count+63)/64*64;
        auto b=u[tempAt],prod=b[2*nn],norm=prod[nn];
        auto dots=norm[2*N],bounds=dots[padded],partner=bounds[padded],tmp=partner[padded];
        auto flags=u[tailAt].template ReinterpretCast<uint8_t>();
        auto index=u[offsetsAt].template ReinterpretCast<uint32_t>();
        const uint8_t step=len/8;
        const BinaryRepeatParams vec{1,1,1,8,8,8};
        const UnaryRepeatParams un{1,1,8,8};
        constexpr int times=padded/64;
        if constexpr (padded>count) {
            Duplicate(dots[count],0.f,padded-count);
            Duplicate(bounds[count],0.f,padded-count);
        }
        for(int pass=1;pass<=budget;++pass) {
            Copy(b,src,uint64_t(N),N,{1,1,N/8,step});
            VectorReady();
            Copy(b[nn],b,uint64_t(N),pairs,{1,1,N/8,N/8});
            Mul(prod,b,b,uint64_t(64),nn/64,vec);
            VectorReady();
            RowSums<N>(norm,prod,b[3*nn/2]);
            VectorReady();
            Copy(norm[N],norm,uint64_t(N),1,{1,1,8,8});
            VectorReady();
            for(int d=1;d<=pairs;++d) {
                Mul(prod,b,b[d*N],uint64_t(64),nn/64,vec);
                VectorReady();
                RowSums<N>(dots[(d-1)*N],prod,b[3*nn/2]);
                Gather(partner[(d-1)*N],norm,index,d*4,N);
                VectorReady();  // The next distance reuses prod.
            }
            Mul(bounds,norm,partner,uint64_t(N),pairs,{1,1,1,N/8,0,N/8});
            VectorReady();
            Sqrt(bounds,bounds,uint64_t(64),times,un);
            VectorReady();
            Muls(bounds,bounds,tol,uint64_t(64),times,un);
            VectorReady();
            Adds(bounds,bounds,1e-30f,uint64_t(64),times,un);
            Abs(partner,dots,uint64_t(64),times,un);
            VectorReady();
            Compare(flags,partner,bounds,CMPMODE::GT,uint64_t(64),times,vec);
            ScalarReads();
            auto bits64=flags.template ReinterpretCast<uint64_t>();
            uint64_t used=0;
            for(int word=0;word<times;++word) {
                uint64_t bits=bits64.GetValue(word);
                while(bits) {
                    int pos=63-ScalarCountLeadingZero(bits);
                    bits^=uint64_t(1)<<pos;
                    int elem=word*64+pos;
                    int i=elem%N, j=(i+1+elem/N)%N;
                    uint64_t mask=(uint64_t(1)<<i)|(uint64_t(1)<<j);
                    if(used&mask) continue;
                    if(pass==budget) {
                        VectorReads();
                        return 1-pass;
                    }
                    used|=mask;
                    float d=(norm.GetValue(j)-norm.GetValue(i))*0x1p39f;
                    float c=dots.GetValue(elem)*0x1p40f;
                    float t=c/((d<0?-d:d)+sqrt(d*d+c*c));
                    if(d<0) t=-t;
                    float tt=t*t, z=1.f+tt;
                    float cs=1.f-tt/(z+sqrt(z)), sn=t*cs;
                    auto x=src[i*len], y=src[j*len];
                    Muls(tmp,x,cs,uint64_t(N==64?64:len),N==64?len/64:1,un);
                    VectorReady();
                    Axpy(tmp,y,-sn,len);
                    VectorReady();
                    Muls(y,y,cs,uint64_t(N==64?64:len),N==64?len/64:1,un);
                    VectorReady();
                    Axpy(y,x,sn,len);
                    VectorReady();
                    Copy(x,tmp,uint64_t(N==64?64:len),N==64?len/64:1,{1,1,8,8});
                    VectorReady();  // Release this pivot and the temporary row.
                }
            }
            VectorReads();
            if(!used) return pass;
        }
        return 0;
    }
    // Only for the tall factor solve, where input is a triangular R and
    // R = J diag(s) W^T. Correct up to eight columns of W. A small angular
    // error along a leading coordinate may dominate ||R w_j - s_j J_j||.
    __aicore__ inline int RefineTail(GM_ADDR input, LocalTensor<float> wt,
            LocalTensor<float> jt, LocalTensor<float> norms, LocalTensor<uint32_t> order) {
        static_assert(N==64);
        constexpr int take=8, first=N-take;
        ScalarReads();
        float s[take],before[take]={},after[take]={},change[take]={};
        const float top=norms.GetValue(order.GetValue(0));
        for(int j=0;j<take;++j) s[j]=norms.GetValue(order.GetValue(first+j));
        VectorReads();
        if(!(s[take-1]*1024.f<top)) return 0;

        // Both ring buffers are dead after the sorted copies. The trial
        // rows, dot products and R have separate regions of their old UB.
        auto trial=u, products=u[take*N], sums=products[2*take*N], r=u[2*nn];
        static_assert(3*take*N+2*take*(1+N/8)<=2*nn && 3*nn<=fieldsAt);
        GlobalTensor<float> src;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        const int v2m2=pipe.FetchEventID(HardEvent::V_MTE2);
        const int m2s=pipe.FetchEventID(HardEvent::MTE2_S);
        SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
        DataCopy(r,src,nn);
        Copy(trial,wt[first*N],uint64_t(N),take,{1,1,8,8});
        VectorReady();
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        SetFlag<HardEvent::MTE2_S>(m2s); WaitFlag<HardEvent::MTE2_S>(m2s);
        const BinaryRepeatParams row{1,1,1,8,8,0};
        for(int i=N-1;i>=0;--i) {
            // R is upper triangular. The next (smaller) coordinate cannot
            // perturb a row already visited during this backward pass.
            Mul(products,wt[first*N],r[i*N],uint64_t(N),take,row);
            Mul(products[take*N],trial,r[i*N],uint64_t(N),take,row);
            VectorReady();
            RowSums<2*take>(sums,products,sums[2*take]);
            ScalarReads();
            const float d=r.GetValue(i*N+i);
            const float mag=d<0.f?-d:d;
            for(int j=0;j<take;++j) {
                const float target=s[j]*jt.GetValue((first+j)*N+i);
                const float base=target-sums.GetValue(j);
                float err=target-sums.GetValue(j+take);
                if(s[j]>0.f && 1024.f*s[j]<top && mag>32.f*s[j] && mag>1e-25f) {
                    const float old=trial.GetValue(j*N+i);
                    const float next=old+err/d;
                    const float delta=next-old;
                    // Reject oversized or nonfinite updates before they
                    // can pollute the following rows of the backward solve.
                    if(change[j]<1e-10f && delta>=-1e-5f && delta<=1e-5f) {
                        trial.SetValue(j*N+i,next);
                        change[j]+=delta*delta;
                        err-=d*delta;
                    } else change[j]=1.f;
                }
                before[j]+=base*base;
                after[j]+=err*err;
            }
            VectorReads();
        }
        int kept=0;
        for(int j=0;j<take;++j) {
            if(change[j]<1e-10f && after[j]<0.25f*before[j]) {
                Copy(wt[(first+j)*N],trial[j*N],uint64_t(N),1,{1,1,8,8});
                ++kept;
            }
        }
        VectorReady();
        return kept;
    }

#if SVD_REFINE_MICRO_FACTORS
    // Improve an FP32 row by one representable coordinate step at a time.
    // Capping |step| to 0.625*2^-23*|z| keeps it within 1.25 ulps of a
    // normal number (also at powers of two when stepping toward zero).
    // Round first, then score the actual movement in the equation.
    __aicore__ inline void AdjustCoordinate(LocalTensor<float> trial,LocalTensor<float> changed) {
        constexpr int K=8, size=K*N;
        auto prod=u[8192], tmp=prod[nn], norm=tmp[size], g=norm[N], step=g[size];
        auto bound=step[size], next=bound[size], gain=next[size], which=gain[size];
        static_assert(8192+nn+6*size+N+16<=15360 && N<=32);
        const BinaryRepeatParams row{1,1,1,N/8,N/8,0};
        Mul(prod,u,u,nn);
        VectorReady();
        RowSums<N>(norm,prod,tmp);
        VectorReady();
        Maxs(norm,norm,1.e-24f,N);
        VectorReady();
        for(int pass=0;pass<2;++pass) {
            for(int i=0;i<K;++i) {
                Mul(prod,u,changed[i*N],uint64_t(N),N,row);
                VectorReady();
                RowSums<N>(g[i*N],prod,tmp);
                VectorReady();
            }
            Div(step,g,norm,uint64_t(N),K,row);
            Abs(bound,trial,size);
            VectorReady();
            Muls(bound,bound,0x1.4p-24f,size);
            VectorReady();
            Min(step,step,bound,size);
            VectorReady();
            Muls(bound,bound,-1.f,size);
            VectorReady();
            Max(step,step,bound,size);
            VectorReady();
            Sub(next,trial,step,size);
            VectorReady();
            Sub(step,next,trial,size);
            Muls(g,g,2.f,size);
            VectorReady();
            Mul(gain,step,norm,uint64_t(N),K,row);
            VectorReady();
            Add(gain,gain,g,size);
            VectorReady();
            Mul(gain,gain,step,size);
            VectorReady();
            WholeReduceMin(which,gain,N,K,1,1,N/8,ReduceOrder::ORDER_ONLY_INDEX);
            ScalarReads();
            auto indices=which.template ReinterpretCast<uint32_t>();
            for(int i=0;i<K;++i) {
                const int j=indices.GetValue(i);
                const int index=i*N+j;
                if(j>=0 && j<N && gain.GetValue(index)<0.f) {
                    const float move=step.GetValue(index);
                    trial.SetValue(index,next.GetValue(index));
                    Axpy(changed[i*N],u[j*N],move,N);
                }
            }
            VectorReads();
            VectorReady();
        }
    }

    // x and y contain the sorted factors as rows. u[0:nn] contains A for
    // the U trial and A^T for the V trial. Reuse the existing compensated
    // product without overwriting either sorted copy or either candidate.
    __aicore__ inline void VectorTrial(LocalTensor<float> x,LocalTensor<float> y,
            LocalTensor<float> norms,LocalTensor<uint32_t> order,LocalTensor<uint32_t> idx,
            LocalTensor<float> residual,LocalTensor<float> changed,LocalTensor<float> delta,
            LocalTensor<float> work) {
        static_assert(N<=32);
        constexpr int K=8, size=K*N, from=(N-K)*N;
        const BinaryRepeatParams row{1,1,1,N/8,N/8,0};
        const BinaryRepeatParams expand{1,1,0,N/8,0,1};
        auto prod=work, coeff=prod[size], g=coeff[64], target=g[K], trial=target[size];
        auto before=trial[size], after=before[K], motion=after[K];
        // Refresh() reads the second half of each interleaved row.
        Copy(u[1024+N],x,uint64_t(N),N,{1,1,N/4,N/8});
        VectorReady();
        Refresh();
        ScalarReads();
        const float top=norms.GetValue(order.GetValue(0));
        for(int i=0;i<K;++i)
            g.SetValue(i,norms.GetValue(order.GetValue(N-K+i)));
        VectorReads();
        Brcb(coeff,g,1,{1,8});
        VectorReady();
        Mul(target,y[from],coeff,uint64_t(N),K,{1,1,0,N/8,N/8,1});
        Duplicate(delta,0.f,size);
        VectorReady();
        Sub(residual,u[3136+from],target,size);
        VectorReady();
        // Solve only on well-separated leading modes. The two equations
        // are treated symmetrically and neither uses a reference solution.
        for(int j=0;j<N;++j) {
            const float d=norms.GetValue(order.GetValue(j));
            if(!(d>=top/128.f && d>1e-25f)) break;
            Mul(prod,residual,y[j*N],uint64_t(N),K,row);
            VectorReady();
            WholeReduceSum(g,prod,N,K,1,1,N/8);
            VectorReady();
            Muls(g,g,-1.f/d,K);
            VectorReady();
            Brcb(coeff,g,1,{1,8});
            VectorReady();
            Mul(prod,x[j*N],coeff,uint64_t(N),K,expand);
            VectorReady();
            Add(delta,delta,prod,size);
            VectorReady();
        }
        // Round the proposed vector to its output type before measuring
        // the change. delta*A has small terms and needs no large cancellation.
        Add(trial,x[from],delta,size);
        Copy(changed,residual,uint64_t(N),K,{1,1,N/8,N/8});
        VectorReady();
        Sub(delta,trial,x[from],size);
        VectorReady();
        for(int k=0;k<N;++k) {
            Gather(g,delta,idx,k*4,K);
            VectorReady();
            Brcb(coeff,g,1,{1,8});
            VectorReady();
            Mul(prod,u[k*N],coeff,uint64_t(N),K,expand);
            VectorReady();
            Add(changed,changed,prod,size);
            VectorReady();
        }
        AdjustCoordinate(trial,changed);
        Sub(delta,trial,x[from],size);
        VectorReady();
        Mul(prod,residual,residual,size);
        Mul(target,changed,changed,size);
        Mul(trial,delta,delta,size);
        VectorReady();
        WholeReduceSum(before,prod,N,K,1,1,N/8);
        WholeReduceSum(after,target,N,K,1,1,N/8);
        WholeReduceSum(motion,trial,N,K,1,1,N/8);
        ScalarReads();
        for(int i=0;i<K;++i) {
            const float s=norms.GetValue(order.GetValue(N-K+i));
            const float d=motion.GetValue(i);
            if(!(s>0.f && s*1024.f<top && d>0.f && d<=4.e-12f &&
                 after.GetValue(i)<.90f*before.GetValue(i))) {
                Duplicate(delta[i*N],0.f,N);
                Copy(changed[i*N],residual[i*N],uint64_t(N),1,{1,1,8,8});
            }
        }
        VectorReady();
        VectorReads();
    }

    __aicore__ inline int RefineVectors(LocalTensor<float> ut,LocalTensor<float> vt,
            LocalTensor<float> norms,LocalTensor<uint32_t> order,LocalTensor<uint32_t> idx) {
        static_assert(N<=32);
        constexpr int K=8, size=K*N, from=(N-K)*N, hold=24576;
        static_assert(hold+3*nn+10*size+128<=128*256);
        ScalarReads();
        const float top=norms.GetValue(order.GetValue(0));
        const float low=norms.GetValue(order.GetValue(N-1));
        VectorReads();
        if(!(top>0.f && low*1024.f<top)) return 0;
        auto x=u[hold], y=x[nn], at=y[nn];
        auto residual=at[nn], changed=residual[2*size], delta=changed[2*size], work=delta[2*size];
        Copy(x,ut,uint64_t(N),N,{1,1,N/8,N/8});
        Copy(y,vt,uint64_t(N),N,{1,1,N/8,N/8});
        for(int i=0;i<N;++i) Gather(at[i*N],u,idx,i*4,N);
        VectorReady();
        VectorTrial(x,y,norms,order,idx,residual,changed,delta,work);
        Copy(u,at,uint64_t(N),N,{1,1,N/8,N/8});
        VectorReady();
        VectorTrial(y,x,norms,order,idx,residual[size],changed[size],delta[size],work);
        // Include -s*delta_partner in both equations before committing a pair.
        for(int i=0;i<K;++i) {
            const float s=norms.GetValue(order.GetValue(N-K+i));
            Axpy(changed[i*N],delta[size+i*N],-s,N);
            Axpy(changed[size+i*N],delta[i*N],-s,N);
        }
        VectorReady();
        auto sums=work[2*size];
        for(int k=0;k<3;++k) {
            auto src=k==0?residual:(k==1?changed:delta);
            Mul(work,src,src,2*size);
            VectorReady();
            WholeReduceSum(sums[k*2*K],work,N,2*K,1,1,N/8);
            VectorReady();
        }
        Copy(ut,x,uint64_t(N),N,{1,1,N/8,N/8});
        Copy(vt,y,uint64_t(N),N,{1,1,N/8,N/8});
        ScalarReads();
        int kept=0;
        for(int i=0;i<K;++i) {
            if(sums.GetValue(i+2*K)<=sums.GetValue(i)*1.000004f &&
               sums.GetValue(i+3*K)<=sums.GetValue(i+K)*1.000004f) {
                if(sums.GetValue(i+4*K)>0.f) {
                    Add(ut[from+i*N],x[from+i*N],delta[i*N],N);
                    ++kept;
                }
                if(sums.GetValue(i+5*K)>0.f) {
                    Add(vt[from+i*N],y[from+i*N],delta[size+i*N],N);
                    kept+=16;
                }
            }
        }
        VectorReads();
        VectorReady();
        return kept;
    }
#endif

    __aicore__ inline void Finish(LocalTensor<float> x,int len,GM_ADDR sigma,GM_ADDR vt,
                                  GM_ADDR left,float scale,int sweeps,int converged,GM_ADDR status,
                                  GM_ADDR triangle,bool direct=false,int discarded=0) {
        auto norms=u[fieldsAt], qnorms=norms[64], one=qnorms[64], vals=one[64];
        auto tmp=u[tempAt], coeff=tmp[nn], b=u[matrixAt], q=b[nn], sorted=q[nn];
        auto qt=sorted[nn], out=qt[nn];
        auto idx=u[indexAt].template ReinterpretCast<uint32_t>(), order=idx[64];
        uint8_t step=len/8;
        Copy(b,x,uint64_t(N),N,{1,1,N/8,step});
        VectorReady();
        Mul(tmp,b,b,nn);
        VectorReady();
        RowSums<N>(norms,tmp,coeff);
        VectorReady();
        Sqrt(norms,norms,N);
        Duplicate(one,1.f,N);
        if(left) {
            Copy(q,x[N],uint64_t(N),N,{1,1,N/8,step});
            VectorReady();
            Mul(tmp,q,q,nn);
            VectorReady();
            RowSums<N>(qnorms,tmp,coeff);
            VectorReady();
            Sqrt(qnorms,qnorms,N);
            VectorReady();
            Maxs(qnorms,qnorms,1e-35f,N);
            VectorReady();
            Div(qnorms,one,qnorms,N);
            VectorReady();
            Brcb(coeff,qnorms,N/8,{1,8});
            VectorReady();
            Mul(q,q,coeff,uint64_t(N),N,{1,1,0,N/8,N/8,1});
        }
        if(vt) {
            VectorReady();
            Maxs(tmp,norms,1e-35f,N);
            VectorReady();
            Div(tmp,one,tmp,N);
            VectorReady();
            Brcb(coeff,tmp,N/8,{1,8});
            VectorReady();
            Mul(b,b,coeff,uint64_t(N),N,{1,1,0,N/8,N/8,1});
        }
        ScalarReads();
        Indices(norms,order);
        for(int i=0;i<N;++i) {
            vals.SetValue(i,norms.GetValue(order.GetValue(i))*scale);
            idx.SetValue(i,i*N*4);
        }
        auto done=u[doneAt].template ReinterpretCast<int32_t>();
        done.SetValue(0,0x4d535644);
        done.SetValue(1,N);
        done.SetValue(2,sweeps);
        done.SetValue(3,converged);
        done.SetValue(4,0); done.SetValue(5,0);
        done.SetValue(6,direct?1:0); done.SetValue(7,discarded);
        VectorReads();
        for(int i=0;i<N;++i) {
            int src=order.GetValue(i)*N;
            if(vt) Copy(sorted[i*N],b[src],uint64_t(N),1,{1,1,8,8});
            if(left) Copy(qt[i*N],q[src],uint64_t(N),1,{1,1,8,8});
        }
        VectorReady();
        if constexpr(N==64) if(triangle && left && vt && converged) {
            const int kept=RefineTail(triangle,sorted,qt,norms,order);
            done.SetValue(4,kept);
        }
#if SVD_REFINE_MICRO_FACTORS
        if constexpr(N!=64) if(left && vt && converged && scale>0.f) {
            const int kept=RefineVectors(qt,sorted,norms,order,idx);
            // The second compensated product can reuse the status line.
            ScalarReads();
            done.SetValue(0,0x4d535644);
            done.SetValue(1,N);
            done.SetValue(2,sweeps);
            done.SetValue(3,converged);
            done.SetValue(4,kept&15);
            done.SetValue(5,kept>>4);
            done.SetValue(6,0);
            done.SetValue(7,0);
            VectorReads();
        }
#endif
        if constexpr(N!=64) if(left) for(int i=0;i<N;++i) Gather(out[i*N],qt,idx,i*4,N);
        SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        Store(sigma,vals,N);
        if(vt) Store(vt,sorted,nn);
        if(left) Store(left,N==64?qt:out,nn);
        Store(status,u[doneAt],8);
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    }
#if SVD_GROUP_MICRO_BATCH
    template<int H,bool padIdentity=false>
    __aicore__ inline void LoadWave(GM_ADDR input,GM_ADDR scales,int lanes,
                                    int start,int count) {
        constexpr int t=N*H;
        static_assert(t<=128 && H*nn<=4096);
        auto packed=u[t>64?28672:6144];
        GlobalTensor<float> a;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input)+uint64_t(start)*nn);
        DataCopy(packed,a,DataCopyParams{uint16_t(count),uint16_t(nn/8),uint16_t((lanes-1)*nn/8),0});
        if(count<H) Duplicate(u,0.f,H*nn);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        VectorReady();
        for(int g=0;g<count;++g)
            Copy(u[g*N],packed[g*nn],uint64_t(N),N,{1,1,t/8,N/8});
        ScalarReads();
        for(int g=0;g<(padIdentity?H:count);++g) {
            if(g>=count || reinterpret_cast<const __gm__ float*>(scales)[start+g*lanes]==0.f)
                for(int i=0;i<N;++i) u.SetValue(i*t+g*N+i,1.f);
        }
        VectorReads();
        Precondition<H>(false);
    }
    // The permutation is the same for the projected matrix and its basis.
    __aicore__ inline int FirstRow(int i) {
        const int ring=i==0?N-1:(i<pairs?i:(N-1-(i-pairs))%(N-1));
        const int row=ring==N-1?ring:ring*pairs%(N-1);
        return row/2+(row%2)*pairs;
    }
    // Keep the compensated product's K dimension independent of the
    // number of columns in a ring. Two pairs of 24/32-order inputs fit
    // one 64-lane angle vector, but their projection scratch cannot coexist.
    template<int H>
    __aicore__ inline void PrepareWave(GM_ADDR input,GM_ADDR scales,int lanes,
                                       int start,int count,LocalTensor<float> dst,
                                       int stride,int len) {
        static_assert(H*N<=64 && H*nn<=2048);
        LoadWave<H>(input,scales,lanes,start,count);
        Refresh<H>();
        auto qt=u[matrixAt],projected=u[2048];
        const uint8_t step=len/8;
        for(int i=0;i<N;++i) {
            const int offset=FirstRow(i)*H*N;
            Copy(dst[i*stride*len],projected[offset],uint64_t(N),H,{1,1,step,N/8});
            if(len>N) Copy(dst[i*stride*len+N],qt[offset],uint64_t(N),H,{1,1,step,N/8});
        }
        VectorReady();
    }

    // One QR wave handles up to four 24- or 32-order inputs. Projection
    // still uses two matrices per pass to fit all nine temporary planes.
    template<int G>
    __aicore__ inline bool PrepareAdaptive(GM_ADDR input,GM_ADDR scales,int lanes,
                                           int start,int count,LocalTensor<float> dst,
                                           int len,bool allowShort) {
        constexpr int H=2,t=N*G,q=H*nn,hold=41472;
        static_assert((G==2 || G==4) && (N==24 || N==32) && hold+2*q<=180*256);
        auto qr=u[G==4?4096:2048],stage=u[hold];
        LoadWave<G,true>(input,scales,lanes,start,count);
        // Pivots predict whether a direct trial is worthwhile. They
        // cannot certify conditioning. Check the spectrum after Jacobi.
        bool direct=false;
        if(allowShort) {
            auto offsets=u[24576].template ReinterpretCast<uint32_t>();
            auto diag=u[24832];
            for(int i=0;i<N;++i) for(int g=0;g<G;++g)
                offsets.SetValue(i*G+g,4u*((i/2+i%2*pairs)*G*2*N+2*g*N+i));
            VectorReads();
            Gather(diag,qr,offsets,0,t);
            VectorReady();
            Abs(diag,diag,t);
            VectorReady();
            Min(diag[t],diag,diag[t/2],t/2);
            VectorReady();
            WholeReduceMin(diag[t+t/2],diag[t],t/2,1,1,1,8);
            ScalarReads();
            direct=diag.GetValue(t+t/2)>0.016f;
            VectorReads();
        }
        if(!direct) {
            if constexpr(G==2) {
                Refresh<H>();
            } else {
                // qt is preloaded. Save the second half above Refresh's last
                // coefficient. No row copy overlaps its input.
                for(int g=0;g<H;++g) {
                    Copy(u[12288+g*N],u[g*N],uint64_t(N),N,{1,1,t/16,t/8});
                    Copy(stage[g*N],u[(g+H)*N],uint64_t(N),N,{1,1,t/16,t/8});
                    Copy(u[14336+g*N],qr[(2*g+1)*N],uint64_t(N),N,{1,1,t/16,t/4});
                    Copy(stage[q+g*N],qr[(2*g+1+2*H)*N],uint64_t(N),N,{1,1,t/16,t/4});
                }
                VectorReady();
                Copy(u,u[12288],uint64_t(64),q/64,{1,1,8,8});
                Copy(u[10240],u[14336],uint64_t(64),q/64,{1,1,8,8});
                VectorReady();
                Refresh<H,true>();
                Copy(u[4096],u[10240],uint64_t(64),q/64,{1,1,8,8});
                Copy(u,stage,uint64_t(64),q/64,{1,1,8,8});
                VectorReady();
                Copy(u[10240],stage[q],uint64_t(64),q/64,{1,1,8,8});
                Copy(stage,u[2048],uint64_t(64),q/64,{1,1,8,8});
                VectorReady();
                Copy(stage[q],u[4096],uint64_t(64),q/64,{1,1,8,8});
                VectorReady();
                Refresh<H,true>();
            }
        }
        const uint8_t step=len/8;
        for(int i=0;i<N;++i) {
            const int row=FirstRow(i),offset=row*H*N;
            auto out=dst[i*G*len];
            if(direct) {
                Copy(out,qr[row*G*2*N],uint64_t(len),G,{1,1,step,N/4});
            } else {
                if constexpr(G==4) {
                    Copy(out,stage[offset],uint64_t(N),H,{1,1,step,N/8});
                    if(len>N) Copy(out[N],stage[q+offset],uint64_t(N),H,{1,1,step,N/8});
                }
                Copy(out[(G-H)*len],u[2048+offset],uint64_t(N),H,{1,1,step,N/8});
                if(len>N) Copy(out[(G-H)*len+N],u[10240+offset],uint64_t(N),H,{1,1,step,N/8});
            }
        }
        VectorReady();
        return direct;
    }

    // Reduce R consecutive rows using the same tree in a regular
    // round and in the read-only convergence check. On 24 columns
    // the three partial sums need an explicit interleaving map.
    template<int R>
    __aicore__ inline void GroupSums(LocalTensor<float> dst,LocalTensor<float> src,
                                      LocalTensor<uint32_t> order) {
        static_assert(R*N%64==0);
        auto blocks=src[R*N];
        if constexpr(N==8) {
            BlockReduceSum(dst,src,R*N/64,64,1,1,8);
        } else {
            BlockReduceSum(blocks,src,R*N/64,64,1,1,8);
            VectorReady();
            if constexpr(N==16) {
                PairReduceSum(dst,blocks,R/32,64,1,1,8);
                // Two members have 48 rows across the three products.
                if constexpr(R%32) {
                    static_assert(R==48);
                    PairReduceSum(dst[32],blocks[64],1,32,1,1,8);
                }
            } else if constexpr(N==24) {
                auto ordered=blocks[3*R];
                Gather(ordered,blocks,order,0,3*R);
                VectorReady();
                Add(dst,ordered,ordered[R],R);
                VectorReady();
                Add(dst,dst,ordered[2*R],R);
            } else {
                static_assert(N==32 && R%32==0);
                auto halves=blocks[4*R];
                PairReduceSum(halves,blocks,R/16,64,1,1,8);
                VectorReady();
                PairReduceSum(dst,halves,R/32,64,1,1,8);
            }
        }
        VectorReady();
    }

    template<int G>
    __aicore__ inline bool AllQuiet(LocalTensor<float> x,LocalTensor<float> panel,
                                     int len,float tol) {
        // A zero-rotation sweep leaves both the values and their order
        // unchanged. Test all circular offsets in packed storage. The
        // antipodal pairs occur twice. No pair crosses a member boundary.
        constexpr int t=N*G,plane=nn*G;
        static_assert(plane<=4096 && t<=128 && (N==24 || N==32));
        auto tmp=u[tempAt];
        auto norms=u[14336],delta=norms[2*t],bound=delta[t],peak=bound[t];
        auto offsets=u[18944].template ReinterpretCast<uint32_t>();
        static_assert(tempAt+plane+6*t<=14336 && 14336+6*t<=18944);
        static_assert(18944+6*t<=20480);
        const uint8_t step=len/8;
        Copy(panel,x,uint64_t(N),t,{1,1,N/8,step});
        Copy(panel[plane],x,uint64_t(N),t/2,{1,1,N/8,step});
        Duplicate(peak,0.f,t);
        VectorReady();
        for(int d=0;d<=pairs;++d) {
            Mul(tmp,panel,panel[d*G*N],plane);
            VectorReady();
            GroupSums<t>(d?delta:norms,tmp,offsets);
            if(!d) {
                Copy(norms[t],norms,uint64_t(t/2),1,{1,1,8,8});
                VectorReady();
                continue;
            }
            // Gather handles the two- or four-value shifts that are not aligned
            // to a 32-byte vector block in a single G=4 group.
            Gather(bound,norms,offsets[3*t],4*d*G,t);
            Abs(delta,delta,t);
            VectorReady();
            Mul(bound,norms,bound,t);
            VectorReady();
            Sqrt(bound,bound,t);
            VectorReady();
            Muls(bound,bound,tol,t);
            VectorReady();
            Adds(bound,bound,1e-30f,t);
            VectorReady();
            Sub(delta,delta,bound,t);
            VectorReady();
            Max(peak,peak,delta,t);
            VectorReady();
        }
        Copy(u[fieldsAt],norms,uint64_t(t/2),2,{1,1,t/16,t/16});
        Max(delta,peak,peak[t/2],t/2);
        VectorReady();
        WholeReduceMax(tmp,delta,t/2,1,1,1,8);
        ScalarReads();
        bool quiet=tmp.GetValue(0)==0.f;
        VectorReads();
        return quiet;
    }

    template<int G,bool adaptive>
    __aicore__ inline void WaveMaps() {
        constexpr int t=G*N,p=t/2;
        static_assert(offsetsAt+14*p<=tempAt);
        static_assert(!adaptive || tempAt+3*8*p+2*nn*G<=18944);
        auto indices=u[offsetsAt].template ReinterpretCast<uint32_t>();
        if constexpr(N==24 || adaptive) ScalarReads();
        if constexpr(N==24) {
            for(int i=0;i<3*p;++i)
                for(int q=0;q<3;++q) indices.SetValue(q*3*p+i,(i*3+q)*4);
        }
        if constexpr(adaptive) {
            // Carry a - t*c and b + t*c through the very same exchange
            // as the rows. Each new sweep refreshes both norms from data.
            auto normMap=indices[12*p];
            for(int row=0;row<N;++row) {
                const int src=row==0?0:row==pairs-1?N-1:row==pairs?1:row<pairs?row+1:row-1;
                for(int g=0;g<G;++g) normMap.SetValue(row*G+g,(src*G+g)*4);
            }
            if constexpr(N==24) for(int i=0;i<p;++i)
                for(int q=0;q<3;++q) indices.SetValue(9*p+q*p+i,(i*3+q)*4);
            auto lookup=u[18944].template ReinterpretCast<uint32_t>();
            if constexpr(N==24)
                for(int i=0;i<t;++i) for(int q=0;q<3;++q) lookup.SetValue(q*t+i,(3*i+q)*4);
            for(int i=0;i<t;++i) lookup.SetValue(3*t+i,4*i);
        }
        if constexpr(N==24 || adaptive) VectorReads();
    }

    template<int p>
    __aicore__ inline bool SafeDirect() {
        auto fields=u[fieldsAt],scratch=u[tempAt];
        // A quiet sweep has all the squared row norms and no rotations.
        // Reject the entire trial if even one direction is too small.
        Min(scratch,fields,fields[p],p);
        Max(scratch[p],fields,fields[p],p);
        VectorReady();
        WholeReduceMin(scratch[2*p],scratch,p,1,1,1,8);
        WholeReduceMax(scratch[2*p+8],scratch[p],p,1,1,1,8);
        ScalarReads();
        bool safe=scratch.GetValue(2*p)>1e-5f*scratch.GetValue(2*p+8);
        VectorReads();
        return safe;
    }

    template<int G>
    __aicore__ inline void SolveWave(GM_ADDR input,GM_ADDR sigma,GM_ADDR vt,GM_ADDR left,
        GM_ADDR status,float tol,int limit,int lanes,int start,int count,GM_ADDR scales,
        int outputFence,int readFence) {
        constexpr int t=N*G,p=t/2,all=nn*G;
        static_assert(G>=2 && p<=64 && p%8==0 && all<=4096);
        constexpr int waveFirst=20480,waveSecond=28672;
        static_assert(waveFirst+2*all<=waveSecond && waveSecond+2*all<=40960);
        static_assert(waveFirst>=doneAt+8);
        // Scratch for the dot products, reductions and grouped rotations
        // is dead at waveFirst. The two ring panels are disjoint even
        // when Q is requested. Finish writes below both ring panels.
        static_assert(tempAt+3*all/2+18*p<=waveFirst);
        auto first=u[waveFirst],second=u[waveSecond];
        const int len=left?2*N:N;
        const uint8_t step=len/8;
        constexpr bool adaptive=SVD_MICRO_ADAPTIVE && (N==24 || N==32);
        int completed=0,converged=0,discarded=0;
        bool other=false,direct=false;
        for(;;) {
            if constexpr(adaptive) {
                direct=PrepareAdaptive<G>(input,scales,lanes,start,count,first,len,discarded==0);
            } else if constexpr(t>64) {
                constexpr int H=G/2,hold=41472;
                static_assert(H==2 && hold>=35200+3*nn*H && hold+2*nn*H<=180*256);
                auto stage=u[hold];
                PrepareWave<H>(input,scales,lanes,start,H,stage,H,len);
                SetFlag<HardEvent::V_MTE2>(readFence);
                WaitFlag<HardEvent::V_MTE2>(readFence);
                PrepareWave<H>(input,scales,lanes,start+lanes*H,count-H,first[H*len],G,len);
                // Interleave the two sets. Copy uses <=64 FP32 elements per repeat.
                const uint8_t srcStep=H*step, dstStep=G*step;
                for(int i=0;i<H;++i) {
                    Copy(first[i*len],stage[i*len],uint64_t(len),N,{1,1,dstStep,srcStep});
                }
                VectorReady();
            } else {
                PrepareWave<G>(input,scales,lanes,start,count,first,G,len);
            }
            auto fields=u[fieldsAt],sums=fields[14*p],scratch=u[tempAt];
            auto indices=u[offsetsAt].template ReinterpretCast<uint32_t>();
            static_assert(fieldsAt+16*p<=(p>32?indexAt-64:masksAt) && offsetsAt+9*p<=tempAt);
            WaveMaps<G,adaptive>();
            Duplicate(fields[13*p],1.f,p);
            Duplicate(u[p>32?indexAt-64:masksAt],0.f,p);
            completed=converged=0;
            other=false;
            bool near=false;
            for(int sweep=0;sweep<limit;++sweep) {
                if constexpr(adaptive) if(near && AllQuiet<G>(other?second:first,other?first:second,len,tol)) {
                    converged=1;
                    completed=sweep+1;
                    break;
                }
                Duplicate(sums,0.f,p);
                VectorReady();
                for(int rnd=0;rnd<N-1;++rnd) {
                    auto x=other?second:first,dest=other?first:second;
                    auto y=x[len*p];
                    const BinaryRepeatParams rp{1,1,1,N/8,step,step};
                    if(!adaptive || rnd==0) {
                        Mul(scratch,x,x,uint64_t(N),p,rp);
                        Mul(scratch[all/2],y,y,uint64_t(N),p,rp);
                        Mul(scratch[all],x,y,uint64_t(N),p,rp);
                        VectorReady();
                        GroupSums<3*p>(fields,scratch,indices);
                    } else if constexpr(adaptive) {
                        if(left) Mul(scratch,x,y,uint64_t(N),p,rp);
                        else Mul(scratch,x,y,p*N);
                        VectorReady();
                        GroupSums<p>(fields[2*p],scratch,indices[9*p]);
                    }
                    Angles<p,adaptive>(tol,len);
                    RotateSegment<1,G>(x,dest,len);
                    other=!other;
                }
                WholeReduceSum(scratch,sums,p,1,1,1,8);
                ScalarReads();
                const float active=scratch.GetValue(0);
                VectorReads();
                completed=sweep+1;
                if(active==0.f) { converged=1; break; }
                near=active<=p;
            }
            if constexpr(adaptive) {
                if(!direct || (converged && SafeDirect<p>())) break;
                // The next pass must use the compensated projection. No
                // result of a rejected trial has been written to GM.
                discarded=completed;
                SetFlag<HardEvent::V_MTE2>(readFence);
                WaitFlag<HardEvent::V_MTE2>(readFence);
            } else break;
        }
        // The group stops on a common zero-rotation sweep. A converged
        // member can continue with identity rotations. A final zero
        // sweep is sufficient for all members at the requested tolerance.
        // Status separates accepted passes from discarded trial passes.
        auto finished=other?second:first,member=u[1024];
        uint8_t stride=G*step;
        for(int g=0;g<count;++g) {
            int i=start+g*lanes;
            const uint64_t offset=uint64_t(i)*nn*sizeof(float);
            float factor=reinterpret_cast<const __gm__ float*>(scales)[i];
            Copy(member,finished[g*len],uint64_t(N),N,{1,1,step,stride});
            if(left) Copy(member[N],finished[g*len+N],uint64_t(N),N,{1,1,step,stride});
            VectorReady();
            Finish(member,len,sigma+i*N*sizeof(float),vt?vt+offset:nullptr,left?left+offset:nullptr,
                   factor,completed,converged,status+i*32,nullptr,direct,discarded);
            SetFlag<HardEvent::MTE3_V>(outputFence);
            WaitFlag<HardEvent::MTE3_V>(outputFence);
        }
    }
#endif
public:
    __aicore__ inline void Run(GM_ADDR input,GM_ADDR sigma,GM_ADDR vt,GM_ADDR left,
                              GM_ADDR status,float scale,float tol,int limit,bool sorted,bool polish=false,
                              int batch=1,GM_ADDR scales=nullptr) {
        constexpr int ubKiB=N==64?152:(SVD_GROUP_MICRO_BATCH?180:(SVD_REFINE_MICRO_FACTORS?128:96));
        pipe.InitBuffer(buf,ubKiB*1024);
        u=buf.Get<float>();
        s2v=pipe.FetchEventID(HardEvent::S_V);
        v2s=pipe.FetchEventID(HardEvent::V_S);
        m2v=pipe.FetchEventID(HardEvent::MTE2_V);
        v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
        s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
        m3s=pipe.FetchEventID(HardEvent::MTE3_S);
        // Each AIV owns a cyclic subset, including its status lines.
        // Retire the last write before reusing UB on the next matrix.
        if constexpr(N!=64) {
            if(batch>1) {
                const int lanes=GetBlockNum();
                int fence=pipe.FetchEventID(HardEvent::MTE3_MTE2);
                int i=GetBlockIdx();
#if SVD_GROUP_MICRO_BATCH
                constexpr int G=triangular::MicroWidth(N);
                const int outputFence=pipe.FetchEventID(HardEvent::MTE3_V);
                const int readFence=pipe.FetchEventID(HardEvent::V_MTE2);
                // Wide groups contain at least three inputs. The optional
                // narrow group handles exactly two remaining matrices.
                if(!sorted) {
                    for(;i+lanes*(triangular::kMinGrouped-1)<batch;i+=lanes*G) {
                        int count=min(G,1+(batch-1-i)/lanes);
                        SolveWave<G>(input,sigma,vt,left,status,tol,limit,lanes,i,count,
                                     scales,outputFence,readFence);
                        if(i+lanes*G<batch) {
                            SetFlag<HardEvent::MTE3_MTE2>(fence);
                            WaitFlag<HardEvent::MTE3_MTE2>(fence);
                        }
                    }
#if SVD_MICRO_PAIR_SUFFIX
                    if(i+lanes<batch) {
                        // Any preceding wide group has retired its final
                        // MTE3 write before this last MTE2 load. No other
                        // AIV owns start or start+lanes in this subsequence.
                        SolveWave<2>(input,sigma,vt,left,status,tol,limit,lanes,i,2,
                                     scales,outputFence,readFence);
                        i+=2*lanes;
                    }
#endif
                }
#endif
                for(;i<batch;i+=lanes) {
                    const uint64_t offset=uint64_t(i)*nn*sizeof(float);
                    float factor=reinterpret_cast<const __gm__ float*>(scales)[i];
                    Solve(input+offset,sigma+i*N*sizeof(float),vt?vt+offset:nullptr,
                          left?left+offset:nullptr,status+i*32,factor,tol,limit,sorted,false);
                    if(i+lanes<batch) {
                        SetFlag<HardEvent::MTE3_MTE2>(fence);
                        WaitFlag<HardEvent::MTE3_MTE2>(fence);
                    }
                }
                return;
            }
        }
        Solve(input,sigma,vt,left,status,scale,tol,limit,sorted,polish);
    }
private:
    __aicore__ inline void Solve(GM_ADDR input,GM_ADDR sigma,GM_ADDR vt,GM_ADDR left,
        GM_ADDR status,float scale,float tol,int limit,bool sorted,bool polish) {
        GlobalTensor<float> a;
        a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        int len=left?2*N:N;
        uint8_t step=len/8;
        auto first=u[N==64?0:1024], second=u[N==64?8192:3136], qt=u[matrixAt];
        if constexpr(N==64) {
            // A full input QR and seven-plane projection precede this solve.
            DataCopy(second,a,nn);
            if(left) Duplicate(qt,0.f,nn);
            ScalarReads();
            auto index=u[offsetsAt].template ReinterpretCast<uint32_t>();
            for(int i=0;i<N;++i) {
                index.SetValue(i,i*4);
                if(left) qt.SetValue(i*(N+1),1.f);
            }
            VectorReads();
            SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        } else {
            if(scale==0.f) {
                // Solve I and restore zero singular values in Finish.
                Duplicate(u,0.f,nn);
                ScalarReads();
                for(int i=0;i<N;++i) u.SetValue(i*(N+1),1.f);
                VectorReads();
            } else {
                DataCopy(u,a,nn);
                SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
            }
            Precondition(sorted);
            Refresh();
        }
        for(int i=0;i<N;++i) {
            const int ring=i==0?N-1:(i<pairs?i:(N-1-(i-pairs))%(N-1));
            const int row=ring==N-1?ring:ring*pairs%(N-1);
            const int src=(N==64?row:row/2+(row%2)*pairs)*N;
            Copy(first[i*len],second[src],uint64_t(N),1,{1,1,8,8});
            if(left) Copy(first[i*len+N],qt[src],uint64_t(N),1,{1,1,8,8});
        }
        if constexpr(N==24) {
            // The table remains live through all sparse passes. They
            // use offsetsAt, and Finish can reuse indexAt after convergence.
            static_assert(indexAt+9*pitch<=offsetsAt);
            static_assert(tempAt+3*nn/2+128+9*pitch<=tailAt);
            auto index=u[indexAt].template ReinterpretCast<uint32_t>();
            ScalarReads();
            for(int i=0;i<3*pitch;++i) {
                int base=i%pitch<pairs?(i/pitch*pairs+i%pitch)*3:112;
                for(int q=0;q<3;++q) index.SetValue(q*3*pitch+i,(base+q)*4);
            }
            VectorReads();
        }
        auto fields=u[fieldsAt], sums=fields[14*pitch], scratch=u[tempAt];
        Duplicate(fields,0.f,3*pitch);
        Duplicate(fields[13*pitch],1.f,pitch);
        Duplicate(u[masksAt],0.f,pitch);
        bool other=false;
        int completed=0,converged=0;
        for(int sweep=0;sweep<limit;++sweep) {
            Duplicate(sums,0.f,pitch);
            VectorReady();
            for(int rnd=0;rnd<N-1;++rnd) {
                auto x=other?second:first, dest=other?first:second;
                auto y=x[len*pairs];
                const BinaryRepeatParams rp{1,1,1,N/8,step,step};
                // Three disjoint dot arrays. No output is overwritten by
                // the other products before all three reductions finish.
                Mul(scratch,x,x,uint64_t(N),pairs,rp);
                Mul(scratch[nn/2],y,y,uint64_t(N),pairs,rp);
                Mul(scratch[nn],x,y,uint64_t(N),pairs,rp);
                VectorReady();
                if constexpr (N==32 || N==64) {
                    // pitch == pairs. This temporary area is dead after
                    // broadcasting the preceding rotation coefficients.
                    RowSums<3*pairs>(fields,scratch,scratch[3*nn/2]);
                } else if constexpr (N==24) {
                    // 36 rows of 24 values give 108 groups. Gather
                    // groups 0, 1, 2 of each row into separate planes.
                    // Four unused positions in each field must stay zero.
                    auto chunks=scratch[3*nn/2], ordered=chunks[128];
                    auto index=u[indexAt].template ReinterpretCast<uint32_t>();
                    BlockReduceSum(chunks,scratch,13,64,1,1,8);
                    BlockReduceSum(chunks[104],scratch[832],1,32,1,1,8);
                    Duplicate(chunks[112],0.f,8);
                    VectorReady();
                    Gather(ordered,chunks,index,0,3*3*pitch);
                    VectorReady();
                    Add(fields,ordered,ordered[3*pitch],3*pitch);
                    VectorReady();
                    Add(fields,fields,ordered[6*pitch],3*pitch);
                } else if constexpr (N==16) {
                    auto chunks=scratch[3*nn/2];
                    BlockReduceSum(chunks,scratch,6,64,1,1,8);
                    VectorReady();
                    PairReduceSum(fields,chunks,1,16,1,1,8);
                    PairReduceSum(fields[pitch],chunks[16],1,16,1,1,8);
                    PairReduceSum(fields[2*pitch],chunks[32],1,16,1,1,8);
                } else {
                    static_assert(N==8);
                    BlockReduceSum(fields,scratch,1,32,1,1,8);
                    BlockReduceSum(fields[pitch],scratch[nn/2],1,32,1,1,8);
                    BlockReduceSum(fields[2*pitch],scratch[nn],1,32,1,1,8);
                }
                VectorReady();
                Angles(tol,len);
                Rotate(x,dest,len);
                other=!other;
            }
            WholeReduceSum(scratch,sums,pitch,1,1,1,8);
            ScalarReads();
            const float active=scratch.GetValue(0);
            VectorReads();
            completed=sweep+1;
            if(active==0.f) { converged=1; break; }
            // A negative result counts sparse passes already performed.
            // Fall back to the ring without increasing the sweep budget.
            // A tail pass still checks every dot product. Enter it when
            // the ring has at most N^2 / 8 rotations (2*N for N<=16).
            constexpr int tailLimit=N>16?nn/8:2*N;
            if(active<=tailLimit && completed<limit) {
                int tail=Tail(other?second:first,len,tol,min(4,limit-completed));
                if(tail>0) { completed+=tail; converged=1; break; }
                sweep-=tail;
            }
        }
        Finish(other?second:first,len,sigma,vt,left,scale,completed,converged,status,polish?input:nullptr);
    }
};
}
#endif

extern "C" __global__ __aicore__ void mp_micro(GM_ADDR input,GM_ADDR sigma,GM_ADDR vt,
    GM_ADDR left,GM_ADDR status,int32_t n,float scale,float tol,int32_t limit,int32_t sorted,
    int32_t batch,GM_ADDR scales) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if(batch<1 || (batch>1 && (n==64 || !scales))) return;
    if(n==8) MicroJacobi<8>().Run(input,sigma,vt,left,status,scale,tol,limit,sorted,false,batch,scales);
    else if(n==16) MicroJacobi<16>().Run(input,sigma,vt,left,status,scale,tol,limit,sorted,false,batch,scales);
    else if(n==24) MicroJacobi<24>().Run(input,sigma,vt,left,status,scale,tol,limit,sorted,false,batch,scales);
    else if(n==32) MicroJacobi<32>().Run(input,sigma,vt,left,status,scale,tol,limit,sorted,false,batch,scales);
    // For N=64 the initial QR already handled row ordering. Mode 2 means
    // that the input is triangular and tail refinement was requested.
    else if(n==64) MicroJacobi<64>().Run(input,sigma,vt,left,status,scale,tol,limit,false,sorted==2);
#endif
}
