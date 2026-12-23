#include "kernel_operator.h"
#include "jacobi_floor.hpp"
#include "input_vector.hpp"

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
        Maxs(limit,a,blocked_jacobi::kMinGramDiagonal,mask,1,un);
        Maxs(h,b,blocked_jacobi::kMinGramDiagonal,mask,1,un);
        Sub(d,b,a,mask,1,bin);
        Muls(v,c,0x1p40f,mask,1,un);
        Abs(ac,c,mask,1,un);
        VectorReady();
        Mul(limit,limit,h,mask,1,bin);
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
            // Keep norm intact for computing the actual rotation below.
            Maxs(prod,norm,blocked_jacobi::kMinGramDiagonal,uint64_t(N),1,un);
            Maxs(partner,partner,blocked_jacobi::kMinGramDiagonal,uint64_t(64),times,un);
            VectorReady();
            Mul(bounds,prod,partner,uint64_t(N),pairs,{1,1,1,N/8,0,N/8});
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


    int height=N,rank=N;
    bool wide=false;

    // One AIV owns the entire solve, including non-finite detection and
    // zero matrices. The original rectangle occupies the top left of UB.
    __aicore__ inline float LoadSmall(GlobalTensor<float> a) {
        auto tile=u[1024], scratch=u[3136];
        const int rows=wide?rank:height, cols=wide?height:rank;
        input_vector::Load(tile,a,rows,cols,cols,N,N);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        if(wide) {
            auto offsets=u[indexAt].template ReinterpretCast<uint32_t>();
            for(int i=0;i<N;++i) offsets.SetValue(i,4*N*i);
            VectorReads();
            for(int i=0;i<N;++i) Gather(u[i*N],tile,offsets,4*i,N);
        } else Copy(u,tile,uint64_t(N),N,{1,1,N/8,N/8});
        VectorReady();
        // 24x24 is the only non-power-of-two micro tile. Pad just
        // the reduction so every halving starts on a 32-byte boundary.
        if constexpr(N==24) {
            Duplicate(u[nn],0.f,1024-nn);
            VectorReady();
        }
        const int mag=input_vector::Magnitude<N==24?1024:nn>(u,scratch);
        if(mag>=0x7f800000) return -1.f;
        if(!mag) return 0.f;
        const int exponent=input_vector::Exponent(mag);
        input_vector::Normalize(u,scratch,nn,exponent);
        return input_vector::Power(exponent);
    }

    __aicore__ inline void StoreRect(GM_ADDR addr,LocalTensor<float> data,int rows,int cols) {
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(addr));
        input_vector::Store(dst,data,rows,cols,cols,N);
    }

    __aicore__ inline void EmptySmall(GM_ADDR sigma,GM_ADDR vt,GM_ADDR left,GM_ADDR status,bool error) {
        auto done=u[doneAt].template ReinterpretCast<int32_t>();
        Duplicate(u,0.f,nn+N);
        ScalarReads();
        for(int i=0;i<rank;++i) u.SetValue(i*(N+1),1.f);
        done.SetValue(0,0x4d535644); done.SetValue(1,N);
        done.SetValue(2,0); done.SetValue(3,error?0:1);
        done.SetValue(4,0); done.SetValue(5,error?-1:1);
        done.SetValue(6,0); done.SetValue(7,0);
        SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
        if(!error) {
            StoreRect(sigma,u[nn],1,rank);
            if(vt) StoreRect(vt,u,rank,rank);
            if(left) StoreRect(left,u,wide?rank:height,wide?height:rank);
        }
        Store(status,u[doneAt],8);
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    }

    // A padded zero row stays a signed coordinate under the QR and the
    // Jacobi ring. Stable sorting alone cannot distinguish it from a
    // genuine zero singular vector. Keep only rows in the real domain.
    __aicore__ inline void SelectReal(LocalTensor<float> qt,LocalTensor<uint32_t> order) {
        int kept=0;
        for(int i=0;i<N && kept<rank;++i) {
            const int row=order.GetValue(i);
            bool real=true;
            for(int j=height;j<N;++j) {
                const float x=qt.GetValue(row*N+j);
                if(x*x>0.5f) real=false;
            }
            if(real) order.SetValue(kept++,row);
        }
    }

    // Preserve the principal rows. Reorthogonalize each weak direction
    // twice, starting from the least represented coordinate for zero rows.
    // Only the scalar pipe touches this UB region during completion.
    __aicore__ inline void Complete(LocalTensor<float> v,int first,int nonzero) {
        for(int i=first;i<rank;++i) {
            auto row=v[i*N];
            for(int attempt=i<nonzero?0:1;attempt<2;++attempt) {
                if(attempt) {
                    int pivot=0;
                    float best=2.f;
                    for(int j=0;j<rank;++j) {
                        float energy=0.f;
                        for(int p=0;p<i;++p) {
                            const float x=v.GetValue(p*N+j);
                            energy+=x*x;
                        }
                        if(energy<best) { best=energy; pivot=j; }
                    }
                    for(int j=0;j<rank;++j) row.SetValue(j,j==pivot?1.f:0.f);
                }
                for(int pass=0;pass<2;++pass) for(int p=0;p<i;++p) {
                    float dot=0.f;
                    for(int j=0;j<rank;++j) dot+=row.GetValue(j)*v.GetValue(p*N+j);
                    for(int j=0;j<rank;++j) row.SetValue(j,row.GetValue(j)-dot*v.GetValue(p*N+j));
                }
                float sum=0.f;
                for(int j=0;j<rank;++j) sum+=row.GetValue(j)*row.GetValue(j);
                if(sum>1.e-12f) {
                    const float inv=1.f/sqrt(sum);
                    for(int j=0;j<rank;++j) row.SetValue(j,row.GetValue(j)*inv);
                    break;
                }
            }
        }
    }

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
        if constexpr(N!=64) if(left && height<N && norms.GetValue(order.GetValue(rank-1))==0.f)
            SelectReal(q,order);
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
        if constexpr(N!=64) {
            if(vt) {
                ScalarReads();
                int first=rank;
                const float bound=2.f*sqrt(blocked_jacobi::kMinGramDiagonal)*norms.GetValue(order.GetValue(0));
                while(first>0 && norms.GetValue(order.GetValue(first-1))<=bound) --first;
                int nonzero=rank;
                while(nonzero>first && norms.GetValue(order.GetValue(nonzero-1))==0.f) --nonzero;
                if(first<rank) Complete(sorted,first,nonzero);
                done.SetValue(4,rank-first);
                VectorReads();
            }
            if(wide && vt) for(int i=0;i<rank;++i) Gather(out[i*N],sorted,idx,i*4,N);
            if(!wide && left) for(int i=0;i<height;++i) Gather(out[i*N],qt,idx,i*4,N);
        }
        SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        if constexpr(N==64) {
            Store(sigma,vals,N);
            if(vt) Store(vt,sorted,nn);
            if(left) Store(left,qt,nn);
        } else {
            StoreRect(sigma,vals,1,rank);
            if(vt) StoreRect(vt,wide?out:sorted,rank,rank);
            if(left) StoreRect(left,wide?qt:out,wide?rank:height,wide?height:rank);
        }
        Store(status,u[doneAt],8);
        SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    }
public:
    __aicore__ inline void Run(GM_ADDR input,GM_ADDR sigma,GM_ADDR vt,GM_ADDR left,
                              GM_ADDR status,float scale,float tol,int limit,bool sorted,bool polish,int rows,int cols) {
        height=max(rows,cols);
        rank=min(rows,cols);
        wide=rows<cols;
        constexpr int ubKiB=N==64?152:96;
        pipe.InitBuffer(buf,ubKiB*1024);
        u=buf.Get<float>();
        s2v=pipe.FetchEventID(HardEvent::S_V);
        v2s=pipe.FetchEventID(HardEvent::V_S);
        m2v=pipe.FetchEventID(HardEvent::MTE2_V);
        v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
        s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
        m3s=pipe.FetchEventID(HardEvent::MTE3_S);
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
            scale=LoadSmall(a);
            if(scale<=0.f) {
                EmptySmall(sigma,vt,left,status,scale<0.f);
                return;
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
    int32_t rows,int32_t cols) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    if(n==8) MicroJacobi<8>().Run(input,sigma,vt,left,status,scale,tol,limit,sorted,false,rows,cols);
    else if(n==16) MicroJacobi<16>().Run(input,sigma,vt,left,status,scale,tol,limit,sorted,false,rows,cols);
    else if(n==24) MicroJacobi<24>().Run(input,sigma,vt,left,status,scale,tol,limit,sorted,false,rows,cols);
    else if(n==32) MicroJacobi<32>().Run(input,sigma,vt,left,status,scale,tol,limit,sorted,false,rows,cols);
    // For N=64 the initial QR already handled row ordering. Mode 2 means
    // that the input is triangular and tail refinement was requested.
    else if(n==64) MicroJacobi<64>().Run(input,sigma,vt,left,status,scale,tol,limit,false,sorted==2,64,64);
#endif
}
