#pragma once
#include "rectangular_args.hpp"
#include "batch_qr/config.hpp"
#include "rectangular_vector.hpp"
#include "rectangular_cube.hpp"
#include "batch_qr/vector.hpp"
#include "batch_qr/cube.hpp"
#if SVD_STREAM_WY
#include "panel_wy.hpp"
#endif

// Only AIV0 publishes timestamps. Each timestamp follows the phase barrier,
// so it includes completion of every producer, including otherwise idle cores.
__aicore__ inline void RectangularStamp(const __gm__ RectangularArgs* r, int phase)
{
#ifdef __DAV_C220_VEC__
    if (GetBlockIdx() == 0) {
        GlobalTensor<int64_t> ticks;
        ticks.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(r->ticks));
        ticks.SetValue(phase * 8, GetSystemCycle());
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(ticks[phase * 8]);
    }
#endif
}

__aicore__ inline bool AlignedNativeQr(const __gm__ RectangularArgs* r) {
#if SVD_ALIGNED_QR_IO
    return (r->reserved & kRectangularNativeQrAligned)!=0;
#else
    return false;
#endif
}

__aicore__ inline void RectangularVector(const __gm__ RectangularArgs* r, int stage,
    GM_ADDR input, GM_ADDR b=nullptr, GM_ADDR s=nullptr, GM_ADDR v=nullptr,
    GM_ADDR q=nullptr, GM_ADDR order=nullptr, bool skipQ=false)
{
    const int wantU = skipQ ? 0 : r->computeU;
    RectangularVectorStage((GM_ADDR)r->raw,(GM_ADDR)r->packed,(GM_ADDR)r->qrA,
        (GM_ADDR)r->qrQ,(GM_ADDR)r->scale,(GM_ADDR)r->rowNorms,(GM_ADDR)r->rowOrder,
        (GM_ADDR)r->inverseRowOrder,input,b,s,v,q,order,(GM_ADDR)r->work,
        (GM_ADDR)r->finalQ,(GM_ADDR)r->bout,(GM_ADDR)r->sout,(GM_ADDR)r->vtout,
        (GM_ADDR)r->qout,r->m,r->n,r->batch,stage,wantU,
        blocked_jacobi::RectangularPreserveSmallVt(r->reserved),(GM_ADDR)r->eye,
        r->reserved & kRectangularNativeQrPadded32 ? (r->n+31)/32*32 : r->n,
        wantU && (r->reserved & kRectangularNativeQrThin)!=0,
        AlignedNativeQr(r) || (stage==8 && (r->reserved & kRectangularProjectedColumns)));
}

__aicore__ inline void RectangularCube(const __gm__ RectangularArgs* r, int stage,
    GM_ADDR q=nullptr)
{
    // Stage 0 consumes raw A read-only. The thin transpose at stage 3
    // must target the final Q when there is no reusable input pack.
    const bool aligned=AlignedNativeQr(r);
    const uint64_t io=(aligned && stage==3)?r->qout:r->packed;
    RectangularCubeStage((GM_ADDR)io,(GM_ADDR)r->qrA,(GM_ADDR)r->qrQ,q,
        (GM_ADDR)r->eye,(GM_ADDR)r->work,(GM_ADDR)r->finalQ,r->m,r->n,r->batch,
        min(r->m,r->n),stage,r->computeU,aligned);
}

template<bool squareBasis=false>
__aicore__ inline void RectangularQrWindow(const __gm__ RectangularArgs* r,
    int start, int count, bool skipQ=false, int limit=0)
{
    const int mp=(r->m+63)/64*64,np=squareBasis?mp:(r->n+63)/64*64;
    const bool wantQ=(squareBasis || (r->m>=r->n && r->computeU)) && !skipQ;
    const bool thin=wantQ && !squareBasis && (r->reserved & kRectangularNativeQrThin)!=0;
    GM_ADDR a=(GM_ADDR)(r->qrA+static_cast<uint64_t>(start)*mp*np*4);
    GM_ADDR q=r->qrQ ? (GM_ADDR)(r->qrQ+static_cast<uint64_t>(start)*mp*mp*4) : nullptr;
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBufPool<TPosition::VECCALC,16> pool;
    pipe.InitBufPool(pool,192*1024);
    qdwh_vec op;
    op.Init(&pool);
    op.SetMatrix(a,(GM_ADDR)r->tau,(GM_ADDR)r->t,(GM_ADDR)r->w,(GM_ADDR)r->y,nullptr,count);
    op.SetComputeQ(wantQ,thin);
    int m[kSdcGroupMax],n[kSdcGroupMax];
    const int activeN=(limit>0 && limit<min(mp,np))?limit:min(mp,np);
    for(int b=0;b<count;++b) {m[b]=max(mp,np);n[b]=activeN;}
    op.SetDimsBatch(m,n,count);
    op.ComputeAll<false>(40,GetBlockIdx());
#else
    CrossCoreSetFlag<0x2,PIPE_MTE3>(2);
    BatchQrCube op;
    op.Init(a,(GM_ADDR)r->t,(GM_ADDR)r->w,(GM_ADDR)r->y,q,
        max(mp,np),min(mp,np),count,wantQ,thin,limit);
    op.qr_update<false>();
#endif
}

__aicore__ inline void PrepareRectangular(const __gm__ RectangularArgs* r, GM_ADDR input)
{
    RectangularStamp(r,0);
    RectangularVector(r,0,input);
    blocked_jacobi::DeviceBarrier(); // per-AIV max partials -> safe matrix scales
    RectangularVector(r,3,input);
    blocked_jacobi::DeviceBarrier(); // safe matrix scales and row norms
    RectangularStamp(r,1);
    RectangularVector(r,4,input);
    blocked_jacobi::DeviceBarrier(); // sorted-to-original and inverse row maps
    RectangularStamp(r,2);
    RectangularVector(r,5,input);
    blocked_jacobi::DeviceBarrier(); // permuted normalized rows -> transpose / QR
    if(r->m>=r->n) {
        RectangularCube(r,0);
        blocked_jacobi::DeviceBarrier(); // column-major input -> QR
    }
    RectangularStamp(r,3);
    for(int start=0;start<r->batch;start+=kSdcBatchMax) {
        RectangularQrWindow(r,start,min(kSdcBatchMax,r->batch-start));
        blocked_jacobi::DeviceBarrier(); // QR completion -> workspace reuse
    }
    RectangularStamp(r,4);
    if(r->m>=r->n) {
        RectangularCube(r,1);
        blocked_jacobi::DeviceBarrier(); // transposed R -> extraction
    }
    if(input!=(GM_ADDR)r->work) {
        RectangularVector(r,1,input);
        blocked_jacobi::DeviceBarrier(); // compact R -> Jacobi
    }
    RectangularStamp(r,5);
}

__aicore__ inline void FinishRectangular(const __gm__ RectangularArgs* r,
    GM_ADDR b, GM_ADDR s, GM_ADDR v, GM_ADDR q, GM_ADDR order)
{
    RectangularStamp(r,6);
    // Tall Q is a product. Wide Q already is the small Jacobi basis.
    // On wide inputs only Vt or B_rot consumes the recovered Q*A.
    if(r->m<r->n ? (r->vtout || r->bout) : r->computeU!=0) {
        RectangularCube(r,2,q);
        blocked_jacobi::DeviceBarrier(); // recovered factors -> final Vector output
    }
    RectangularVector(r,2,nullptr,b,s,v,q,order);
    blocked_jacobi::DeviceBarrier(); // final output -> host
    RectangularStamp(r,7);
}

// Internal phase 3. All 20 AIC and 40 AIV endpoints execute each barrier.
// Host stream order releases B0, then this phase releases R2 and QV^T.
// ticks is private 40-cache-line completion storage, reset before every launch.
__aicore__ inline void PrepareMixedQr2(const __gm__ RectangularArgs* r) {
    RectangularVector(r,6,nullptr);
    blocked_jacobi::DeviceBarrier(); // B0 padding and QV identity -> QR
    RectangularQrWindow(r,0,1);
    blocked_jacobi::DeviceBarrier(); // QR factors -> R2 transpose
    RectangularCube(r,1);
    blocked_jacobi::DeviceBarrier(); // row-major R2 -> compact R2/QV^T
    RectangularVector(r,7,nullptr);
    blocked_jacobi::DeviceBarrier(); // every factor row -> completion
#ifdef __DAV_C220_VEC__
    GlobalTensor<int64_t> done;
    done.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(r->ticks));
    const int lane=GetBlockIdx();
    done.SetValue(lane*8,0x515232);
    done.SetValue(lane*8+1,lane);
    DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE,
        DcciDst::CACHELINE_OUT>(done[lane*8]);
#endif
    blocked_jacobi::DeviceBarrier(); // all 40 completion publications -> host
}

__aicore__ inline void PublishNativeQr(const __gm__ RectangularArgs* r) {
#ifdef __DAV_C220_VEC__
    GlobalTensor<int64_t> done;
    done.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(r->ticks));
    const int lane=GetBlockIdx();
    done.SetValue(lane*8,0x4e5152);
    done.SetValue(lane*8+1,lane);
    DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE,
        DcciDst::CACHELINE_OUT>(done[lane*8]);
#endif
    blocked_jacobi::DeviceBarrier(); // all 40 AIV publications -> host
}

// Keep the two layouts in different entry points so the new branch cannot
// affect instruction selection inside the general Jacobi kernel. Every
// barrier includes the 20 AIC and 40 AIV endpoints, including idle lanes.
template<bool inputT=false>
__aicore__ inline void PrepareNativeQr(const __gm__ RectangularArgs* r, bool skipQ=false, int limit=0) {
    const bool wantQ = r->computeU && !skipQ;
    const bool thin = wantQ && (r->reserved & kRectangularNativeQrThin)!=0;
    if(!inputT && (r->reserved & kRectangularNativeQrSort)) {
        RectangularVector(r,10,nullptr);
        blocked_jacobi::DeviceBarrier(); // scaled row norms from 40 AIVs -> sort owner
        RectangularVector(r,4,nullptr);
        blocked_jacobi::DeviceBarrier(); // sorted row indices -> all 40 packers
    }
    if constexpr (inputT) {
        // Same column-major layout as the second QR of the one-sided solver.
        // Each AIV prepares its own identity rows and any unaligned input.
        RectangularVector(r,6,nullptr);
    } else {
        RectangularVector(r,8,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,skipQ);
        // A disposable AV may already have the exact column-major layout.
        // Stage 8 then writes only the identities. Both paths publish them
        // at the common barrier below before any panel may begin.
        if(!(r->reserved & kRectangularProjectedColumns)) {
            blocked_jacobi::DeviceBarrier(); // AIV padded A / identities -> AIC transpose
            RectangularCube(r,0);
        }
    }
    blocked_jacobi::DeviceBarrier(); // column-major A and Q -> panel owners
#if SVD_STREAM_WY && defined(__DAV_C220_VEC__)
    panel_wy::Window(r,skipQ,limit);
#else
    RectangularQrWindow<inputT>(r,0,1,skipQ,limit);
#endif
    blocked_jacobi::DeviceBarrier(); // all panel and Q writes -> output readers
    if constexpr (!inputT) {
        if(r->bout) RectangularCube(r,1);
        if(thin) RectangularCube(r,3);
        blocked_jacobi::DeviceBarrier(); // row-major R and Q -> compact outputs
    }
    const bool qReady=!wantQ || (AlignedNativeQr(r) &&
        (r->qrQ==r->qout || thin));
    if((!inputT || r->qrQ!=r->qout) && (!qReady || r->bout)) {
        RectangularVector(r,9,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,skipQ);
        blocked_jacobi::DeviceBarrier(); // outputs -> private completion publication
    }
    PublishNativeQr(r);
}
