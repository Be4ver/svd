#pragma once
#include "rectangular_args.hpp"
#include "batch_qr/config.hpp"
#include "rectangular_vector.hpp"
#include "rectangular_cube.hpp"
#include "batch_qr/vector.hpp"
#include "batch_qr/cube.hpp"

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

__aicore__ inline void RectangularVector(const __gm__ RectangularArgs* r, int stage,
    GM_ADDR input, GM_ADDR b=nullptr, GM_ADDR s=nullptr, GM_ADDR v=nullptr,
    GM_ADDR q=nullptr, GM_ADDR order=nullptr)
{
    RectangularVectorStage((GM_ADDR)r->raw,(GM_ADDR)r->packed,(GM_ADDR)r->qrA,
        (GM_ADDR)r->qrQ,(GM_ADDR)r->scale,input,b,s,v,q,order,(GM_ADDR)r->work,
        (GM_ADDR)r->finalQ,(GM_ADDR)r->bout,(GM_ADDR)r->sout,(GM_ADDR)r->vtout,
        (GM_ADDR)r->qout,r->m,r->n,r->batch,stage,r->computeU);
}

__aicore__ inline void RectangularCube(const __gm__ RectangularArgs* r, int stage,
    GM_ADDR q=nullptr)
{
    RectangularCubeStage((GM_ADDR)r->packed,(GM_ADDR)r->qrA,(GM_ADDR)r->qrQ,q,
        (GM_ADDR)r->eye,(GM_ADDR)r->work,(GM_ADDR)r->finalQ,r->m,r->n,r->batch,
        min(r->m,r->n),stage,r->computeU);
}

__aicore__ inline void RectangularQrWindow(const __gm__ RectangularArgs* r,
    int start, int count)
{
    const int mp=(r->m+63)/64*64,np=(r->n+63)/64*64;
    GM_ADDR a=(GM_ADDR)(r->qrA+static_cast<uint64_t>(start)*mp*np*4);
    GM_ADDR q=r->qrQ ? (GM_ADDR)(r->qrQ+static_cast<uint64_t>(start)*mp*mp*4) : nullptr;
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBufPool<TPosition::VECCALC,16> pool;
    pipe.InitBufPool(pool,192*1024);
    qdwh_vec op;
    op.Init(&pool);
    op.SetMatrix(a,(GM_ADDR)r->tau,(GM_ADDR)r->t,(GM_ADDR)r->w,(GM_ADDR)r->y,nullptr,count);
    op.SetComputeQ(r->m>=r->n && r->computeU);
    int m[kSdcGroupMax],n[kSdcGroupMax];
    for(int b=0;b<count;++b) {m[b]=max(mp,np);n[b]=min(mp,np);}
    op.SetDimsBatch(m,n,count);
    op.ComputeAll<false>(40,GetBlockIdx());
#else
    CrossCoreSetFlag<0x2,PIPE_MTE3>(2);
    BatchQrCube op;
    op.Init(a,(GM_ADDR)r->t,(GM_ADDR)r->w,(GM_ADDR)r->y,q,
        max(mp,np),min(mp,np),count,r->m>=r->n && r->computeU);
    op.qr_update<false>();
#endif
}

__aicore__ inline void PrepareRectangular(const __gm__ RectangularArgs* r, GM_ADDR input)
{
    RectangularStamp(r,0);
    RectangularVector(r,0,input);
    blocked_jacobi::DeviceBarrier(); // partial max -> normalization
    RectangularVector(r,3,input);
    blocked_jacobi::DeviceBarrier(); // padded input -> transpose / QR
    if(r->m>=r->n) {
        RectangularCube(r,0);
        blocked_jacobi::DeviceBarrier(); // column-major input -> QR
    }
    RectangularStamp(r,1);
    for(int start=0;start<r->batch;start+=kSdcBatchMax) {
        RectangularQrWindow(r,start,min(kSdcBatchMax,r->batch-start));
        blocked_jacobi::DeviceBarrier(); // QR completion -> workspace reuse
    }
    RectangularStamp(r,2);
    if(r->m>=r->n) {
        RectangularCube(r,1);
        blocked_jacobi::DeviceBarrier(); // transposed R -> extraction
    }
    if(input!=(GM_ADDR)r->work) {
        RectangularVector(r,1,input);
        blocked_jacobi::DeviceBarrier(); // compact R -> Jacobi
    }
    RectangularStamp(r,3);
}

__aicore__ inline void FinishRectangular(const __gm__ RectangularArgs* r,
    GM_ADDR b, GM_ADDR s, GM_ADDR v, GM_ADDR q, GM_ADDR order)
{
    RectangularStamp(r,4);
    if(r->m<r->n || r->computeU) {
        RectangularCube(r,2,q);
        blocked_jacobi::DeviceBarrier(); // recovered factors -> final Vector output
    }
    RectangularVector(r,2,nullptr,b,s,v,q,order);
    blocked_jacobi::DeviceBarrier(); // final output -> host
    RectangularStamp(r,5);
}


