#include "fused_common.hpp"
#include "rectangular_device.hpp"
#include "guarded_panel.hpp"
#include "panel_r.hpp"

using namespace AscendC;
using blocked_jacobi::DeviceBarrier;

namespace {
#ifdef __DAV_C220_VEC__
__aicore__ inline void PrepareIdentities(const __gm__ RectangularArgs* r) {
    RectVector op;
    op.Init(128);
    GlobalTensor<float> eye;
    eye.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->eye));
    op.Identity(eye,128);
    if(r->computeU) {
        // Only the first 64 rows need an additive identity. The rest of
        // Q is overwritten by FIX, including on subsequent invocations.
        GlobalTensor<float> q;
        q.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->qout));
        op.Identity(q,64);
    }
}

__aicore__ inline void ExtractPanelR(const __gm__ RectangularArgs* r) {
    RectVector op;
    op.Init(64);
    GlobalTensor<float> src,dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->work));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->bout));
    op.ExtractNativeR(src,dst,64,64);
}
#endif

#ifdef __DAV_C220_CUBE__
// H = I + Y^T T Y. Only the leading 64 columns of H are required,
// so Z = T * Y[:, :64] has a fixed extent, even when m is 8000.
__aicore__ inline void FormPanelQ(const __gm__ RectangularArgs* r) {
    const int m=r->m,core=GetBlockIdx();
    GlobalTensor<float> y,t,q;
    y.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->y));
    t.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->t));
    q.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(r->qout));
    auto z=y[64*m];
    TPipe pipe;
    BatchQrMatmul<float,float,float> mm;
    mm.Init(&pipe);
    if(core<4) {
        mm.SetMatrixLd(t,y,z,64,64,64,m);
        mm.Process(core*16*64,0,core*16*64,16,64,64,-1,false,false);
    }
    // Four producers of disjoint row bands publish Z to all 20 AICs.
    CrossCoreSetFlag<0x0,PIPE_FIX>(3);
    CrossCoreWaitFlag(3);
    // The transposed ND load needs all 64 K lanes in a square left tile.
    constexpr int band=64;
    mm.SetMatrixLdM(y,z,q,m,64,64,m,64);
    for(int row=core*band;row<m;row+=GetBlockNum()*band)
        mm.Process(row,0,row*64,band,64,64,-1,false,row<64,true);
}
#endif
} // namespace

extern "C" __global__ __aicore__ void mp_panel_qr(GM_ADDR descriptor) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const auto* r=reinterpret_cast<const __gm__ RectangularArgs*>(descriptor);
    if(r->n!=64 || r->m<=64 || r->m>panel_r::heightLimit || r->m%64 || !r->bout || r->raw!=r->packed ||
       r->qrQ!=r->qout || r->rowOrder || r->batch!=1) return;
    if((r->reserved & kRectangularGuardedQr) && guarded_panel::Try(r)) {
        PublishNativeQr(r);
        return;
    }
#ifdef __DAV_C220_VEC__
    PrepareIdentities(r);
#endif
    if(!(r->reserved & kRectangularProjectedColumns)) {
        DeviceBarrier(); // eye and optional Q prefix -> AIC
        RectangularCube(r,0); // use the immutable FP32 input directly
    }
    DeviceBarrier(); // transposed input -> AIV Householder panel
#ifdef __DAV_C220_VEC__
    if(!r->computeU) panel_r::Run(r);
#if SVD_STREAM_WY
    else panel_wy::Run(r,r->m,0,0,0);
#else
    else RectangularQrWindow(r,0,1);
#endif
#elif !SVD_STREAM_WY
    // Only the full WY path needs the paired QR handshake. During
    // the R-only panel, all 20 AICs go straight to the next device barrier.
    if(r->computeU) {
        CrossCoreSetFlag<0x2,PIPE_MTE3>(2);
        CrossCoreWaitFlag(1);
    }
#endif
    DeviceBarrier(); // all panel writers, including T, Y and R -> AIC
#ifdef __DAV_C220_CUBE__
    if(r->computeU) FormPanelQ(r);
#endif
    RectangularCube(r,1);
    DeviceBarrier(); // all FIX writes to Q and row-major R -> extraction
#ifdef __DAV_C220_VEC__
    ExtractPanelR(r);
#endif
    DeviceBarrier();
    PublishNativeQr(r);
}
