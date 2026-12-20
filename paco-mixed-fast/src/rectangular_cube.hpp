#pragma once
#include <kernel_operator.h>
using namespace AscendC;
#include "batch_qr/gemm.hpp"
__aicore__ inline void RectangularCubeStage(
    GM_ADDR packed,GM_ADDR qrA,GM_ADDR qrQ,GM_ADDR squareQ,GM_ADDR eye,
    GM_ADDR work,GM_ADDR finalQ,int m,int n,int batch,int qstride,int stage,int computeU,
    bool aligned=false)
{
#ifdef __DAV_C220_CUBE__
    GlobalTensor<float> p,h,z,q,e,w,fq;
    p.SetGlobalBuffer((__gm__ float*)packed); h.SetGlobalBuffer((__gm__ float*)qrA);
    z.SetGlobalBuffer((__gm__ float*)qrQ); q.SetGlobalBuffer((__gm__ float*)squareQ);
    e.SetGlobalBuffer((__gm__ float*)eye); w.SetGlobalBuffer((__gm__ float*)work);
    fq.SetGlobalBuffer((__gm__ float*)finalQ);
    const int mp=(m+63)/64*64,np=(n+63)/64*64,k=min(m,n);
    const int cid=GetBlockIdx(),cores=GetBlockNum();
    TPipe pipe; BatchQrMatmul<float,float,float> mm; mm.Init(&pipe);
    if(stage<2) {
        // stage 0: padded A -> column-major QR. stage 1: R^T -> R.
        const int rows=np,cols=stage==0?mp:np;
        const int nr=(rows+127)/128,nc=(cols+127)/128;
        mm.BeginIdentityTranspose(e);
        for(int64_t job=cid;job<static_cast<int64_t>(batch)*nr*nc;job+=cores) {
            const int b=job/(nr*nc),t=job%(nr*nc),r=t/nc*128,c=t%nc*128;
            // Every tile strictly below the diagonal consists entirely
            // of entries that the AIVs zero after all FIX writes retire.
            if(aligned && stage==1 && c<r) continue;
            const int64_t base=static_cast<int64_t>(b)*mp*np;
            mm.SetMatrixLd(e,(stage==0?p:h)[base],(stage==0?h:w)[stage==0?base:static_cast<int64_t>(b)*np*np],cols,128,128,stage==0?np:mp);
            mm.TransposeResidentIdentity(c*(stage==0?np:mp)+r,r*cols+c,min(128,rows-r),min(128,cols-c));
        }
        mm.EndIdentityTranspose();
    } else if(stage==3) {
        // p is either the old input pack or the final thin Q destination.
        const int nr=(mp+127)/128,nc=(np+127)/128;
        mm.BeginIdentityTranspose(e);
        mm.SetMatrixLd(e,z,p,np,128,128,mp);
        for(int job=cid;job<nr*nc;job+=cores) {
            const int r=job/nc*128,c=job%nc*128;
            mm.TransposeResidentIdentity(c*mp+r,r*np+c,min(128,mp-r),min(128,np-c));
        }
        mm.EndIdentityTranspose();
    } else if(m<n) {
        const int nr=(k+127)/128,nc=(np+127)/128;
        for(int64_t job=cid;job<static_cast<int64_t>(batch)*nr*nc;job+=cores) {
            const int b=job/(nr*nc),t=job%(nr*nc),r=t/nc*128,c=t%nc*128;
            mm.SetMatrixLd(q[static_cast<int64_t>(b)*qstride*qstride],p[static_cast<int64_t>(b)*mp*np],w[static_cast<int64_t>(b)*mp*np],np,qstride,qstride,np);
            for(int kc=0;kc<k;kc+=128)
                mm.Process(r*qstride+kc,kc*np+c,r*np+c,min(128,k-r),min(128,np-c),min(128,k-kc),-1,false,kc!=0);
        }
    } else if(computeU) {
        const int nr=(k+127)/128,nc=(mp+127)/128;
        for(int64_t job=cid;job<static_cast<int64_t>(batch)*nr*nc;job+=cores) {
            const int b=job/(nr*nc),t=job%(nr*nc),r=t/nc*128,c=t%nc*128;
            mm.SetMatrixLd(q[static_cast<int64_t>(b)*qstride*qstride],z[static_cast<int64_t>(b)*mp*mp],fq[static_cast<int64_t>(b)*mp*mp],mp,qstride,qstride,mp);
            for(int kc=0;kc<k;kc+=128)
                mm.Process(r*qstride+kc,c*mp+kc,r*mp+c,min(128,k-r),min(128,mp-c),min(128,k-kc),-1,true,kc!=0);
        }
        const int br=(mp-k+127)/128;
        mm.BeginIdentityTranspose(e);
        for(int64_t job=cid;job<static_cast<int64_t>(batch)*br*nc;job+=cores) {
            const int b=job/(br*nc),t=job%(br*nc),r=k+t/nc*128,c=t%nc*128;
            mm.SetMatrixLd(e,z[static_cast<int64_t>(b)*mp*mp],fq[static_cast<int64_t>(b)*mp*mp],mp,128,128,mp);
            mm.TransposeResidentIdentity(c*mp+r,r*mp+c,min(128,mp-r),min(128,mp-c));
        }
        mm.EndIdentityTranspose();
    }
#endif
}
