#pragma once
#include <vector>
#include "mp_mm.hpp"
#include "rectangular_args.hpp"
#include "batch_qr/config.hpp"
#include "aclrtlaunch_blocked_jacobi_fused.h"

// Row-major FP32 A -> compact upper R and optional thin mathematical Q.
// AIV owns padding/identities/extraction. AIC owns transposes and WY updates.
// The existing 20-AIC/40-AIV panel protocol orders T/W/Y and QR A/Q buffers.
class NativeHouseholderQr {
    static int CheckedLaunches(int n) {
        if(n<1 || n>9) throw std::runtime_error("native QR requires 1..9 launches");
        return n;
    }
    const int m,n,mp,np,calls;
    // Each immutable 184-byte descriptor begins at a 64-byte boundary.
    struct alignas(64) Descriptor { RectangularArgs args; };
    static_assert(sizeof(Descriptor)==192,"unexpected descriptor stride");
    toms25::Buffer packed,qrA,qrQ,tau,t,w,y,eye,transposedR,completion,descriptor;
public:
    NativeHouseholderQr(void* input,void* qOut,void* rOut,int rows,int cols,int inputLd,int launches=1,
                        const NativeHouseholderQr* reuse=nullptr):
        m(rows),n(cols),mp((m+63)/64*64),np((n+63)/64*64),calls(CheckedLaunches(launches)),
        packed(static_cast<size_t>(mp)*np*4,reuse?&reuse->packed:nullptr),
        qrA(packed.bytes,reuse?&reuse->qrA:nullptr),
        qrQ(qOut?static_cast<size_t>(mp)*mp*4:0,reuse?&reuse->qrQ:nullptr),tau(np*4),t(2*32768*4),
        w((kQdwhWVecTotal+kQdwhWGap+static_cast<size_t>(128)*mp)*4),
        y(static_cast<size_t>(3)*64*mp*4),eye(128*128*4),
        transposedR(static_cast<size_t>(np)*np*4,reuse?&reuse->transposedR:nullptr),
        completion(calls*40*64),descriptor(calls*sizeof(Descriptor)) {
        if(m<n || m>8192 || n<1 || (inputLd!=n && inputLd!=(n+31)/32*32))
            throw std::runtime_error("unsupported native QR shape/stride");
        RectangularArgs args{};
        args.raw=reinterpret_cast<uint64_t>(input);
        args.packed=reinterpret_cast<uint64_t>(packed.ptr);
        args.qrA=reinterpret_cast<uint64_t>(qrA.ptr);
        args.qrQ=reinterpret_cast<uint64_t>(qrQ.ptr);
        args.tau=reinterpret_cast<uint64_t>(tau.ptr);
        args.t=reinterpret_cast<uint64_t>(t.ptr);
        args.w=reinterpret_cast<uint64_t>(w.ptr);
        args.y=reinterpret_cast<uint64_t>(y.ptr);
        args.eye=reinterpret_cast<uint64_t>(eye.ptr);
        args.work=reinterpret_cast<uint64_t>(transposedR.ptr);
        args.bout=reinterpret_cast<uint64_t>(rOut);
        args.qout=reinterpret_cast<uint64_t>(qOut);
        args.ticks=reinterpret_cast<uint64_t>(completion.ptr);
        args.m=m; args.n=n; args.batch=1; args.computeU=qOut?1:0;
        args.abiVersion=kRectangularArgsAbiVersion;
        args.reserved=kRectangularNativeQr | (inputLd!=n?kRectangularNativeQrPadded32:0);
        // The ACL stream serializes the matrix scratch. Per-call diagnostics
        // remain live until the host checks all 40 lanes of every launch.
        std::vector<Descriptor> descriptors(calls,Descriptor{args});
        for (int i=0; i<calls; ++i) descriptors[i].args.ticks += i*40*64;
        descriptor.Upload(descriptors.data());
    }
    void Prepare() { toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"native QR sentinel"); }
    void Run(aclrtStream stream,int index=0) {
        if (index < 0 || index >= calls) throw std::runtime_error("invalid native QR index");
        auto* args = static_cast<char*>(descriptor.ptr) + index*sizeof(Descriptor);
        toms25::Check(aclrtlaunch_blocked_jacobi_fused(20,stream,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
            n,n,1,16,1,1,1e-6f,0,-1,0,1,0,2,args,20),"native blocked QR launch");
    }
    void CheckCompletion() const {
        std::vector<int64_t> done(calls*40*8); completion.Download(done.data());
        for(int lane=0;lane<calls*40;++lane)
            if(done[lane*8]!=0x4e5152 || done[lane*8+1]!=lane%40)
                throw std::runtime_error("native QR AIV completion missing");
    }
};
