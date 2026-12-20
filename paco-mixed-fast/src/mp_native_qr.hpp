#pragma once
#include <vector>
#include "mp_mm.hpp"
#include "qr_shape_policy.hpp"
#include "rectangular_args.hpp"
#include "batch_qr/config.hpp"
#include "aclrtlaunch_blocked_jacobi_fused.h"
#if SVD_SINGLE_PANEL_QR
#include "aclrtlaunch_mp_panel_qr.h"
#endif
#if SVD_INPLACE_BASIS_QR
#include "aclrtlaunch_mp_basis_qr.h"
#endif

// Row-major FP32 A -> compact upper R and optional thin mathematical Q.
// AIV owns padding/identities/extraction. AIC owns transposes and WY updates.
// The existing 20-AIC/40-AIV panel protocol orders T/W/Y and QR A/Q buffers.
class NativeHouseholderQr {
    static int CheckedLaunches(int n) {
        if(n<1 || n>9) throw std::runtime_error("native QR requires 1..9 launches");
        return n;
    }
    const int m,n,mp,np,calls;
    const bool thin,transposed,singlePanel,aligned,guarded;
    // Each immutable 184-byte descriptor begins at a 64-byte boundary.
    struct alignas(64) Descriptor { RectangularArgs args; };
    static_assert(sizeof(Descriptor)==192,"unexpected descriptor stride");
    toms25::Buffer packed,qrA,qrQ,tau,t,w,y,eye,transposedR,completion,descriptor;
    toms25::Buffer norms,order;
public:
    NativeHouseholderQr(void* input,void* qOut,void* rOut,int rows,int cols,int inputLd,int launches=1,
                        const NativeHouseholderQr* reuse=nullptr,bool sortRows=false,
                        triangular::QForm form=triangular::QForm::Full,
                        bool inputT=false,void* lastInputT=nullptr,bool guardedPanel=false,
                        bool projectedColumns=false,void* rightBasis=nullptr,
                        const toms25::Buffer* matrixScratch=nullptr):
        m(rows),n(cols),mp((m+63)/64*64),np((n+63)/64*64),calls(CheckedLaunches(launches)),
        thin(qOut && triangular::UseThinQ(m,n,form)),transposed(inputT),
        singlePanel(rOut && !inputT && inputLd==n && triangular::UseSinglePanel(m,n,form,sortRows)),
        aligned(triangular::AlignedQrIo(m,n,inputLd,sortRows,inputT,singlePanel) &&
                input && input!=qOut && input!=rOut && (!qOut || qOut!=rOut)),
        guarded(guardedPanel),
        packed(inputT || singlePanel || aligned?0:static_cast<size_t>(mp)*np*4,reuse?&reuse->packed:nullptr),
        qrA((inputT && n==np) || projectedColumns?0:static_cast<size_t>(mp)*np*4,reuse?&reuse->qrA:matrixScratch),
        qrQ(qOut && !singlePanel && !(inputT && n==np) && !(aligned && !thin && m==n)
            ?static_cast<size_t>(mp)*(thin?np:mp)*4:0,
            reuse?&reuse->qrQ:nullptr),tau(np*4),t(2*32768*4),
        w((kQdwhWVecTotal+kQdwhWGap+static_cast<size_t>(128)*mp)*4),
        y((singlePanel?size_t(64)*mp+(qOut?64*64:0):static_cast<size_t>(thin?2*np:3*64)*mp)*4),
        eye(inputT?0:128*128*4),
        transposedR(rOut && !aligned?static_cast<size_t>(np)*np*4:0,reuse?&reuse->transposedR:nullptr),
        completion((calls*40+int(guarded))*64),descriptor(calls*sizeof(Descriptor)),
        norms(sortRows?mp*4:0),order(norms.bytes) {
        if(m<n || m>8192 || n<1 || (inputLd!=n && inputLd!=(n+31)/32*32))
            throw std::runtime_error("unsupported native QR shape/stride");
        if((sortRows && inputLd!=n) || (!rOut && !qOut))
            throw std::runtime_error("invalid native QR order or missing outputs");
        if((lastInputT && !inputT) || (inputT && (!triangular::TransposedBasis(form) ||
            m!=n || inputLd!=n || sortRows || rOut || !qOut || !input ||
            input==qOut || lastInputT==qOut)))
            throw std::runtime_error("transposed basis QR needs independent square input and Q");
        if(guarded && (!singlePanel || calls!=1))
            throw std::runtime_error("guarded QR requires one aligned tall panel");
        if(projectedColumns && (inputT || sortRows || guarded || m<=n || m!=mp || n!=np ||
            inputLd!=n || !input || !rOut || input==rOut || input==qOut || qOut==rOut || calls!=1))
            throw std::runtime_error("column-major projection needs one private, aligned tall input");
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
        if(singlePanel) {
            if(!input || input==qOut || input==rOut || qOut==rOut)
                throw std::runtime_error("single panel QR requires disjoint input and outputs");
            args.packed=args.raw;
            args.qrQ=args.qout;
        }
        args.ticks=reinterpret_cast<uint64_t>(completion.ptr);
        args.m=m; args.n=n; args.batch=1; args.computeU=qOut?1:0;
        args.abiVersion=kRectangularArgsAbiVersion;
        args.rowNorms=reinterpret_cast<uint64_t>(norms.ptr);
        args.rowOrder=reinterpret_cast<uint64_t>(order.ptr);
        args.reserved=kRectangularNativeQr | (inputLd!=n?kRectangularNativeQrPadded32:0)
            | (sortRows?kRectangularNativeQrSort:0) | (thin?kRectangularNativeQrThin:0);
        if(guarded) args.reserved|=kRectangularGuardedQr;
        if(projectedColumns) {
            args.reserved|=kRectangularProjectedColumns;
            args.qrA=args.raw;
        }
        if(aligned) {
            args.reserved|=kRectangularNativeQrAligned;
            args.packed=args.raw; // stage 0 only reads the caller's input
            args.work=args.bout;  // stage 1 writes R in place
            if(!thin && m==n) args.qrQ=args.qout;
            // Stage 3 transposes a thin Q directly to qout, never raw.
        }
        // The ACL stream serializes the matrix scratch. Per-call diagnostics
        // remain live until the host checks all 40 lanes of every launch.
        std::vector<Descriptor> descriptors(calls,Descriptor{args});
        for (int i=0; i<calls; ++i) descriptors[i].args.ticks += i*40*64;
        // The last descriptor is reserved for QR(B^T), even when it
        // runs before later left iterations. Route its Q straight into
        // persistent V. All other descriptors continue to share Q.
        if(rightBasis) {
            if(calls<2 || m!=n || !qOut || rOut || sortRows || singlePanel ||
               rightBasis==input || rightBasis==lastInputT || rightBasis==qOut)
                throw std::logic_error("invalid persistent right QR destination");
            auto& last=descriptors.back().args;
            last.qout=reinterpret_cast<uint64_t>(rightBasis);
            if(last.qrQ==args.qout) last.qrQ=last.qout;
        }
        if(inputT) {
            if(lastInputT) descriptors.back().args.raw=reinterpret_cast<uint64_t>(lastInputT);
            for(auto& d:descriptors) {
                d.args.reserved|=kRectangularNativeQrInputT;
                if(n==np) {
                    // W (or the pre-refresh B) dies as Householder starts.
                    // The full square Q already has the output layout.
                    d.args.qrA=d.args.raw;
                    d.args.qrQ=d.args.qout;
                }
            }
        }
        descriptor.Upload(descriptors.data());
    }
    void Prepare() { toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"native QR sentinel"); }
    const toms25::Buffer& RowPermutation() const { return order; }
    bool Thin() const { return thin; }
    bool SinglePanel() const { return singlePanel; }
    bool AlignedIo() const { return aligned; }
    void Run(aclrtStream stream,int index=0) {
        if (index < 0 || index >= calls) throw std::runtime_error("invalid native QR index");
        auto* args = static_cast<char*>(descriptor.ptr) + index*sizeof(Descriptor);
#if SVD_SINGLE_PANEL_QR
        if(singlePanel) {
            toms25::Check(aclrtlaunch_mp_panel_qr(20,stream,args),"single-panel QR launch");
            return;
        }
#endif
#if SVD_INPLACE_BASIS_QR
        if(transposed) {
            toms25::Check(aclrtlaunch_mp_basis_qr(20,stream,args),"column-major basis QR launch");
            return;
        }
#endif
        toms25::Check(aclrtlaunch_blocked_jacobi_fused(20,stream,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
            n,n,1,16,1,1,1e-6f,0,-1,0,1,0,2,args,20),"native blocked QR launch");
    }
    int CheckCompletion() const {
        std::vector<int64_t> done(completion.bytes/8); completion.Download(done.data());
        for(int lane=0;lane<calls*40;++lane)
            if(done[lane*8]!=0x4e5152 || done[lane*8+1]!=lane%40)
                throw std::runtime_error("native QR AIV completion missing");
        if(!guarded) return 0;
        const int64_t choice=done[40*8];
        if(choice!=kPanelAccepted && choice!=kPanelSmallPivot && choice!=kPanelLargeInverse)
            throw std::runtime_error("missing guarded QR decision");
        return int(choice);
    }
};
