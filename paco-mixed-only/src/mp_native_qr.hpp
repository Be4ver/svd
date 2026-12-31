#pragma once
#include <vector>
#include "mp_stage_storage.hpp"
#include "qr_shape_policy.hpp"
#include "rectangular_args.hpp"
#include "batch_qr/config.hpp"
// Row-major FP32 A -> compact upper R and optional thin mathematical Q.
// AIV owns padding/identities/extraction. AIC owns transposes and WY updates.
// The existing 20-AIC/40-AIV panel protocol orders T/W/Y and QR A/Q buffers.
class NativeHouseholderQr {
    const int m,n,mp,np;
    const bool thin,singlePanel,aligned,guarded;
    // Each immutable 184-byte descriptor begins at a 64-byte boundary.
    struct alignas(64) Descriptor { RectangularArgs args; };
    static_assert(sizeof(Descriptor)==192,"unexpected descriptor stride");
    toms25::Buffer packed,qrA,qrQ,tau,t,w,y,eye,transposedR,completion,descriptor;
    toms25::Buffer norms,order;
public:
    // Product packing is dead on entry. Matrix scratch and both digit
    // stacks are free throughout QR. Only an R writer may borrow the
    // partial sums (the final null-space QR must preserve the long side).
    NativeHouseholderQr(void* input,void* qOut,void* rOut,int rows,int cols,
                        const toms25::Buffer& matrix,const triangular::StageStorage& slots,
                        bool inputT=false,bool guardedPanel=false,bool sortRows=false,
                        triangular::QForm form=triangular::QForm::Auto,bool useFastQr=false):
        m(rows),n(cols),mp((m+63)/64*64),np((n+63)/64*64),
        thin(qOut && triangular::UseThinQ(m,n,form)),
        singlePanel(rOut && !inputT && triangular::UseSinglePanel(m,n,form,sortRows)),
        aligned(triangular::AlignedQrIo(m,n,n,sortRows,inputT,singlePanel) &&
                input && input!=qOut && input!=rOut && (!qOut || qOut!=rOut)),
        guarded(guardedPanel),
        packed(useFastQr || inputT || singlePanel || aligned?0:size_t(mp)*np*4,&slots.input),
        qrA(useFastQr || (inputT && n==np)?0:size_t(mp)*np*4,&matrix),
        qrQ(useFastQr || !(qOut && !singlePanel && !(inputT && n==np) && !(aligned && !thin && m==n))
            ?0:size_t(mp)*(thin?np:mp)*4,&slots.left),
        tau(useFastQr?0:np*4),t(useFastQr?0:2*32768*4),
        w(useFastQr?0:(kQdwhWVecTotal+kQdwhWGap+size_t(128)*mp)*4),
        y(useFastQr?0:(singlePanel?size_t(64)*mp+(qOut?64*64:0):size_t(thin?2*np:3*64)*mp)*4),
        eye(useFastQr || inputT?0:128*128*4),
        transposedR(useFastQr || !(rOut && !aligned)?0:size_t(np)*np*4,&slots.partial),
        completion((40+int(guarded))*64),descriptor(sizeof(Descriptor)),
        norms(sortRows?mp*4:0),order(norms.bytes) {
        if(m<n || m>8192 || n<1 || !input || (!rOut && !qOut))
            throw std::runtime_error("invalid native QR shape or buffers");
        if(inputT && (!triangular::TransposedBasis(form) || m!=n || sortRows || rOut ||
                      !qOut || input==qOut))
            throw std::runtime_error("transposed basis QR needs independent square input and Q");
        if(guarded && !singlePanel) throw std::runtime_error("guarded QR needs one aligned panel");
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
        args.reserved=kRectangularNativeQr
            | (sortRows?kRectangularNativeQrSort:0) | (thin?kRectangularNativeQrThin:0);
        if(guarded) args.reserved|=kRectangularGuardedQr;
        if(aligned) {
            args.reserved|=kRectangularNativeQrAligned;
            args.packed=args.raw; // stage 0 only reads the caller's input
            args.work=args.bout;  // stage 1 writes R in place
            if(!thin && m==n) args.qrQ=args.qout;
            // Stage 3 transposes a thin Q directly to qout, never raw.
        }
        if(inputT) {
            args.reserved|=kRectangularNativeQrInputT;
            if(n==np) {
                args.qrA=args.raw;
                args.qrQ=args.qout;
            }
        }
        const Descriptor entry{args};
        descriptor.Upload(&entry);
    }
    void Prepare() { toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"native QR sentinel"); }
    const toms25::Buffer& RowPermutation() const { return order; }
    bool Thin() const { return thin; }
    bool SinglePanel() const { return singlePanel; }
    bool AlignedIo() const { return aligned; }
    void* DescriptorPtr() const { return descriptor.ptr; }
    int CheckCompletion() const {
        std::vector<int64_t> done(completion.bytes/8); completion.Download(done.data());
        for(int lane=0;lane<40;++lane)
            if(done[lane*8]!=0x4e5152 || done[lane*8+1]!=lane)
                throw std::runtime_error("native QR AIV completion missing");
        if(!guarded) return 0;
        const int64_t choice=done[40*8];
        if(choice!=kPanelAccepted && choice!=kPanelSmallPivot && choice!=kPanelLargeInverse)
            throw std::runtime_error("missing guarded QR decision");
        return int(choice);
    }
};
