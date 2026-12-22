#pragma once
#include "basis_policy.hpp"
#include "mp_mm.hpp"
#include "mp_stage_storage.hpp"
#include "aclrtlaunch_mp_basis_encode.h"
#include "aclrtlaunch_mp_basis_mm.h"
#include "aclrtlaunch_mp_basis_mirror.h"

namespace triangular {
// Contract for the row product X Y^T. The first Step consumes the original
// upper triangular R on one side. Subsequent Steps consume the same B on
// both sides. All descriptors and scratch refer to a single ACL stream.
class BasisMultiply {
    using Mm=toms25::Mm;
    using Event=toms25::Event;
    void *x,*y,*result;
    const int n,group,shape;
    void *packX=nullptr,*packY=nullptr;
    // Shape 4 is the symmetric Gram of the original upper triangular R.
    // It shares the single encoding and mirror path of a dense Gram.
    bool Gram() const { return shape==1 || shape==4; }
    std::unique_ptr<Mm> dense;
    std::unique_ptr<Event> encoded,computed;
public:
    BasisMultiply(void* b,void* rightT,void* w,int n,bool inputT,BasisProduct mode,bool first,const StageStorage* storage):
        x(inputT?rightT:b),y(inputT?b:rightT),result(w),n(n),
        group(mode==BasisProduct::Rot128?BasisDigits(n):0),
        shape(b==rightT?(first?4:1):(inputT?2:3)) {
        if(mode==BasisProduct::Fp32) {
            dense=std::make_unique<Mm>(x,y,w,n,n,n,false,false,true,n,true);
            return;
        }
        if(n<512 || n%128 || x==w || y==w)
            throw std::logic_error("invalid structured basis product");
        if(group) {
            encoded=std::make_unique<Event>();
            // Between seed completion and the first refresh (or after the
            // refresh), neither digit stack is live. QR starts after W has
            // been published. Each packed half pair occupies one FP32 slot.
            const size_t bytes=size_t(n)*n*4;
            if(storage && storage->input.bytes>=bytes && storage->left.bytes>=bytes) {
                packX=storage->input.ptr;
                packY=Gram()?packX:storage->left.ptr;
                if(packX==x || packX==y || packX==result || packY==x || packY==y ||
                   packY==result || (!Gram() && packX==packY))
                    throw std::logic_error("overlapping basis encodings");
            }
        }
        if(Gram()) computed=std::make_unique<Event>();
    }

    size_t WorkspaceBytes() const {
        if(dense) return dense->WorkspaceBytes();
        // One FP16 pair per FP32 element. A Gram needs only one copy.
        return group && !packX ? size_t(Gram()?4:8)*n*n:0;
    }

    void Run(aclrtStream stream,void* workspace) {
        if(dense) { dense->Run(stream,workspace); return; }
        void* left=x;
        void* right=y;
        if(group) {
            if(packX) {
                // Separate single-input launches allow non-contiguous buffers.
                toms25::Check(aclrtlaunch_mp_basis_encode(40,stream,x,x,packX,n,group),
                              "basis rot128 left");
                if(!Gram()) toms25::Check(aclrtlaunch_mp_basis_encode(40,stream,y,y,packY,n,group),
                                         "basis rot128 right");
                left=packX;
                right=packY;
            } else {
                toms25::Check(aclrtlaunch_mp_basis_encode(40,stream,x,y,workspace,n,group),
                              "basis rot128 encoding");
                left=workspace;
                right=Gram()?workspace:static_cast<char*>(workspace)+size_t(n)*n*4;
            }
            encoded->Record(stream);
        }
        // Launch order publishes complete packed panels to all 20 AICs.
        toms25::Check(aclrtlaunch_mp_basis_mm(20,stream,left,right,result,n,group,shape),
                      "basis row product");
        if(Gram()) {
            computed->Record(stream);
            // All upper tiles are now visible. Each AIV writes only its own
            // lower tile. The destructive QR is the next consumer of result.
            toms25::Check(aclrtlaunch_mp_basis_mirror(40,stream,result,n),"basis Gram mirror");
        }
    }

    void Timings(std::ostream& os,const Event& start,const Event& end) const {
        if(dense) return;
        const Event& first=encoded?*encoded:start;
        const Event& last=computed?*computed:end;
        os<<",\"reuse_pack\":"<<(packX?"true":"false")
          <<",\"pack_ms\":"<<(encoded?first.Since(start):0.f)
          <<",\"cube_ms\":"<<last.Since(first)
          <<",\"mirror_ms\":"<<(computed?end.Since(last):0.f);
    }
};
} // namespace triangular
