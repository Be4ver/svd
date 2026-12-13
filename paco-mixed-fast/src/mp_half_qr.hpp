#pragma once
#include "mp_mm.hpp"
#include "aclrtlaunch_mp_half_qr.h"

// QR1 only: FP16 matrix/R in GM, FP32 reflectors and local reductions. No Q.
class HalfHouseholderQr {
    void* input;void* output;int m,n,ld;
    toms25::Buffer matrix,y,tau,completion;
public:
    HalfHouseholderQr(void* a,void* r,int rows,int cols,int stride):
        input(a),output(r),m(rows),n(cols),ld(stride),
        matrix(static_cast<size_t>((m+63)/64*64)*n*2),
        y(static_cast<size_t>(64)*((m+63)/64*64)*4),tau(64*8*4),completion(40*64) {}
    void Prepare() { toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"half QR sentinel"); }
    void Run(aclrtStream stream) {
        toms25::Check(aclrtlaunch_mp_half_qr(20,stream,input,matrix.ptr,y.ptr,tau.ptr,
            output,completion.ptr,m,n,ld),"FP16 panel Householder QR");
    }
    void CheckCompletion() const {
        std::vector<int64_t> done(40*8);completion.Download(done.data());
        for(int lane=0;lane<40;++lane)
            if(done[lane*8]!=0x485152 || done[lane*8+1]!=lane)
                throw std::runtime_error("half QR AIV completion missing");
    }
};
