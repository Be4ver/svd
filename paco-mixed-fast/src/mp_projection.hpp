#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include "mp_mm.hpp"
#include "projection_contract.hpp"
#if !defined(SVD_FLOAT_PROJECTION)
#include <aclnnop/aclnn_quant_matmul_v3.h>
#endif
#include "aclrtlaunch_mp_projection.h"

namespace triangular {
// Two backends share the packed-plane layout, single-stream lifetime
// and Horner reduction. Bounds for all digit dots are checked in the
// descriptor. No full matrix is transferred back for the projection.
class RefreshProjection {
    static constexpr int digits = projection_contract::kDigits;
    static constexpr int actors = projection_contract::kLanes;
    static constexpr int line = projection_contract::kLineBytes;
#if defined(SVD_FLOAT_PROJECTION)
    struct UnitScale { aclTensor* tensor=nullptr; } unit;
    struct SliceProduct {
        toms25::Tensor a,b,c;
        uint64_t bytes=0;
        aclOpExecutor* executor=nullptr;
        SliceProduct(void* l,void* x,void* y,int m,int n,int k,aclTensor*):
            a(l,k,m,true), b(x,k,n), c(y,m,n) {
            toms25::Check(aclnnMmGetWorkspaceSize(a.p,b.p,c.p,0,&bytes,&executor),
                          "FP32 projection plan");
        }
        void Run(void* workspace,aclrtStream stream) {
            toms25::Check(aclnnMm(workspace,bytes,executor,stream),"FP32 projection");
        }
    };
#else
    struct UnitScale {
        toms25::Buffer value{sizeof(float)};
        aclTensor* tensor=nullptr;
        UnitScale() {
            const float one=1.0f;
            value.Upload(&one);
            int64_t dim=1;
            tensor=aclCreateTensor(&dim,1,ACL_FLOAT,&dim,0,ACL_FORMAT_ND,&dim,1,value.ptr);
            if(!tensor) throw std::runtime_error("unit GEMM scale");
        }
        ~UnitScale() { aclDestroyTensor(tensor); }
        UnitScale(const UnitScale&)=delete;
    } unit;
    struct SliceProduct {
        toms25::Tensor a,b,c;
        uint64_t bytes=0;
        aclOpExecutor* executor=nullptr;
        SliceProduct(void* l,void* x,void* y,int m,int n,int k,aclTensor* scale):
            a(l,k,m,false,0,ACL_INT8), b(x,k,n,false,0,ACL_INT8), c(y,m,n,false,0,ACL_INT32) {
            toms25::Check(aclnnQuantMatmulV3GetWorkspaceSize(a.p,b.p,scale,nullptr,nullptr,
                         true,false,c.p,&bytes,&executor),"integer projection plan");
        }
        void Run(void* workspace,aclrtStream stream) {
            toms25::Check(aclnnQuantMatmulV3(workspace,bytes,executor,stream),"integer projection");
        }
    };
#endif
    static int Elements(int m, int n) {
        if (std::min(m,n)<1 || std::max(m,n)>projection_contract::kMaxRows)
            throw std::runtime_error("invalid projection shape");
        return m*n;
    }
    const int rightSize,leftSize,resultSize;
    void *a, *l, *b;
    toms25::Buffer aDigits,lDigits,partial,done;
    std::vector<std::unique_ptr<SliceProduct>> products;
    size_t bytes=0;

    void Launch(aclrtStream stream,void* src,void* dst,int count,int mode,
                int layer,float factor) {
        const int phase=mode<2 ? mode : layer+2;
        auto* status=static_cast<char*>(done.ptr)+phase*actors*line;
        toms25::Check(aclrtlaunch_mp_projection(actors,stream,src,dst,status,
                         count,mode,layer,digits,factor),"projection AIV");
    }
public:
    // left[k,rows]^T x input[k,cols]. The square case defaults rows=cols.
    RefreshProjection(void* input,void* left,void* projected,int k,int cols,int rows=0):
        rightSize(Elements(k,cols)),leftSize(Elements(k,rows?rows:cols)),
        resultSize(Elements(cols,rows?rows:cols)),
        a(input),l(left),b(projected),
        aDigits(static_cast<size_t>(digits)*rightSize*projection_contract::kDigitBytes),
        lDigits(static_cast<size_t>(digits)*leftSize*projection_contract::kDigitBytes),
        partial(static_cast<size_t>(resultSize)*4),done((digits+2)*actors*line) {
        if (!rows) rows=cols;
        if (!l || !a || !b) throw std::runtime_error("null projection buffer");
        for(int t=0;t<digits;++t) {
            // Stack L in reverse digit order so a single strided transpose
            // computes sum_{i+j=t} L_i^T A_j without any per-layer packing.
            auto* lhs=static_cast<int8_t*>(lDigits.ptr)+static_cast<size_t>(digits-1-t)*leftSize*projection_contract::kDigitBytes;
            products.emplace_back(std::make_unique<SliceProduct>(lhs,aDigits.ptr,partial.ptr,rows,cols,(t+1)*k,unit.tensor));
            bytes=std::max(bytes,static_cast<size_t>(products.back()->bytes));
        }
        toms25::Check(aclrtMemset(done.ptr,done.bytes,0xff,done.bytes),"projection sentinel");
    }
    size_t Workspace() const { return bytes; }
    void Run(aclrtStream stream,void* workspace) {
        Launch(stream,a,aDigits.ptr,rightSize,0,0,static_cast<float>(projection_contract::kInitialScale));
        Launch(stream,l,lDigits.ptr,leftSize,1,0,static_cast<float>(projection_contract::kInitialScale));
        const float finalScale=std::ldexp(1.0f,projection_contract::kFinalExponent);
        for(int t=0;t<digits;++t) {
            products[t]->Run(workspace,stream);
            Launch(stream,partial.ptr,b,resultSize,2,t,finalScale);
        }
    }
    void CheckCompletion() const {
        std::vector<int32_t> records(done.bytes/4);
        done.Download(records.data());
        for(int phase=0;phase<digits+2;++phase) {
            const int count = phase==0 ? rightSize : phase==1 ? leftSize : resultSize;
            for(int lane=0;lane<actors;++lane) {
                const auto* p=records.data()+(phase*actors+lane)*(line/4);
                if(p[0]!=projection_contract::kComplete+phase || p[1]!=lane ||
                   p[2]!=projection_contract::ExpectedElements(count,lane))
                    throw std::runtime_error("invalid projection completion at phase "+
                        std::to_string(phase)+", lane "+std::to_string(lane));
            }
        }
    }
};
} // namespace triangular
