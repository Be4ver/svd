#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>
#include "mp_mm.hpp"
#include "mp_stage_storage.hpp"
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
        SliceProduct(void* l,void* x,void* y,int m,int n,int k,aclTensor* scale,
                     bool transposeLeft=true,bool transposeRight=false):
            a(l,transposeLeft?k:m,transposeLeft?m:k,false,0,ACL_INT8),
            b(x,transposeRight?n:k,transposeRight?k:n,false,0,ACL_INT8), c(y,m,n,false,0,ACL_INT32) {
            toms25::Check(aclnnQuantMatmulV3GetWorkspaceSize(a.p,b.p,scale,nullptr,nullptr,
                         transposeLeft,transposeRight,c.p,&bytes,&executor),"integer projection plan");
        }
        void Run(void* workspace,aclrtStream stream) {
            toms25::Check(aclnnQuantMatmulV3(workspace,bytes,executor,stream),"integer projection");
        }
    };
#endif
    static int Elements(int m,int n,bool tallOutput=false) {
        // For packed AV only n can be long here. The contraction stays
        // bounded by 512 and all output and digit offsets fit in INT32.
        const bool allowed=tallOutput && projection_contract::PackedRightSupported(m) &&
                           n>0 && n<=32768 && n%64==0;
        if (std::min(m,n)<1 || (!allowed && std::max(m,n)>projection_contract::kMaxRows))
            throw std::runtime_error("invalid projection shape");
        return m*n;
    }
    const int rightSize,leftSize,resultSize,packedWidth,planeStride;
    const bool largeInput,reuseRight;
    void *a, *l, *b;
    const StageStorageLayout sizes;
    toms25::Buffer aDigits,lDigits,partial,done;
    std::vector<std::unique_ptr<SliceProduct>> products;
    size_t bytes=0;

    void Launch(aclrtStream stream,void* src,void* dst,int count,int mode,
                int layer,float factor) {
        const int phase=mode==projection_contract::kMergePlanes?2:mode>=3 ? mode-3 : mode<2 ? mode : layer+2;
        auto* status=static_cast<char*>(done.ptr)+phase*actors*line;
        toms25::Check(aclrtlaunch_mp_projection(actors,stream,src,dst,status,
                         count,mode,layer,digits,factor),"projection AIV");
    }
public:
    // left[k,rows]^T x input[k,cols]. The square case defaults rows=cols.
    // For packedRight, left is already rows x k and input is a square k x k
    // basis. Its shifted block diagonals are a single integer GEMM.
    RefreshProjection(void* input,void* left,void* projected,int k,int cols,int rows=0,
                      bool packedRight=false,bool stacked=false,bool large=false,bool packedColumns=false,
                      const StageStorage* storage=nullptr,const RefreshProjection* packedInput=nullptr):
        rightSize(Elements(k,cols)),leftSize(Elements(k,rows?rows:cols,packedRight)),
        resultSize(Elements(cols,rows?rows:cols,packedRight)),packedWidth(packedRight?k:0),
        planeStride(stacked || packedColumns ? projection_contract::PlaneStride(resultSize):0),largeInput(large),
        reuseRight(packedInput!=nullptr),a(input),l(left),b(projected),
        sizes(StageStorageLayout::ForProjection(rightSize,leftSize,resultSize,packedRight,stacked)),
        aDigits(sizes.inputBytes,storage?&storage->input:nullptr),
        lDigits(sizes.leftBytes,storage?&storage->left:nullptr),
        partial(sizes.partialBytes,storage?&storage->partial:nullptr),
        done(((packedRight||stacked)?3:digits+2)*actors*line) {
        if(storage) storage->CheckProjection(sizes);
        if(packedInput && (!storage || packedRight || stacked || packedColumns ||
            packedInput->packedWidth || packedInput->planeStride || packedInput->reuseRight ||
            packedInput->aDigits.ptr!=aDigits.ptr || a!=packedInput->a ||
            rightSize!=packedInput->rightSize || largeInput!=packedInput->largeInput))
            throw std::logic_error("invalid cached square projection");
        if (!rows) rows=cols;
        if (!l || !a || !b) throw std::runtime_error("null projection buffer");
        if (packedRight && (stacked || cols!=k || !projection_contract::PackedRightSupported(k)))
            throw std::runtime_error("unsupported packed right product");
        if (packedColumns && (!packedRight || cols%64 || rows%64 || planeStride!=resultSize))
            throw std::runtime_error("packed AV transpose requires full aligned planes");
#if !defined(SVD_FLOAT_PROJECTION)
        if (packedWidth) {
            // A_p has shape rows x (d k), V_p is the block Toeplitz matrix.
            // (A_p V_p)^T contains d consecutive k x rows planes. Their
            // product is exact in INT32, and the merge order is unchanged.
            if (packedColumns)
                products.emplace_back(std::make_unique<SliceProduct>(aDigits.ptr,lDigits.ptr,partial.ptr,
                                                                     digits*k,rows,digits*k,unit.tensor,true,true));
            else
                products.emplace_back(std::make_unique<SliceProduct>(lDigits.ptr,aDigits.ptr,partial.ptr,
                                                                     rows,digits*k,digits*k,unit.tensor,false));
            bytes=products.front()->bytes;
        } else
#endif
        for(int t=0;t<digits;++t) {
            // Stack L in reverse digit order so a single strided transpose
            // computes sum_{i+j=t} L_i^T A_j without any per-layer packing.
            auto* lhs=static_cast<int8_t*>(lDigits.ptr)+static_cast<size_t>(digits-1-t)*leftSize*projection_contract::kDigitBytes;
            auto* output=static_cast<uint8_t*>(partial.ptr)+static_cast<size_t>(t)*planeStride*4;
            products.emplace_back(std::make_unique<SliceProduct>(lhs,aDigits.ptr,output,rows,cols,(t+1)*k,unit.tensor));
            bytes=std::max(bytes,static_cast<size_t>(products.back()->bytes));
        }
        toms25::Check(aclrtMemset(done.ptr,done.bytes,0xff,done.bytes),"projection sentinel");
    }
    size_t Workspace() const { return bytes; }
    void Run(aclrtStream stream,void* workspace) {
        const float finalScale=std::ldexp(1.0f,projection_contract::ResultExponent(largeInput));
        const float initial=static_cast<float>(projection_contract::DigitScale(largeInput));
        if (packedWidth) {
            Launch(stream,l,lDigits.ptr,leftSize,3,packedWidth,initial);
            Launch(stream,a,aDigits.ptr,rightSize,4,packedWidth,initial);
            products.front()->Run(workspace,stream);
            if(planeStride)
                Launch(stream,partial.ptr,b,resultSize,projection_contract::kMergePlanes,planeStride,finalScale);
            else
                Launch(stream,partial.ptr,b,resultSize,5,packedWidth,finalScale);
            return;
        }
        if(!reuseRight) Launch(stream,a,aDigits.ptr,rightSize,0,0,initial);
        Launch(stream,l,lDigits.ptr,leftSize,1,0,initial);
        for(int t=0;t<digits;++t) {
            products[t]->Run(workspace,stream);
            if(!planeStride) Launch(stream,partial.ptr,b,resultSize,2,t,finalScale);
        }
        if(planeStride)
            Launch(stream,partial.ptr,b,resultSize,projection_contract::kMergePlanes,planeStride,finalScale);
    }
    void CheckCompletion() const {
        std::vector<int32_t> records(done.bytes/4);
        done.Download(records.data());
        // Packed AV encodes A (left) first. The layered path encodes
        // the right operand first, followed by one output pass per layer.
        const int inputs[]={packedWidth?leftSize:rightSize,packedWidth?rightSize:leftSize};
        for(int phase=int(reuseRight);phase<((packedWidth||planeStride)?3:digits+2);++phase) {
            const int count=phase<2?inputs[phase]:resultSize;
            const int tile=planeStride && phase==2 ? projection_contract::kMergeTile :
                           packedWidth ? projection_contract::PackedTile(count,packedWidth) : projection_contract::kTile;
            for(int lane=0;lane<actors;++lane) {
                const auto* p=records.data()+(phase*actors+lane)*(line/4);
                if(p[0]!=projection_contract::kComplete+phase || p[1]!=lane ||
                   p[2]!=projection_contract::ExpectedElements(count,lane,tile))
                    throw std::runtime_error("invalid projection completion at phase "+
                        std::to_string(phase)+", lane "+std::to_string(lane));
            }
        }
    }
};
} // namespace triangular
