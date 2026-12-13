#pragma once
#include "mp_projection.hpp"
#include "mp_native_qr.hpp"
#include <aclnnop/aclnn_permute.h>

namespace triangular {
class TransposePlan {
    struct Axes {
        const int64_t order[2]={1,0};
        aclIntArray* axes=aclCreateIntArray(order,2);
        ~Axes() { if(axes) aclDestroyIntArray(axes); }
    } dims;
    toms25::Tensor from,to;
    uint64_t bytes=0;
    aclOpExecutor* executor=nullptr;
public:
    TransposePlan(void* input,void* output,int rows,int cols)
        : from(input,rows,cols),to(output,cols,rows) {
        if(!dims.axes) throw std::runtime_error("transpose axes allocation");
        toms25::Check(aclnnPermuteGetWorkspaceSize(from.p,dims.axes,to.p,&bytes,&executor),
                      "transpose plan");
    }
    size_t Workspace() const { return bytes; }
    void Run(aclrtStream stream,void* workspace) {
        toms25::Check(aclnnPermute(workspace,bytes,executor,stream),"transpose");
    }
};

// For a tall input, L^T would project onto an approximate column space.
// V spans the complete right space instead, including the small directions.
// T=A V, T=L R, B=R V^T. The next orthogonal iteration sees the same layout.
class TallRefresh {
    toms25::Buffer at,t;
    TransposePlan inputT,projectedT;
    RefreshProjection product;
    NativeHouseholderQr leftQr;
    toms25::Mm unrotate;
public:
    TallRefresh(void* a,void* left,void* b,void* w,void* v,void* r,int m,int n):
        at(static_cast<size_t>(m)*n*4),t(at.bytes),
        inputT(a,at.ptr,m,n),projectedT(b,w,n,n),
        product(v,at.ptr,t.ptr,n,n,m),leftQr(t.ptr,left,r,m,n,n),
        unrotate(r,v,b,n,n,n,false,false,true,n,true) {
        leftQr.Prepare();
    }
    size_t Workspace() const {
        return std::max({inputT.Workspace(),projectedT.Workspace(),product.Workspace(),
                         unrotate.WorkspaceBytes()});
    }
    void Run(aclrtStream stream,void* workspace,NativeHouseholderQr& basis,int slot) {
        projectedT.Run(stream,workspace);
        basis.Run(stream,slot);
        inputT.Run(stream,workspace);
        product.Run(stream,workspace);
        leftQr.Run(stream);
        unrotate.Run(stream,workspace);
    }
    void CheckCompletion() const { product.CheckCompletion(); leftQr.CheckCompletion(); }
};
} // namespace triangular
