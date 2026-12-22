#pragma once
#include "mp_projection.hpp"
#include "mp_native_qr.hpp"
#include "tsqr.hpp"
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
    struct Trace {
        toms25::Event right,at,product,left;
    };
    std::unique_ptr<Trace> trace;
    toms25::Buffer at,t;
    std::unique_ptr<TransposePlan> inputT;
    std::unique_ptr<TransposePlan> projectedT;
    RefreshProjection product;
    std::unique_ptr<TallQr> leftQr;
    std::unique_ptr<toms25::Mm> unrotate;
    std::unique_ptr<TransposePlan> initRight;
public:
    TallRefresh(void* a,void* left,void* b,void* w,void* v,void* r,int m,int n,
                QForm form,const NativeHouseholderQr& qr1,bool traceQr,bool direct,bool wantRight,
                void* originalTranspose=nullptr,bool packed=false,bool factor=false,
                void* rightInputT=nullptr,bool stacked=false,bool guarded=false,bool large=false,
                bool columns=false,int leafRows=0,const StageStorage* storage=nullptr):
        trace(traceQr?std::make_unique<Trace>():nullptr),
        at(originalTranspose || packed?0:static_cast<size_t>(m)*n*4),t(static_cast<size_t>(m)*n*4),
        inputT(originalTranspose || packed?nullptr:std::make_unique<TransposePlan>(a,at.ptr,m,n)),
        projectedT(rightInputT?nullptr:std::make_unique<TransposePlan>(b,w,n,n)),
        // V^T A^T is exactly the column-major AV consumed by Householder.
        // Its digit dots sum the same integer terms in the opposite order.
        product(packed?v:(direct || columns)?(originalTranspose?originalTranspose:at.ptr):v,
                packed?a:(direct || columns)?v:(originalTranspose?originalTranspose:at.ptr),
                t.ptr,n,(!packed && (direct || columns))?m:n,(!packed && (direct || columns))?n:m,
                packed,stacked,large,packed && columns,storage) {
        if(rightInputT && rightInputT!=b)
            throw std::logic_error("incorrect B slot for transposed right QR");
        if(direct) {
            // w is dead after QR of B^T. The Jacobi accumulator needs V^T.
            if(wantRight) initRight=std::make_unique<TransposePlan>(v,w,n,n);
        } else {
            // In factor mode Jacobi consumes R directly. The old B has
            // already been consumed by QR of B^T on this stream. R V^T and
            // R have identical row Gram matrices for an orthogonal V.
            leftQr=std::make_unique<TallQr>(t.ptr,left,factor?b:r,m,n,&qr1,false,form,
                                             leafRows,guarded,columns);
            if(!factor) unrotate=std::make_unique<toms25::Mm>(r,v,b,n,n,n,false,false,true,n,true);
            leftQr->Prepare();
        }
    }
    void* ProjectedTranspose() const { return t.ptr; }
    size_t Workspace() const {
        return std::max({inputT?inputT->Workspace():size_t{0},
                         projectedT?projectedT->Workspace():size_t{0},product.Workspace(),
                         unrotate?unrotate->WorkspaceBytes():size_t{0},
                         initRight?initRight->Workspace():size_t{0},
                         leftQr?leftQr->Workspace():size_t{0}});
    }
    void Run(aclrtStream stream,void* workspace,NativeHouseholderQr& basis,int slot) {
        if(projectedT) projectedT->Run(stream,workspace);
        basis.Run(stream,slot);
        if(trace) trace->right.Record(stream);
        if(inputT) inputT->Run(stream,workspace);
        if(trace) trace->at.Record(stream);
        product.Run(stream,workspace);
        if(trace) trace->product.Record(stream);
        if (leftQr) leftQr->Run(stream,workspace);
        if(trace) trace->left.Record(stream);
        if (unrotate) unrotate->Run(stream,workspace);
        if (initRight) initRight->Run(stream,workspace);
    }
    void Timings(std::ostream& out,const toms25::Event& start,const toms25::Event& end) const {
        if(!trace) return;
        out<<",\"refresh_right_qr_ms\":"<<trace->right.Since(start)
           <<",\"refresh_input_t_ms\":"<<(inputT?trace->at.Since(trace->right):0.0f)
           <<",\"refresh_product_ms\":"<<trace->product.Since(trace->at)
           <<",\"refresh_left_qr_ms\":"<<(leftQr?trace->left.Since(trace->product):0.0f)
           <<",\"refresh_unrotate_ms\":"<<(unrotate?end.Since(trace->left):0.0f)
           <<",\"refresh_init_right_ms\":"<<(initRight?end.Since(trace->left):0.0f);
    }
    int CheckCompletion() const {
        product.CheckCompletion();
        return leftQr?leftQr->CheckCompletion():0;
    }
};
} // namespace triangular
