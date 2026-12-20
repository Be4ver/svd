#pragma once
#include "mp_native_qr.hpp"
#include "mp_stage_storage.hpp"
#include "square_tile_policy.hpp"

// Opt-in square path. AIV moves rectangular windows, the unchanged native
// Householder kernel owns each 2h QR, and KEEP_DTYPE GEMMs update disjoint
// rows of R and columns of Q. One stream orders the entire execution.
namespace triangular {
class SquareTileQr {
    using Buffer=toms25::Buffer;
    using Mm=toms25::Mm;
    using Qr=NativeHouseholderQr;
    const SquareTilePlan plan;
    void *source,*q,*r;
    // A/L digit stacks hold W/Q followed by the 2h x N windows. In the
    // partial buffer the local Q and working QR matrix are disjoint.
    const size_t offset;
    Buffer packed,result,local;
    std::vector<std::unique_ptr<Qr>> qr;
    struct Product {
        std::unique_ptr<Mm> tail,columns;
    };
    struct Move { int mode,rows; };
    std::vector<Product> products;
    std::vector<Move> moves;
    std::unique_ptr<Buffer> completion;
    size_t workspace=0;
    int perCall=0;
    static void* At(void* p,int i,int j,int n) {
        return static_cast<float*>(p)+size_t(i)*n+j;
    }
    void Copy(aclrtStream stream,size_t& slot,int mode,int rows,int width,int pitch,void* src,void* dst) {
        if(slot>=moves.size() || mode!=moves[slot].mode || rows!=moves[slot].rows ||
           width<64 || width>8192 || width%64 || pitch<width || pitch%64 ||
           (mode==15 ? rows%width!=0 : !src) || !dst || src==dst)
            throw std::logic_error("invalid tiled QR DMA descriptor");
        auto* line=static_cast<char*>(completion->ptr)+slot*40*64;
        toms25::Check(LaunchMpVlow(stream,mode,rows,width,pitch,0,0.f,nullptr,nullptr,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,line,src,dst),"tiled QR DMA");
        ++slot;
    }
public:
    SquareTileQr(void* input,void* qOut,void* rOut,SquareTilePlan shape,int calls,
                 const Qr* reuse,const StageStorage* storage):
        plan(shape),source(input),q(qOut),r(rOut?rOut:input),
        offset(storage && storage->input.bytes>=size_t(plan.n+plan.Width())*plan.n*4
               ?size_t(plan.n)*plan.n*4:0),
        packed(size_t(plan.Width())*plan.n*4,storage?&storage->input:nullptr,offset),
        result(packed.bytes,storage?&storage->left:nullptr,offset),
        local(size_t(plan.Width())*plan.Width()*4,storage?&storage->partial:nullptr) {
        if(!plan.Valid() || !q || !r || !source || q==r || q==input || calls<1 || calls>9)
            throw std::logic_error("invalid tiled QR plan");
        const int w=plan.Width();
        Buffer work(storage?local.bytes:0,storage?&storage->partial:nullptr,storage?local.bytes:0);
        for(int a=0;a<calls;++a) {
            qr.emplace_back(std::make_unique<Qr>(packed.ptr,local.ptr,result.ptr,w,w,w,
                plan.Steps(),a?qr.front().get():reuse,false,QForm::Full,
                false,nullptr,false,false,nullptr,storage?&work:nullptr));
        }
        PlanProducts();
    }
    void PlanProducts() {
        // Each aclnnMm executor is consumed once. On --repeat, rebuild
        // executors before recording the first event of the next run.
        products.clear();
        moves.clear();
        workspace=0;
        const int w=plan.Width(),n=plan.n,calls=int(qr.size());
        for(int a=0;a<calls;++a) {
            if(r!=source) moves.push_back({13,n*plan.tiles});
            moves.push_back({15,n});
            for(int i=0;i<plan.Steps();++i) {
                auto pair=plan.At(i);
                Product p;
                moves.push_back({13,w});
                moves.push_back({14,w});
                if(pair.tail) {
                    moves.push_back({13,w});
                    p.tail=std::make_unique<Mm>(local.ptr,packed.ptr,result.ptr,
                                                w,pair.tail,w,true,false,true);
                    workspace=std::max(workspace,p.tail->WorkspaceBytes());
                    moves.push_back({14,w});
                }
                moves.push_back({13,n});
                p.columns=std::make_unique<Mm>(packed.ptr,local.ptr,result.ptr,n,w,w,false,false,true);
                workspace=std::max(workspace,p.columns->WorkspaceBytes());
                moves.push_back({14,n});
                products.emplace_back(std::move(p));
            }
        }
        perCall=int(moves.size())/calls;
        if(!completion) completion=std::make_unique<Buffer>(moves.size()*40*64);
    }
    size_t Workspace() const { return workspace; }
    const Qr& Scratch() const { return *qr.front(); }
    void Prepare() {
        for(auto& step:qr) step->Prepare();
        toms25::Check(aclrtMemset(completion->ptr,completion->bytes,0xff,completion->bytes),
                      "tiled QR completion reset");
    }
    void Run(aclrtStream stream,void* shared,int index) {
        if(index<0 || size_t(index)>=qr.size()) throw std::logic_error("tiled QR index");
        const int w=plan.Width(),h=plan.Edge(),n=plan.n;
        size_t slot=size_t(index)*perCall;
        if(r!=source) Copy(stream,slot,13,n*plan.tiles,h,h,source,r);
        Copy(stream,slot,15,n,h,n,nullptr,q);
        for(int t=0;t<plan.Steps();++t) {
            const auto pair=plan.At(t);
            auto& product=products[index*plan.Steps()+t];
            auto* block=At(r,pair.firstRow,pair.firstCol,n);
            Copy(stream,slot,13,w,w,n,block,packed.ptr);
            qr[index]->Run(stream,t);
            Copy(stream,slot,14,w,w,n,result.ptr,block);
            // The local Q remains live. Once R is scattered, pack and
            // result can both be reused first for the trailing rectangle
            // and then for the columns of the accumulated global Q.
            if(pair.tail) {
                auto* tail=At(r,pair.firstRow,pair.firstCol+w,n);
                Copy(stream,slot,13,w,pair.tail,n,tail,packed.ptr);
                product.tail->Run(stream,shared);
                Copy(stream,slot,14,w,pair.tail,n,result.ptr,tail);
            }
            auto* columns=At(q,0,pair.firstRow,n);
            Copy(stream,slot,13,n,w,n,columns,packed.ptr);
            product.columns->Run(stream,shared);
            Copy(stream,slot,14,n,w,n,result.ptr,columns);
        }
        if(slot!=size_t(index+1)*perCall) throw std::logic_error("tiled QR move count");
    }
    int CheckCompletion() const {
        for(const auto& step:qr) step->CheckCompletion();
        std::vector<int32_t> done(completion->bytes/sizeof(int32_t));
        completion->Download(done.data());
        for(size_t i=0;i<moves.size();++i) for(int lane=0;lane<40;++lane) {
            const auto* d=done.data()+(i*40+lane)*16;
            const int expected=(moves[i].rows+39-lane)/40;
            if(d[0]!=0x53515400+moves[i].mode || d[1]!=lane || d[2]!=expected)
                throw std::runtime_error("incomplete tiled QR DMA");
        }
        return 0;
    }
};
} // namespace triangular
