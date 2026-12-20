#pragma once
#include "mp_native_qr.hpp"
#include "tsqr_policy.hpp"
#include "mp_stage_storage.hpp"
#include "square_tile_policy.hpp"
#include "square_ring.hpp"
#if SVD_TILED_SQUARE
#include "square_tile_qr.hpp"
#endif

// Ordered two-level QR on one ACL stream. Every leaf and the root use the
// existing 20 AIC / 40 AIV implementation; their scratch is shared but
// their descriptors and completion lines are independent. No CPU reduction.
namespace triangular {
class TallQr {
    using Native=NativeHouseholderQr;
    using QrPtr=std::unique_ptr<Native>;
    TallQrPartition part;
    std::unique_ptr<toms25::Buffer> stackedR,stackedQ,leafQ;
    std::vector<QrPtr> leaves;
    QrPtr root;
    void* outputQ=nullptr;
#if SVD_TILED_SQUARE
    std::unique_ptr<SquareTileQr> tiled;
    std::vector<std::unique_ptr<SquareTileQr>> ringQrs;
#endif
    std::vector<std::unique_ptr<toms25::Mm>> compose;
    size_t workspace=0;
    static void* Row(void* base,int i,int n) {
        return base?static_cast<float*>(base)+size_t(i)*n:nullptr;
    }
public:
    // The square basis iteration produces only Q and may overwrite W.
    TallQr(void* input,void* q,int n,int calls,const Native& reuse,QForm form,bool inputT,
           void* lastInputT,void* rightBasis,int tiles,const StageStorage* storage,const SquareRing* ring=nullptr)
          :part{n,n,0} {
#if SVD_TILED_SQUARE
        if(tiles) {
            if(inputT || lastInputT || rightBasis) throw std::logic_error("incompatible tiled basis");
            if(ring) {
                for(int i=0;i<calls;++i)
                    ringQrs.emplace_back(std::make_unique<SquareTileQr>(input,q,nullptr,
                        SquareTilePlan{n,tiles},1,&reuse,ring->BasisQr(i)));
            } else {
                tiled=std::make_unique<SquareTileQr>(input,q,nullptr,SquareTilePlan{n,tiles},calls,&reuse,storage);
            }
            return;
        }
#endif
        root=std::make_unique<Native>(input,q,nullptr,n,n,n,calls,&reuse,false,form,inputT,
                                      lastInputT,false,false,rightBasis);
    }
    TallQr(void* input,void* q,void* r,int m,int n,const Native* reuse,bool sorted,
           QForm form,int leafRows,bool guarded=false,bool columns=false,
           int tiles=0,const StageStorage* storage=nullptr)
        :part{m,n,leafRows},outputQ(q) {
#if SVD_TILED_SQUARE
        if(tiles) {
            if(m!=n || leafRows || sorted || guarded || columns)
                throw std::logic_error("incompatible tiled input");
            tiled=std::make_unique<SquareTileQr>(input,q,r,SquareTilePlan{n,tiles},1,reuse,storage);
            return;
        }
#endif
        if(!leafRows) {
            root=std::make_unique<Native>(input,q,r,m,n,n,1,reuse,sorted,form,
                                         false,nullptr,guarded,columns);
            return;
        }
        if(!part.Valid() || !input || !r || input==r || input==q || r==q ||
           sorted || form==QForm::Full || guarded || columns)
            throw std::runtime_error("unsupported TSQR input or output");
        const int count=part.Pieces();
        const size_t stackBytes=size_t(count)*n*n*sizeof(float);
        stackedR=std::make_unique<toms25::Buffer>(stackBytes);
        stackedQ=std::make_unique<toms25::Buffer>(q?stackBytes:0);
        leafQ=std::make_unique<toms25::Buffer>(q?size_t(m)*n*sizeof(float):0);
        for(int i=0;i<count;++i) {
            const int begin=part.Begin(i),rows=part.Count(i);
            auto* local=Row(leafQ->ptr,begin,n);
            leaves.emplace_back(std::make_unique<Native>(Row(input,begin,n),local,
                Row(stackedR->ptr,i*n,n),rows,n,n,1,i?leaves[0].get():reuse,false,form));

        }
        root=std::make_unique<Native>(stackedR->ptr,stackedQ->ptr,r,count*n,n,n,1,
                                      leaves[0].get(),false,form);
        Replan();
    }
    const Native& Scratch() const {
#if SVD_TILED_SQUARE
        if(!ringQrs.empty()) return ringQrs.front()->Scratch();
        if(tiled) return tiled->Scratch();
#endif
        return leaves.empty()?*root:*leaves[0];
    }
    Native& NativeBasis() {
        if(!root || !leaves.empty()) throw std::logic_error("expected a native basis");
        return *root;
    }
    bool Thin() const { return root && root->Thin(); }
    bool SinglePanel() const { return root && leaves.empty() && root->SinglePanel(); }
    bool AlignedIo() const { return root && Scratch().AlignedIo() && root->AlignedIo(); }
    size_t Workspace() const {
#if SVD_TILED_SQUARE
        if(!ringQrs.empty()) {
            size_t bytes=0;
            for(const auto& group:ringQrs) bytes=std::max(bytes,group->Workspace());
            return bytes;
        }
        if(tiled) return tiled->Workspace();
#endif
        return workspace;
    }
    void Replan() {
#if SVD_TILED_SQUARE
        for(auto& group:ringQrs) group->PlanProducts();
        if(tiled) { tiled->PlanProducts(); return; }
#endif
        if(!leafQ || !outputQ) return;
        // The initial TSQR also persists across --repeat. Its leaf
        // composition needs a fresh single-use executor on every run.
        const int n=part.columns;
        compose.resize(part.Pieces());
        for(int i=0;i<part.Pieces();++i) {
            const int begin=part.Begin(i);
            compose[i]=std::make_unique<toms25::Mm>(Row(leafQ->ptr,begin,n),
                Row(stackedQ->ptr,i*n,n),Row(outputQ,begin,n),part.Count(i),n,n,false,false,true);
            workspace=std::max(workspace,compose[i]->WorkspaceBytes());
        }
    }
    void Prepare() {
#if SVD_TILED_SQUARE
        if(!ringQrs.empty()) {for(auto& group:ringQrs) group->Prepare(); return;}
        if(tiled) {tiled->Prepare(); return;}
#endif
        for(auto& leaf:leaves) leaf->Prepare();
        root->Prepare();
    }
    void Run(aclrtStream stream,void* shared,int index=0) {
#if SVD_TILED_SQUARE
        if(!ringQrs.empty()) {ringQrs.at(index)->Run(stream,shared,0); return;}
        if(tiled) {tiled->Run(stream,shared,index); return;}
#endif
        for(auto& leaf:leaves) leaf->Run(stream);
        root->Run(stream,index);
        for(auto& product:compose) product->Run(stream,shared);
    }
    int CheckCompletion() const {
#if SVD_TILED_SQUARE
        if(!ringQrs.empty()) {for(const auto& group:ringQrs) group->CheckCompletion(); return 0;}
        if(tiled) return tiled->CheckCompletion();
#endif
        for(auto& leaf:leaves) leaf->CheckCompletion();
        return root->CheckCompletion();
    }
};
} // namespace triangular
