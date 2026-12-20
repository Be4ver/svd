#pragma once
#include "mp_projection.hpp"
#include "square_ring.hpp"

namespace triangular {
// The contraction is unchanged: each stripe receives every component
// of A and L. Only disjoint output rows of L^T A are evaluated separately.
class SquareStripeProjection {
    static constexpr int count=SquareRing::kStripes;
    const int n,width;
    const StageStorageLayout layout;
    StageStorage storage;
    toms25::Buffer panel,completion;
    float* const left;
    std::vector<std::unique_ptr<RefreshProjection>> slices;
    size_t workspace=0;
public:
    SquareStripeProjection(const SquareRing& ring,void* a,void* l,void* b,int order,bool large):
        n(order),width(n/count),
        layout(StageStorageLayout::ForProjection(size_t(n)*n,size_t(n)*width,size_t(n)*width,false,false)),
        storage(layout,&ring.temporary,&ring.temporary,layout.inputBytes+layout.leftBytes),
        panel(size_t(n)*width*4,&ring.temporary,layout.Total()),completion(count*40*64),
        left(static_cast<float*>(l)) {
        if(!a || !l || !b || a==b || a==l || l==b || width%32 || width*count!=n ||
           layout.Total()+panel.bytes>ring.temporary.bytes)
            throw std::logic_error("invalid striped projection layout");
        for(int i=0;i<count;++i) {
            auto* out=static_cast<float*>(b)+size_t(i)*width*n;
            slices.emplace_back(std::make_unique<RefreshProjection>(
                a,panel.ptr,out,n,n,width,false,false,large,false,&storage,
                i?slices.front().get():nullptr));
            workspace=std::max(workspace,slices.back()->Workspace());
        }
        toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),
                      "projection copy sentinels");
    }
    size_t Workspace() const { return workspace; }
    void Run(aclrtStream stream,void* shared) {
        for(int i=0;i<count;++i) {
            // The stream releases the operand panel before the next copy.
            // Only the packed digits of A survive the entire loop.
            auto* records=static_cast<char*>(completion.ptr)+i*40*64;
            toms25::Check(LaunchMpVlow(stream,13,n,width,n,0,0.f,nullptr,nullptr,
                          nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,records,
                          left+i*width,panel.ptr),"gather projection columns");
            slices[i]->Run(stream,shared);
        }
    }
    void CheckCompletion() const {
        std::vector<int32_t> records(completion.bytes/4);
        completion.Download(records.data());
        for(int i=0;i<count;++i) {
            slices[i]->CheckCompletion();
            for(int lane=0;lane<40;++lane) {
                const auto* v=records.data()+(i*40+lane)*16;
                if(v[0]!=0x5351540d || v[1]!=lane || v[2]!=(n+39-lane)/40)
                    throw std::runtime_error("missing projection copy");
            }
        }
    }
};
} // namespace triangular
