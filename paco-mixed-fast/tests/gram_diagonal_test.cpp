// Logical row versions, cache eligibility and slot bounds. The Ascend C
// probe separately checks actual FIX output layout and arithmetic.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <random>
#include <vector>
#define __aicore__
#include "core_local_schedule.hpp"
#include "gram_diagonal_policy.hpp"
#include "pair_version_cache.hpp"
#include "band_start.hpp"

using namespace blocked_jacobi;

static void checkCoverage(int nb) {
    std::vector<int> visited(nb*nb);
    for(int r=0;r<nb-2;++r) {
        std::vector<int> rows(nb);
        const int d=r/2+1;
        for(int p=0;p<nb/2;++p) {
            auto t=CompactPairTask(p,r,nb);
            assert(t.job==p && t.round==r && 0<=t.a && t.a<t.b && t.b<nb);
            assert(!rows[t.a]++ && !rows[t.b]++);
            if(!t.padding) {
                assert(t.b==t.a+d && (t.a/d)%2==r%2);
                assert(!visited[t.a*nb+t.b]++);
            } else assert(r>0);
        }
        for(int taken:rows) assert(taken==1);
        if(r%2) for(int a=0;a+d<nb;++a) assert(visited[a*nb+a+d]==1);
    }
}

static void simulate(int nb,int permute,int passes=0,bool compact=false,bool growing=false) {
    std::vector<int> changed(nb),valid(nb,-1),ca(nb*nb),cb(nb*nb),mode(nb*nb);
    std::vector<int64_t> stamps(nb*(nb-1)/2);
    BandStart plan{passes,std::max(1,nb/8),compact,growing};
    assert(!passes || plan.Valid(nb,10));
    std::mt19937 rng(32*nb+permute);
    int hits=0,skips=0,sequence=0;
    for (int sweep=0;sweep<10;++sweep) {
        const int rounds=plan.Rounds(sweep,nb);
        assert(plan.FirstEpoch(sweep,nb)+rounds==plan.FirstEpoch(sweep+1,nb));
        for (int r=0;r<rounds;++r) {
            const int epoch=plan.FirstEpoch(sweep,nb)+r;
            for (int p=0;p<nb/2;++p) {
                const auto task=plan.Compact(sweep) ? CompactPairTask(p,r,nb) : FullPairTask(p,r,nb);
                const int a=std::min(task.a,task.b), b=std::max(task.a,task.b);
                const int id=a*nb+b;
                const int phase=plan.Phase(sweep);
                const bool pending=task.padding || DeferPair(phase,r,a,b);
                const bool skip=pending || (!(phase<0 && !r) &&
                    CanSkipUnchangedPair(sweep,r,mode[id],changed[a],ca[id],changed[b],cb[id]));
                auto& stamp=stamps.at(PairCheckIndex(task.a,task.b));
                assert(skip==(pending || (!(phase<0 && !r) &&
                    CanSkipStampedPair(sweep,r,stamp,changed[a],changed[b]))));
                const bool hit=!skip && phase<=0 && CanReuseGramDiagonal(sweep,r,epoch,changed[a],changed[b]);
                const auto request=EncodeGramRequest(++sequence,skip,hit);
                assert(GramToken(request)==sequence && CrossRequest(request)==hit && (request<0)==skip);
                if(phase>0) {
                    assert(!hit && (!pending || (r>0 && (task.padding || mode[id]==0))));
                } else if (skip || hit) {
                    assert(valid[a]==changed[a] && valid[b]==changed[b]);
                    hits+=hit;
                    skips+=skip;
                } else if (sweep || r==nb-2) {
                    valid[a]=changed[a];
                    valid[b]=changed[b];
                }
                if (skip) continue;
                if (sweep<7 && rng()%12<static_cast<unsigned>(8-sweep)) {
                    mode[id]=0;
                    changed[a]=changed[b]=epoch+1;
                } else {
                    stamp=PairCheckStamp(r,epoch);
                    mode[id]=PairCheckMode(r);
                    ca[id]=changed[a];
                    cb[id]=changed[b];
                }
            }
        }
    }
    assert(skips>0);
    if (nb>=16) assert(hits>0);
}

int main() {
    for(int passes=1;passes<=8;++passes) for(int width=1;width<=254;++width) {
        BandStart p{passes,width};
        assert(p.Valid(256,9) && !p.Valid(256,passes));
        auto q=BandStart::Decode(p.Flags()|1023);
        assert(q.passes==p.passes && q.width==p.width && !(p.Flags()&1023));
        assert(q.Phase(passes-1)==width && q.Phase(passes)==-1 && !q.Phase(passes+1));
        assert(!DeferPair(width,0,0,255) && DeferPair(width,1,0,255));
        p.compact=true;
        auto c=BandStart::Decode(p.Flags()|1023);
        assert(c.compact && c.passes==passes && c.width==width && c.Valid(256,9)==(width<128));
        p.growing=true;
        auto g=BandStart::Decode(p.Flags()|1023|(1<<23));
        assert(g.growing && g.compact && g.width==width && g.passes==passes);
        assert(g.Valid(256,9)==(width<128) && !(g.Flags()&(1<<23)));
        int epoch=0;
        for(int s=0;s<passes+2;++s) {
            const int shift=std::max(0,std::min(3,passes-1)-s);
            const int count=s<passes?2*std::max(1,width/(1<<shift)):255;
            assert(g.Rounds(s,256)==count && g.FirstEpoch(s,256)==epoch);
            epoch+=count;
        }
        g.compact=false;
        assert(!g.Valid(256,9));
    }
    for(int nb=4;nb<=256;nb+=2) {
        checkCoverage(nb);
        simulate(nb,4,4,true);
        simulate(nb,5,6,true,true);
    }
    for(int nb : {4,8,10,16,42,64,128,250,256}) simulate(nb,3,4);
    static_assert(!UseGramDiagonal(false,false,32,2048,64));
    static_assert(!UseGramDiagonal(true,true,32,2048,64));
    static_assert(!UseGramDiagonal(true,false,16,2048,128));
    static_assert(!UseGramDiagonal(true,false,64,992,16));
    static_assert(!UseGramDiagonal(true,false,64,1024,2));
    static_assert(UseGramDiagonal(true,false,32,1024,32)==
                  bool(SVD_REUSE_GRAM_DIAGONAL && SVD_ENABLE_GRAM_REFINEMENT && SVD_FUSE_GRAM_REFINEMENT));
    static_assert(GramToken(EncodeGramRequest(kGramCrossRequest-1,false,true))==kGramCrossRequest-1);
    for (int d : {64,128}) {
        const int b=d/2;
        for (int i=0;i<b;++i) for (int j=0;j<b;++j) {
            // NZ L0C addressing for each of the two FIX source submatrices.
            const auto nz=[&](int x,int y){return y/16*d*16+16*x+y%16;};
            assert(nz(i+b,j+b)==nz(i,j)+b*(d+16));
        }
    }
    for (int nb=4;nb<=256;nb+=2)
        for(int seed=0;seed<3;++seed) simulate(nb,seed);
}
