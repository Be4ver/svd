#include <algorithm>
#include <cassert>
#include <vector>

#define __aicore__
#include "core_local_schedule.hpp"
#include "round_activity_policy.hpp"
#include "projection_contract.hpp"
#include "gram_refinement_options.hpp"
#undef __aicore__

int main() {
    using namespace blocked_jacobi;
#if SVD_EXTENDED_GRAM_REFINEMENT
    static_assert(kGramCandidateLimit==32 && kGramRecheckRatio==16.0f);
#else
    static_assert(kGramCandidateLimit==8 && kGramRecheckRatio==4.0f);
#endif
    static_assert(CheckRoundActivity(false,0,500,16));
    static_assert(CheckRoundActivity(true,0,64,32));
    static_assert(!CheckRoundActivity(true,0,65,32));
    static_assert(CheckRoundActivity(true,1,65,32));
#if defined(SVD_FLOAT_PROJECTION)
    static_assert(projection_contract::kFinalExponent==-53);
    static_assert(projection_contract::kDigits==10 && projection_contract::kActive==6);
#else
    static_assert(projection_contract::kFinalExponent==-52);
    static_assert(projection_contract::kDigits==7 && projection_contract::kDigitBytes==1);
#endif
    for (int count : {1,31,32,4095,4096,4097,163839,163840,163841,67108864}) {
        using namespace projection_contract;
        std::vector<int> coverage(kLanes);
        for (int i=0; i<count; i+=kTile)
            coverage[(i/kTile)%kLanes]+=std::min(kTile,count-i);
        for (int lane=0; lane<kLanes; ++lane)
            assert(ExpectedElements(count,lane)==coverage[lane]);
    }
    // Every admissible even block count, including n=8192, b=16.
    for (int nb=2; nb<=512; nb+=2) {
        std::vector<unsigned char> seen(nb*nb);
        std::vector<int> last(nb,-1);
        for (int r=0; r<nb-1; ++r) {
            for (int j=0; j<nb/2; ++j) {
                int a=PairBlock(j,0,r,nb), b=PairBlock(j,1,r,nb);
                assert(a>=0 && a<nb && b>=0 && b<nb && a!=b);
                assert(last[a]!=r && last[b]!=r);
                last[a]=last[b]=r;
                assert(PairCoordinate(a,r,nb)==2*j);
                assert(PairCoordinate(b,r,nb)==2*j+1);
                if (a>b) std::swap(a,b);
                assert(!seen[a*nb+b]++);
            }
        }
        for (int a=0; a<nb; ++a)
            for (int b=a+1; b<nb; ++b) assert(seen[a*nb+b]==1);
    }
    // An empty lane still arrives at the same named sweep barrier.
    for (int groups=1; groups<=20; ++groups) {
        for (int jobs : {1,3,5,7,16,19,20,21,32,39,40,41,64,127,256,513}) {
            std::vector<int> seen(5*jobs);
            for(int w=0; w<2*groups; ++w) {
                int j=WorkerJob(w,0,groups), round=0;
                if(j>=jobs) continue;
                while(round<5) {
                    assert(j>=0 && j<jobs && OwnerWorker(j,groups)==w);
                    assert(!seen[round*jobs+j]++);
                    AdvanceWorkerJob(j,round,w,groups,jobs);
                }
            }
            assert(std::all_of(seen.begin(),seen.end(),[](int n){return n==1;}));
        }
    }
}
