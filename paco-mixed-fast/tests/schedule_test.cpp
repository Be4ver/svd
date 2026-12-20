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
    using P=PairSchedule;
    static_assert(ChoosePairSchedule(P::Auto,20,20,true,true)==P::Sweep);
    static_assert(ChoosePairSchedule(P::Auto,21,20,true,true)==P::Balanced);
    static_assert(ChoosePairSchedule(P::Auto,32,20,true,false)==P::Sweep);
    static_assert(ChoosePairSchedule(P::Auto,33,20,true,false)==P::Balanced);
    static_assert(ChoosePairSchedule(P::Auto,64,20,false,true)==P::Static);
    static_assert(ChoosePairSchedule(P::Static,64,20,true,true)==P::Static);
    static_assert(ChoosePairSchedule(P::Balanced,1,20,true,false)==P::Balanced);
    static_assert(ChoosePairSchedule(P::Balanced,64,20,false,true)==P::Static);
    static_assert(ChoosePairSchedule(P::Sweep,64,20,true,false)==P::Sweep);
    static_assert(PairScheduleFlags(P::Static)==0 && PairScheduleFlags(P::Sweep)==kSweepPairs);
    static_assert(PairScheduleFlags(P::Balanced)==kBalancedPairs && !(kSweepPairs & kBalancedPairs));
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
#elif defined(SVD_RADIX256_PROJECTION)
    static_assert(projection_contract::kDigits==6 && projection_contract::kRadix==256);
    static_assert(projection_contract::DigitScale(false)==64 && projection_contract::ResultExponent(false)==-52);
    static_assert(projection_contract::DigitScale(true)==32 && projection_contract::ResultExponent(true)==-50);
    static_assert(projection_contract::PackedRightSupported(320));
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
        const int stride=PlaneStride(count);
        assert(stride>=count && stride-count<128 && stride%128==0);
        std::fill(coverage.begin(),coverage.end(),0);
        for(int i=0;i<count;i+=kMergeTile)
            coverage[(i/kMergeTile)%kLanes]+=std::min(kMergeTile,count-i);
        for(int lane=0;lane<kLanes;++lane)
            assert(ExpectedElements(count,lane,kMergeTile)==coverage[lane]);
    }
    // Every admissible even block count, including n=8192, b=16.
    for (int nb=2; nb<=512; nb+=2) {
        std::vector<unsigned char> seen(nb*nb), anti(nb*nb);
        std::vector<int> last(nb,-1);
        for (int r=0; r<nb-1; ++r) {
            std::vector<bool> queued(nb/2), interleaved(nb/2);
            for (int j=0; j<nb/2; ++j) {
                PairCursor cursor{j,r,j};
                const int assigned=cursor.LogicalJob(nb,nb/2,true);
                assert(assigned>=0 && assigned<nb/2 && !queued[assigned]);
                queued[assigned]=true;
                if (nb & (nb-1)) assert(assigned==j);
                assert(cursor.LogicalJob(nb,nb/2,false)==j);
                assert(cursor.LogicalJob(nb,nb,true)==j);
                const int h=nb/2;
                const bool mix=SVD_INTERLEAVE_LONG_PAIRS && h>=60 && h%2;
                assert(InterleaveLongPairs(nb,h,true,true)==mix);
                assert(!InterleaveLongPairs(nb,h,true,false));
                assert(!InterleaveLongPairs(nb,h,false,true));
                assert(!InterleaveLongPairs(nb,2*h,true,true));
                const int permuted=j%2==j/40%2?j/2:h-1-j/2;
                const int expected=mix ? permuted : assigned;
                const auto task=CurrentPair(cursor,nb,h,true,false,true);
                assert(task.job==expected && !interleaved[expected]);
                interleaved[expected]=true;
                assert(task.round==r && !task.padding);
                assert(task.a==PairBlock(expected,0,r,nb,true));
                assert(task.b==PairBlock(expected,1,r,nb,true));
                assert(CurrentPair(cursor,nb,h,true,false,false).job==assigned);
                assert(CurrentPair(cursor,nb,h,false,false,true).job==j);
                assert(CurrentPair(cursor,nb,2*h,true,false,true).job==j);
                int a=PairBlock(j,0,r,nb), b=PairBlock(j,1,r,nb);
                const int x=AntiPairBlock(j,0,r,nb), y=AntiPairBlock(j,1,r,nb);
                assert(x>=0 && x<nb && y>=0 && y<nb && x!=y);
                assert(AntiPairCoordinate(x,r,nb)==2*j && AntiPairCoordinate(y,r,nb)==2*j+1);
                if (j) assert((x+y)%(nb-1)==r);
                else assert(x==nb-1 && (2*y)%(nb-1)==r);
                const bool rotate=SVD_ROTATE_PAIR_SLOTS && nb<=64 && (nb&(nb-1));
                const int p=rotate ? (j+r)%(nb/2) : j;
                assert(PermutePairSlot(j,r,nb)==p);
                for(int side=0;side<2;++side)
                    assert(PhysicalPairCoordinate(2*p+side,r,nb)==2*j+side);
                if (nb&(nb-1)) {
                    for(int side=0;side<2;++side) {
                        int pos=side ? nb-1-p : p;
                        int circle=pos==0 ? 0 : 1+(pos-1+nb-1-r)%(nb-1);
                        const int logical=SVD_ANTIDIAGONAL_PAIRS ? AntiPairBlock(p,side,r,nb) : circle;
                        assert((side?b:a)==logical);
                        for(bool useAnti:{false,true}) {
                            const int v=PairBlock(j,side,r,nb,useAnti);
                            assert(v==(useAnti?AntiPairBlock(p,side,r,nb):circle));
                            assert(PairCoordinate(v,r,nb,useAnti)==2*j+side);
                        }
                    }
                }
                assert(!anti[std::min(x,y)*nb+std::max(x,y)]++);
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
            for (int b=a+1; b<nb; ++b) assert(seen[a*nb+b]==1 && anti[a*nb+b]==1);
    }
    // Verify both the queue enumeration used by the consumer and the
    // independent flattened ownership formula. Include initially idle lanes,
    // batches, tails and cases with several empty rounds between requests.
    for (int groups=1; groups<=20; ++groups) {
        for (int jobs : {1,2,3,5,7,9,16,19,20,21,31,32,33,39,40,41,63,64,65,80,96,127,128,256,513}) {
          for (bool balanced : {false,true}) {
            const int rounds = jobs <= 256 ? 2*jobs-1 : 341;
            const int slots = PairScratchCount(jobs,groups,balanced);
            std::vector<int> seen(rounds*jobs), aic(groups), aiv(2*groups);
            for(int w=0; w<2*groups; ++w) {
                PairCursor cur;
                cur.Init(w,groups,jobs,balanced,0);
                int last = -1;
                while(cur.round<rounds && cur.job<jobs) {
                    const int t=cur.round*jobs+cur.job;
                    assert(t>last && cur.job>=0);
                    assert(OwnerWorker(balanced?t:cur.job,groups)==w);
                    last=t;
                    assert(!seen[t]++);
                    ++aic[w/2];
                    const int64_t token=(1LL<<33)+ ++aiv[w];
                    const auto slot=ScratchFor(balanced,w,token,cur.job,cur.round);
                    assert(slot.index>=0 && slot.index<slots);
                    if (balanced) {
                        assert(slot.index/2==w);
                        for (int lag=1;lag<=3;++lag) {
                            const auto prev=ScratchFor(true,w,token-lag,0,0);
                            if(lag==1) assert(prev.index!=slot.index);
                            assert(prev.index!=slot.index || prev.phase!=slot.phase);
                        }
                    } else assert(slot.index==cur.job && slot.phase==cur.round);
                    cur.Advance(groups,jobs,balanced);
                }
            }
            assert(std::all_of(seen.begin(),seen.end(),[](int n){return n==1;}));
            for (int core=0; core<groups; ++core)
                assert(CorePairCount(core,groups,jobs,rounds,balanced,0)==aic[core]);
            if (balanced) {
                const auto spread=[](const auto& v){
                    const auto p=std::minmax_element(v.begin(),v.end());
                    return *p.second-*p.first;
                };
                assert(spread(aic)<=1 && spread(aiv)<=1);
            }
          }
        }
    }
    for (int groups=1; groups<=20; ++groups) for (int jobs : {1,4,16,21,32,39,40,41,64,128}) {
        const int rounds=2*jobs-1;
        for (auto mode : {P::Sweep,P::Balanced}) {
            const bool balanced=mode==P::Balanced;
            std::vector<int> totals(2*groups);
            for (int sweep=0;sweep<12;++sweep) {
                int offset=SweepOffset(sweep,rounds,jobs,groups,mode);
                std::vector<int> perCore(groups);
                for (int w=0;w<2*groups;++w) {
                    PairCursor cur;
                    cur.Init(w,groups,jobs,balanced,offset);
                    while (cur.round<rounds && cur.job<jobs) {
                        int t=(balanced?sweep*rounds+cur.round:sweep)*jobs+cur.job;
                        assert(OwnerWorker(t,groups)==w);
                        ++totals[w]; ++perCore[w/2];
                        cur.Advance(groups,jobs,balanced);
                    }
                    int count=(sweep+1)*(balanced?rounds:1)*jobs;
                    assert(totals[w]==(count+2*groups-1-WorkerJob(w,0,groups))/(2*groups)*(balanced?1:rounds));
                }
                for (int g=0;g<groups;++g)
                    assert(CorePairCount(g,groups,jobs,rounds,balanced,offset)==perCore[g]);
            }
        }
    }
    assert(SweepOffset(199,511,256000000-1,20,P::Balanced)==(199LL*511*255999999)%40);
    assert(CorePairCount(0,20,64,127,true,0)==407);
    assert(CorePairCount(19,20,64,127,true,0)==406);
    assert(CorePairCount(0,20,64,127,false,0)==508);
    assert(CorePairCount(19,20,64,127,false,0)==381);
    assert(CorePairCount(0,20,50000000,511,true,0)==1277500000LL);
}
