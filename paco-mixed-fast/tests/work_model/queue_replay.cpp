// Count indivisible jobs on the actual Jacobi queues. The chain counts
// depend only on lane and row ordering. They do not represent hardware
// cycles, cache latencies, overlap with GM, or Cube arbitration.
#include <algorithm>
#include <array>
#include <cstdint>
#define __aicore__
#include "core_local_schedule.hpp"
#undef __aicore__

using namespace blocked_jacobi;
static_assert(SVD_INTERLEAVE_LONG_PAIRS, "compile the trial with long-pair interleaving");
using Metrics=std::array<int64_t,5>;  // slots, Grams, B updates, active rounds, pivots

namespace {
struct Work {
    Metrics rows[256]{}, lanes[40]{}, cores[20]{};
    Metrics total{}, chain{}, peak{};
    void add(int a,int b,int worker,const Metrics& cost) {
        auto& lane=lanes[worker];
        auto& core=cores[worker/2];
        for(int i=0;i<5;++i) {
            int64_t start=std::max(lane[i],std::max(rows[a][i],rows[b][i]));
            rows[a][i]=rows[b][i]=lane[i]=start+cost[i];
            core[i]+=cost[i];
            total[i]+=cost[i];
            chain[i]=std::max(chain[i],lane[i]);
            peak[i]=std::max(peak[i],core[i]);
        }
    }
};
}

extern "C" int queue_replay(int nb,int rounds,int epoch,int compact,
                            const uint16_t* pairs,const int16_t* trace,int64_t* result) {
    // These records have FP32 blocks of height 32, non-dyadic dimensions
    // and balanced queues. A sweep completion separates two calls.
    if(nb<66 || nb>256 || nb%4!=2 || rounds<1 || rounds>=nb || epoch<0) return 1;
    constexpr int groups=20;
    const int h=nb/2;
    const int offset=SweepOffset(epoch,1,h,groups,PairSchedule::Balanced);
    Work base,trial;
    for(int r=0;r<rounds;++r) {
        bool seen[128]={};
        for(int u=0;u<h;++u) {
            const auto ref=compact?CompactPairTask(u,r,nb):FullPairTask(u,r,nb,true);
            const auto task=CurrentPair({u,r,u},nb,h,true,compact,true);
            const int j=task.job;
            if(j<0 || j>=h || seen[j] || task.round!=r) return 2;
            seen[j]=true;
            if((compact || h<60) && j!=u) return 3;
            const int i=2*(r*h+u),k=2*(r*h+j);
            if(pairs[i]!=ref.a || pairs[i+1]!=ref.b || pairs[k]!=task.a || pairs[k+1]!=task.b)
                return 4;
            const int worker=OwnerWorker(r*h+offset+u,groups);
            for(int candidate=0;candidate<2;++candidate) {
                const int p=candidate?k:i;
                const int pivots=trace[p],steps=trace[p+1];
                if(pivots < -1 || steps < -1 || (pivots<0)!=(steps<0) ||
                   (pivots>0)!=(steps>0) || (pivots>=0 && (candidate?task:ref).padding))
                    return 5;
                Metrics cost={1,pivots>=0,pivots>0,std::max(0,steps),std::max(0,pivots)};
                (candidate?trial:base).add(pairs[p],pairs[p+1],worker,cost);
            }
        }
    }
    if(base.total!=trial.total || base.peak[0]!=trial.peak[0]) return 6;
    for(const auto* counts:{&base.total,&base.peak,&trial.peak,&base.chain,&trial.chain})
        result=std::copy(counts->begin(),counts->end(),result);
    return 0;
}
