// Link beside pairs.cpp. Use exactly the same hardware queue slots as
// the mixed solver, including empty lanes and a short matching's padding.
#include <cstdint>
#define __aicore__
#include "core_local_schedule.hpp"
#include "band_start.hpp"
#undef __aicore__

using namespace blocked_jacobi;
extern "C" int compact_layout(int nb,int passes,int radius,int* indices,int* valid,int* offset) {
    constexpr int groups=20;
    const BandStart band{passes,radius,true};
    if(!band.Valid(nb,40) || nb%2) return -1;
    const int jobs=nb/2;
    const auto mode=ChoosePairSchedule(PairSchedule::Auto,jobs,groups,true,false);
    const bool balanced=mode==PairSchedule::Balanced;
    for(int s=0;s<40;++s) {
        const int begin=band.FirstEpoch(s,nb);
        *offset++=SweepOffset(balanced?begin:s,1,jobs,groups,mode);
    }
    for(int r=0;r<band.Rounds(0,nb);++r) {
        for(int j=0;j<jobs;++j) {
            const auto task=CurrentPair({j,r,j},nb,jobs,balanced,true);
            *indices++=task.a;
            *indices++=task.b;
            *valid++=!task.padding;
        }
    }
    return band.Rounds(0,nb);
}
