#include "mixed_stage1_stop.hpp"
#include <cassert>

int main() {
    blocked_jacobi::MixedStage1StopPolicy dense;
    for(int sweep=1;sweep<=40;++sweep) assert(!dense.Observe(sweep,1000,1000));
    // FP16 noise can leave a broad active tail; the original 1/8 guard
    // never stopped the measured kappa=1e6 cases (about 1/2 active pairs).
    blocked_jacobi::MixedStage1StopPolicy broadTail;
    for(int sweep=1;sweep<8;++sweep) assert(!broadTail.Observe(sweep,700,1000));
    assert(broadTail.Observe(8,700,1000));
    blocked_jacobi::MixedStage1StopPolicy tail;
    const int counts[]={900,500,200,100,20,8,8,8,8,8};
    for(int sweep=1;sweep<=9;++sweep) assert(!tail.Observe(sweep,counts[sweep-1],1000));
    assert(tail.Observe(10,counts[9],1000));
    blocked_jacobi::MixedStage1StopPolicy progress;
    for(int sweep=1;sweep<=20;++sweep) assert(!progress.Observe(sweep,125-sweep*5,1000));
    blocked_jacobi::MixedStage1StopPolicy natural;
    assert(!natural.Observe(1,0,1000)); // natural convergence has its own reason
    assert(!natural.Observe(10,1,0));
}
