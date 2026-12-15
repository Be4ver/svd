// Read "columns case_count" from stdin. Dump the measured program's Auto policy
// and the queue counts of one full sweep for the batch-one benchmark.
#include <algorithm>
#include <cstdint>
#include <iostream>
#define __aicore__
#include "core_local_schedule.hpp"
#include "block_selection.hpp"
#undef __aicore__

int main() {
    using namespace blocked_jacobi;
    constexpr int groups = 20;
    std::cout << "cols,case_count,precision,block,jobs,rounds,pairs_per_sweep,auto_schedule,"
                 "static_aic_min,static_aic_max,auto_aic_min,auto_aic_max,"
                 "static_aiv_min,static_aiv_max,auto_aiv_min,auto_aiv_max\n";
    int n, count;
    while (std::cin >> n >> count) {
        if (n < 1 || n > 8192 || count < 1) return 1;
        const auto sizes = SelectMixedBlockSizes(n, 1, 0, 0);
        for (bool half : {true, false}) {
            const int b = half ? sizes.fp16Block : sizes.fp32Block;
            const int nb = RoundUpEvenBlockCount(n, b);
            const int jobs = nb / 2, rounds = nb - 1;
            const auto mode = ChoosePairSchedule(PairSchedule::Auto, jobs, groups, true, half);
            std::cout << n << ',' << count << ',' << (half ? "fp16" : "fp32") << ',' << b << ','
                      << jobs << ',' << rounds << ',' << jobs*rounds << ',' << PairScheduleName(mode);
            for (int actors : {groups, 2*groups}) {
                for (bool balanced : {false, mode == PairSchedule::Balanced}) {
                    int lo = INT32_MAX, hi = 0, total = 0;
                    for (int i = 0; i < actors; ++i) {
                        int tasks = 0;
                        if (actors == groups) {
                            tasks = CorePairCount(i, groups, jobs, rounds, balanced, 0);
                        } else {
                            PairCursor cur;
                            cur.Init(i, groups, jobs, balanced, 0);
                            while (cur.round < rounds && cur.job < jobs) {
                                ++tasks;
                                cur.Advance(groups, jobs, balanced);
                            }
                        }
                        total += tasks;
                        lo = std::min(lo, tasks);
                        hi = std::max(hi, tasks);
                    }
                    if (total != jobs*rounds) return 2;
                    std::cout << ',' << lo << ',' << hi;
                }
            }
            std::cout << '\n';
        }
    }
    return std::cin.eof() ? 0 : 1;
}
