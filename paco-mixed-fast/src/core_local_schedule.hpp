#pragma once
#include <cstdint>
#include "pair_schedule_policy.hpp"

namespace blocked_jacobi {
__aicore__ inline int32_t PairBlock(int32_t pair, int32_t half, int32_t round, int32_t nb)
{
    // For a power-of-two field use the 1-factorization x <-> x XOR mask.
    // Insert a zero at mask's lowest set bit to enumerate exactly one endpoint.
    if ((nb & (nb - 1)) == 0) {
        const int mask = round + 1;
        const int bit = mask & -mask;
        const int x = pair + (pair & -bit);
        return half == 0 ? x : (x ^ mask);
    }
    const int32_t pos = half == 0 ? pair : nb - 1 - pair;
    return pos == 0 ? 0 : 1 + (pos - 1 + nb - 1 - round) % (nb - 1);
}

// Inverse of the selected pairing. Returns 2*pair + half.
__aicore__ inline int32_t PairCoordinate(int32_t block, int32_t round, int32_t nb)
{
    if ((nb & (nb - 1)) == 0) {
        const int mask = round + 1;
        const int bit = mask & -mask;
        const bool second = (block & bit) != 0;
        const int x = second ? (block ^ mask) : block;
        return 2 * ((x & (bit-1)) | ((x >> 1) & -bit)) + int(second);
    }
    const int pos = block == 0 ? 0 : 1 + (block - 1 + round) % (nb - 1);
    return pos < nb / 2 ? 2 * pos : 2 * (nb - 1 - pos) + 1;
}

// Adjacent AIV IDs share an AIC. Distribute the first wave across all AICs
// before assigning their second AIV; queues remain ascending in (round, job).
__aicore__ inline int32_t OwnerWorker(int32_t job, int32_t groups)
{ return 2 * (job % groups) + (job / groups) % 2; }

__aicore__ inline int32_t WorkerJob(int32_t worker, int32_t ordinal, int32_t groups)
{ return worker / 2 + (worker % 2) * groups + ordinal * 2 * groups; }

// Number the candidates continuously across both rounds and sweeps. Reduce
// jobs first to avoid overflowing an int on long batched sweeps. The other
// factors are bounded by 511 rounds, 199 prior sweeps and 40 workers.
__aicore__ inline int SweepOffset(int sweep, int rounds, int jobs, int groups, PairSchedule mode) {
    if (mode == PairSchedule::Static) return 0;
    const int stride = 2 * groups;
    // In sweep mode the same worker owns a position for all rounds. Each
    // new sweep starts where the previous sweep's first round left off.
    const int length = mode == PairSchedule::Balanced ? rounds : 1;
    return (jobs % stride * length * sweep) % stride;
}

// A balanced queue enumerates t = epoch*jobs + job with stride 2*groups.
// AIC and AIV use the same cursor. Their candidate totals differ by at
// most one over a single sweep as well as over the entire solve.
struct PairCursor {
    int job, round, first;

    __aicore__ inline void Init(int worker, int groups, int jobs, bool balanced, int offset) {
        job = WorkerJob(worker, 0, groups) - offset;
        if (job < 0) job += 2 * groups;
        first = job;
        round = 0;
        if (balanced && job >= jobs) {
            round = job / jobs;
            job %= jobs;
        }
    }

    // With XOR pairing, consecutive masks usually have the same highest
    // set bit. Enumerate by the endpoint with that bit clear to keep the
    // same rows near one another in successive queues. Convert back to
    // the canonical pair number so the pivot orientation does not change.
    __aicore__ inline int LogicalJob(int nb, int jobs, bool balanced) const {
        if (!balanced || jobs != nb / 2 || (nb & (nb-1)) != 0) return job;
        int bits = round + 1;
        bits |= bits >> 1;
        bits |= bits >> 2;
        bits |= bits >> 4;
        bits |= bits >> 8;
        const int high = (bits + 1) >> 1;
        // Mix each group of eight positions into the low queue bits. The
        // 40-lane stride repeats those bits, which otherwise concentrates
        // active rotations on a few lanes. Both XORs are permutations of
        // [0, nb/2), and the mask offset changes only every other round.
        const int ordinal = job ^ (job >> 3) ^ ((round + 1) >> 1);
        const int endpoint = ordinal + (ordinal & -high);
        return PairCoordinate(endpoint, round, nb) / 2;
    }

    __aicore__ inline void Advance(int groups, int jobs, bool balanced) {
        const int stride = groups * 2;
        job += stride;
        if (job < jobs) return;
        if (!balanced) {
            job = first;
            ++round;
        } else if (jobs >= stride) {
            job -= jobs;
            ++round;
        } else {
            // Narrow matrices can have several consecutive empty rounds.
            round += job / jobs;
            job %= jobs;
        }
    }
};

__aicore__ inline int64_t CorePairCount(int core, int groups, int jobs, int rounds, bool balanced, int offset) {
    const int64_t count = balanced ? static_cast<int64_t>(jobs) * rounds : jobs;
    const int rank = (core + 2 * groups - offset) % groups;
    const int64_t owned = (count + groups - 1 - rank) / groups;
    return balanced ? owned : owned * rounds;
}

// Logical pairs move between queues while other rounds are still live.
// Prefetch can lead by one Gram. When writing R(k), Apply(k-2) has been
// acknowledged, so even deferred Q(k-3) is complete. Use four R slots for
// deferred Q and two for B only. A negative request consumes a token too.
struct PairScratch {
    int index;
    int phase;
};

__aicore__ inline PairScratch ScratchFor(bool balanced, int worker, int64_t token, int job, int epoch) {
    if (!balanced) return {job, epoch};
    return {2 * worker + static_cast<int>(token & 1), static_cast<int>((token >> 1) & 1)};
}
}
