#pragma once
#include <cstdint>
#include "pair_schedule_policy.hpp"

#ifndef SVD_ROTATE_PAIR_SLOTS
#define SVD_ROTATE_PAIR_SLOTS 0
#endif

namespace blocked_jacobi {
// Short stages use a sweep-long physical assignment. Changing slot
// ownership would race outstanding Gram/Apply/Q. Instead leave the queue
// and scratch index intact and rotate the logical pairing by one per round.
// The first endpoint in the circle order (second in the antidiagonal
// order) then stays in the same slot except at the cyclic boundary.
__aicore__ inline int32_t PermutePairSlot(int32_t slot, int32_t round, int32_t nb)
{
    if (!SVD_ROTATE_PAIR_SLOTS || nb>64 || !(nb&(nb-1))) return slot;
    const int h=nb/2;
    const int p=slot+round; // p < 3*h, with 0 <= round <= nb-2
    return p>=nb ? p-nb : p>=h ? p-h : p;
}

__aicore__ inline int32_t PhysicalPairCoordinate(int32_t coord, int32_t round, int32_t nb)
{
    if (!SVD_ROTATE_PAIR_SLOTS || nb>64 || !(nb&(nb-1))) return coord;
    const int p=(coord>>1)-round;
    const int slot=p<-(nb/2) ? p+nb : p<0 ? p+nb/2 : p;
    return 2*slot+(coord&1);
}

// 2 is invertible modulo the odd period. The two finite endpoints
// (round +/- pair)/2 have sum round and difference pair modulo period.
// The remaining endpoint round/2 plays the fixed block in pair zero.
__aicore__ inline int32_t AntiPairBlock(int32_t pair, int32_t half, int32_t round, int32_t nb)
{
    if (pair==0 && half==0) return nb-1;
    const int period=nb-1;
    int pos=round+(half?-pair:pair);
    if (pos<0) pos+=period;
    else if (pos>=period) pos-=period;
    return (pos+((pos&1)?period:0))>>1;
}

__aicore__ inline int32_t AntiPairCoordinate(int32_t block, int32_t round, int32_t nb)
{
    if (block==nb-1) return 0;
    const int period=nb-1;
    int delta=2*block-round;
    if (delta<0) delta+=period;
    else if (delta>=period) delta-=period;
    if (delta==0) return 1;
    return delta<nb/2?2*delta:2*(period-delta)+1;
}

__aicore__ inline int32_t PairBlock(int32_t pair, int32_t half, int32_t round, int32_t nb,
                                    bool anti=kDefaultAnti)
{
    // For a power-of-two field use the 1-factorization x <-> x XOR mask.
    // Insert a zero at mask's lowest set bit to enumerate exactly one endpoint.
    if ((nb & (nb - 1)) == 0) {
        const int mask = round + 1;
        const int bit = mask & -mask;
        const int x = pair + (pair & -bit);
        return half == 0 ? x : (x ^ mask);
    }
    pair=PermutePairSlot(pair,round,nb);
    if (anti) return AntiPairBlock(pair,half,round,nb);
    const int32_t pos = half == 0 ? pair : nb - 1 - pair;
    return pos == 0 ? 0 : 1 + (pos - 1 + nb - 1 - round) % (nb - 1);
}

// Inverse of the selected pairing. Returns 2*pair + half.
__aicore__ inline int32_t PairCoordinate(int32_t block, int32_t round, int32_t nb,
                                         bool anti=kDefaultAnti)
{
    if ((nb & (nb - 1)) == 0) {
        const int mask = round + 1;
        const int bit = mask & -mask;
        const bool second = (block & bit) != 0;
        const int x = second ? (block ^ mask) : block;
        return 2 * ((x & (bit-1)) | ((x >> 1) & -bit)) + int(second);
    }
    if (anti)
        return PhysicalPairCoordinate(AntiPairCoordinate(block,round,nb),round,nb);
    const int pos = block == 0 ? 0 : 1 + (block - 1 + round) % (nb - 1);
    const int coord = pos < nb / 2 ? 2 * pos : 2 * (nb - 1 - pos) + 1;
    return PhysicalPairCoordinate(coord,round,nb);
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

// The queue slot owns the scratch. Row numbers are local to the matrix.
// Carry the chosen endpoints to the Gram, rotation, B and delayed Q work.
// A stalled reader cannot distinguish an invalid publication from a late
// producer. Check the rows and the zero-based epoch at the release site,
// including identity rotations and launches which do not accumulate Q.
__aicore__ inline bool ValidRowPublication(int a,int b,int epoch,int begin,int rounds,int jobs) {
    const auto extent=static_cast<unsigned>(jobs)*2u;
    const auto offset=static_cast<unsigned>(epoch)-static_cast<unsigned>(begin);
    return static_cast<unsigned>(a)<extent && static_cast<unsigned>(b)<extent && a!=b &&
           offset<static_cast<unsigned>(rounds);
}

struct PairTask {
    int job,round,a,b;
    bool padding;
};

__aicore__ inline PairTask FullPairTask(int job,int round,int nb,bool anti=kDefaultAnti) {
    const int p=job%(nb/2);
    return {job,round,PairBlock(p,0,round,nb,anti),PairBlock(p,1,round,nb,anti),false};
}

// Distance d is split into two matchings: chunks of d consecutive
// endpoints starting at 0 or d, then every 2*d. Each (i,i+d) appears
// once. Unmatched vertices occupy negative-request slots so every
// row version still advances exactly once, including an uneven tail.
__aicore__ inline PairTask CompactPairTask(int job,int round,int nb) {
    const int d=round/2+1, start=(round&1)*d;
    const int runs=(nb-start)/(2*d), rest=nb-start-runs*(2*d);
    const int active=runs*d+(rest>d ? rest-d : 0);
    const int raw=job+round, h=nb/2;
    const int p=raw>=nb ? raw-nb : raw>=h ? raw-h : raw;
    if (p<active) {
        const int a=start+p+(p/d)*d;
        return {job,round,a,a+d,false};
    }
    // Unmatched rows are the prefix [0,start) and the gap in the tail.
    const int x=2*(p-active), gap=runs*d+active;
    return {job,round,x<start ? x : x+gap,x+1<start ? x+1 : x+1+gap,true};
}

__aicore__ inline PairTask CurrentPair(PairCursor cursor,int nb,int jobs,bool balanced,bool compact,
                                       bool anti=kDefaultAnti) {
    if (compact) return CompactPairTask(cursor.job,cursor.round,nb);
    if (InterleaveLongPairs(nb,jobs,balanced,anti)) {
        // Slots 2*i and 2*i+1 own i and jobs-1-i. Swap the two on
        // alternate groups of 40 so one AIV sees both ends of the
        // distance range. A final unpaired slot maps to the midpoint.
        const int i=cursor.job/2;
        const bool far=((cursor.job ^ (cursor.job/40))&1)!=0;
        return FullPairTask(far?jobs-1-i:i,cursor.round,nb,anti);
    }
    return FullPairTask(cursor.LogicalJob(nb,jobs,balanced),cursor.round,nb,anti);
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
