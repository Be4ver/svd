#pragma once

// Host tests and the two blocked Jacobi solvers use identical pair maps.
// Callers manage GM ownership, epochs and precision independently.
#if defined(__CCE_AICORE__)
#define SVD_PAIR_FN __aicore__ inline
#else
#define SVD_PAIR_FN inline
#endif

namespace svd_pairs {
struct Pair { int a,b; bool padding; };

// Complete anti-diagonal schedule. The odd modulus nb-1 makes the map
// from positions to endpoints (division by two modulo nb-1) bijective.
SVD_PAIR_FN int AntiBlock(int pair,int half,int round,int nb) {
    if(pair==0 && half==0) return nb-1;
    const int period=nb-1;
    int pos=round+(half?-pair:pair);
    if(pos<0) pos+=period;
    else if(pos>=period) pos-=period;
    return (pos+((pos&1)?period:0))>>1;
}

// For distance d, alternate runs [0,d), [2d,3d), ... with [d,2d),
// [3d,4d), ... . The unmatched prefix and tail are paired as identity
// work so even an uneven final run advances every row exactly once.
SVD_PAIR_FN Pair Compact(int job,int round,int nb) {
    const int d=round/2+1, start=(round&1)*d;
    const int runs=(nb-start)/(2*d), rest=nb-start-runs*(2*d);
    const int active=runs*d+(rest>d ? rest-d : 0);
    const int raw=job+round, h=nb/2;
    const int p=raw>=nb ? raw-nb : raw>=h ? raw-h : raw;
    if(p<active) {
        const int a=start+p+(p/d)*d;
        return {a,a+d,false};
    }
    const int x=2*(p-active), gap=runs*d+active;
    return {x<start ? x : x+gap,x+1<start ? x+1 : x+1+gap,true};
}
// Identical physical endpoints for the Cube and Vector owners.
SVD_PAIR_FN Pair Large(int job,int match,int nb,bool compact) {
    if(compact) {
        if(match>=nb) return Compact(job,match-nb,nb);
        return {AntiBlock(job,0,match,nb),AntiBlock(job,1,match,nb),false};
    }
    const int mask=match+1,low=mask&-mask;
    const int high=mask>=128?128:mask>=64?64:mask>=32?32:mask>=16?16:
                   mask>=8?8:mask>=4?4:mask>=2?2:1;
    int x=job+(job&-high);
    if(x&low) x^=mask;
    return {x,x^mask,false};
}
} // namespace svd_pairs
#undef SVD_PAIR_FN
