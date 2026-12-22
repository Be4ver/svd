#pragma once

#if defined(__CCE_AICORE__)
#define SVD_BAND_FN __aicore__ inline
#else
#define SVD_BAND_FN inline
#endif

namespace blocked_jacobi {
// Only the mixed FP32 finishing stage supplies these options. Bits 0..9
// retain their original precision, scheduling, profiling and output flags.
struct BandStart {
    int passes, width;
    bool compact=false, growing=false;
    SVD_BAND_FN constexpr int Flags() const {
        // Bit 23 selects partner order independently of the prefix.
        return passes ? (passes<<10) | (width<<14) | (int(compact)<<22) | (int(growing)<<24) : 0;
    }
    SVD_BAND_FN static constexpr BandStart Decode(int flags) {
        return {(flags>>10)&15,(flags>>14)&255,((flags>>22)&1)!=0,((flags>>24)&1)!=0};
    }
    SVD_BAND_FN constexpr bool Valid(int nb,int limit) const {
        return passes>0 && passes<=8 && passes<limit && nb>=4 && nb<=256 &&
               width>0 && width<nb-1 && (!compact || 2*width<nb) && (!growing || compact);
    }
    SVD_BAND_FN constexpr bool Compact(int sweep) const {
        return compact && sweep<passes;
    }
    // Grow a narrow prefix to the selected maximum in at most three
    // doublings. Rounding down and clamping to one keeps distance 1.
    SVD_BAND_FN constexpr int Radius(int sweep) const {
        const int last=passes<4 ? passes-1 : 3;
        if(!growing || sweep>=last) return width;
        const int w=width>>(last-sweep);
        return w>0 ? w : 1;
    }
    SVD_BAND_FN constexpr int Rounds(int sweep,int nb) const {
        return Compact(sweep) ? 2*Radius(sweep) : nb-1;
    }
    // B and Q advance by exactly one per matching, including padding.
    SVD_BAND_FN constexpr int FirstEpoch(int sweep,int nb) const {
        const int shortened=compact ? (sweep<passes ? sweep : passes) : 0;
        int begin=shortened*2*width+(sweep-shortened)*(nb-1);
        if(growing) {
            if(shortened>0) begin-=2*(width-Radius(0));
            if(shortened>1) begin-=2*(width-Radius(1));
            if(shortened>2) begin-=2*(width-Radius(2));
        }
        return begin;
    }
    // A negative value forces round zero at the transition. In particular,
    // no diagonal Gram block from a deferred pass can be used after it.
    SVD_BAND_FN constexpr int Phase(int sweep) const {
        return sweep<passes ? Radius(sweep) : passes && sweep==passes ? -1 : 0;
    }
};

SVD_BAND_FN constexpr bool DeferPair(int phase,int round,int a,int b) {
    // Round zero performs diagonal as well as cross-block rotations.
    return phase>0 && round>0 && (a>b ? a-b : b-a)>phase;
}
} // namespace blocked_jacobi
#undef SVD_BAND_FN
