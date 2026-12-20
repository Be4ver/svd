#pragma once

// One panel of the reverse thin-Q product. The dimensions refer to the
// padded active submatrix and are multiples of 64. The first 64 rows are
// identity rows. Every other row has a zero prefix of length 64.
namespace qr_replay {
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr int TailWorkers(int tail,int cores) {
    // Balance the 64-by-width head against the tail-by-64 projection.
    // Keep a whole head team and avoid assigning fewer than eight rows.
    const int blocks=tail/64+1;
    const int goal=(cores+blocks/2)/blocks;
    const int available=cores-(goal>0?goal:1);
    return tail/8<available?tail/8:available;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr int Boundary(int id,int count,int unit,int owners) {
    return id*(count/unit)/owners*unit;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr int Stripe(int blocks,int width,int cores) {
    return blocks*width<64*cores*2 ? 64 : blocks*width<128*cores*2 ? 128 : 256;
}
} // namespace qr_replay
