#pragma once

namespace cgesvdj {
// The same physical dimensions must be used for allocation, the Gram
// schedule, the QR workspaces and the descriptor. h and k stay logical.
struct BlockShape {
    int hp, kp;
    bool paddedProduct;
    constexpr bool Compact() const { return (kp & (kp-1))!=0; }
    constexpr bool Overlap() const { return Compact() || kp==4096 || kp==8192; }
};

constexpr BlockShape Physical(int h,int k,bool automatic) {
    if(automatic && k>=3456) {
        // In the upper part of the 4096 grid the XOR round schedule pays
        // for the extra zeros. Past it, limit padding to one Cube tile.
        const int kp=k<=4096?4096:(k+127)/128*128;
        const int hp=(h+127)/128*128;
        return {hp<kp?kp:hp,kp,true};
    }
    return {(h+63)/64*64,(k+63)/64*64,false};
}
// At most one 64-row local tile for K<=64. For 65..128 the
// second tile only pays off near the next alignment boundary. Keep
// compact R when the long factor is not requested on tall inputs.
constexpr bool DirectBlock(int h,int k,bool shortOnly) {
    if(k<32 || k>512) return false;
    if(shortOnly && k>=64 && h>=2048 && h>=4*k) return false;
    if(k<=64) return h>=2048 && (k==64 || h*k>=176*1024);
    if(h>4608) return false;
    if(k<=128) return (k>=112 && h>=768) || (k>=124 && h>=192);
    return k>=168 && h>=2*k;
}
} // namespace cgesvdj
