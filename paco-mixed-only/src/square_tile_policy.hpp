#pragma once

#ifndef SVD_REUSE_STAGE_STORAGE
#define SVD_REUSE_STAGE_STORAGE 0
#endif
#ifndef SVD_TILED_SQUARE
#define SVD_TILED_SQUARE 0
#endif
namespace triangular {
// Host-only plan. At a fixed block column j, eliminate from the bottom up.
// A 2h-by-2h QR annihilates rows i+1 in the first h columns and updates
// the next h columns at the same time. Earlier block columns are all zero
// on this row pair. Only columns j+2 and later need an explicit Q^T update.
struct SquareTilePlan {
    int n,tiles;
    constexpr int Edge() const { return tiles>0 ? n/tiles : 0; }
    constexpr int Width() const { return 2*Edge(); }
    constexpr bool FitsEncodedRows(int bytesPerCell) const {
        // Each stack must hold one N x N FP32 matrix and a packed
        // 2h x N block, all in separate 64-byte-aligned regions.
        return bytesPerCell>=4 && (bytesPerCell-4)*n>=4*Width();
    }
    constexpr int Steps() const { return tiles*(tiles-1)/2; }
    constexpr bool Valid() const {
        return (tiles==3 || tiles==4) && n>=192 && n<=16384 && n%tiles==0 &&
            Edge()%64==0 && Edge()<=4096 && (n<=8192 || n%128==0);
    }
    struct Pair { int firstRow,firstCol,tail; };
    constexpr Pair At(int index) const {
        for(int j=0;j<tiles-1;++j) {
            const int count=tiles-j-1;
            if(index>=0 && index<count)
                return {(tiles-2-index)*Edge(),j*Edge(),(tiles-2-j)*Edge()};
            index-=count;
        }
        return {-1,-1,-1};
    }
};
static_assert(SquareTilePlan{12288,3}.Valid() && SquareTilePlan{16384,4}.Valid());
static_assert(!SquareTilePlan{16384,3}.Valid());
static_assert(SquareTilePlan{12288,3}.FitsEncodedRows(7));
static_assert(!SquareTilePlan{12288,3}.FitsEncodedRows(6));
static_assert(SquareTilePlan{16384,4}.FitsEncodedRows(6));
} // namespace triangular
