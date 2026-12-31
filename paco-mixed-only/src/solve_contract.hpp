#pragma once
#include <cstdint>

namespace paco {
#if defined(__CCE_AICORE__)
using Address=GM_ADDR;
#else
using Address=void*;
#endif
constexpr int version=0x53564405;
// MTE2/FIX and the FP32/int8 Cube products must see the same physical
// extent as the host allocation. Keep small/narrow products on 64 tiles.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr int ProductExtent(int length,int width) {
    const int tile=width>=1024?128:64;
    return (length+tile-1)/tile*tile;
}
struct Jacobi {
    Address matrix,gram,rotations,flags,scales,status,bout,sigma,vt,sync,q,qout,order;
    int block,precision,limit,fixed;
    float tolerance;
    int cacheBytes;
};

struct Solve {
    int abi,m,k,n,wide,wantLong,wantShort,repeat;
    int probe,cap,steps,qrSeed,panel,micro,packed,group;
    int products[4]; // indexed by step, hybrid substitutes FP32 on the last
    Address raw,a,parts,plan,times;
    Address qrInitial,qrBasis,qrRight,qrRefresh,qrNull;
    Address fastQrA,fastQrQ,fastQrWs;
    Address b0,b1,w,q,l0,l1,z0,z1,projected,triangle;
    Address x,y,z,digitsX,digitsY,partial;
    Address ordered,longSide,shortSide,nullQ,rawSigma;
    Address mergeDone,sortedDone,microDone,scaleDone,rightDone;
    Jacobi low,high;
};
static_assert(sizeof(Address)==8 && sizeof(Jacobi)==128);
enum Stamp {
    Begin,Prepared,Initial,Seed,
    Step0, // five stamps per step: encoded, multiplied, mirrored, QR, update
    Refreshed=Step0+4*5,High,Restored,End,
    SeedSweeps,SeedStopped,ActivePairs,Sweeps,Converged,Weak,Refined,Completed,OuterProduct,
    Slots=40
};
constexpr int stride=Slots*sizeof(int64_t);
} // namespace paco
