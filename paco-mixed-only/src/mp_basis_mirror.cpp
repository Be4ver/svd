#include "basis_triangle.hpp"
using namespace AscendC;

namespace {
#ifdef __DAV_C220_VEC__
// Each off-diagonal 128x128 tile has four independent 64x64 copies.
// Add one block of UB padding per row to spread column reads over banks.
class MirrorGram {
    TQue<TPosition::VECIN,2> in;
    TQue<TPosition::VECOUT,2> out;
    TBuf<TPosition::VECCALC> index,seq;
public:
    __aicore__ inline void Run(TPipe& pipe,GM_ADDR matrix,int n) {
        pipe.InitBuffer(in,2,64*72*4);
        pipe.InitBuffer(out,2,64*64*4);
        pipe.InitBuffer(index,4096*4);
        pipe.InitBuffer(seq,4096*4);
        auto pos=seq.Get<float>();
        CreateVecIndex(pos,0.f,64);
        Muls(pos,pos,288.f,64);
        for(int r=1;r<64;r*=2) Adds(pos[64*r],pos,float(4*r),64*r);
        auto idx=index.Get<int32_t>();
        Cast(idx,pos,RoundMode::CAST_RINT,4096);
        auto offsets=idx.ReinterpretCast<uint32_t>();
        GlobalTensor<float> w;
        w.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(matrix));
        const int tiles=n/128, count=tiles*(tiles-1)*2;
        const DataCopyParams get{64,8,uint16_t((n-64)/8),1};
        const DataCopyParams put{64,8,0,uint16_t((n-64)/8)};
        for(int id=GetBlockIdx();id<count;id+=GetBlockNum()) {
            int i,j;
            basis_product::Upper(id/4,tiles-1,i,j);
            const int row=i*128+(id&2)*32,col=(j+1)*128+(id&1)*64;
            auto src=in.AllocTensor<float>();
            DataCopy(src,w[row*n+col],get);
            in.EnQue(src);
            src=in.DeQue<float>();
            auto dst=out.AllocTensor<float>();
            Gather(dst,src,offsets,0,4096);
            in.FreeTensor(src);
            out.EnQue(dst);
            dst=out.DeQue<float>();
            DataCopy(w[col*n+row],dst,put);
            out.FreeTensor(dst);
        }
    }
};
#endif

} // namespace

extern "C" __global__ __aicore__ void mp_basis_mirror(GM_ADDR w,int n) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    MirrorGram().Run(pipe,w,n);
#endif
}
