#include "kernel_operator.h"
using namespace AscendC;

namespace {
#ifdef __DAV_C220_VEC__
// rot128 row encoding. The two operands of X Y^T have the same layout.
// A group of D original values becomes [residual:D, high:D] in FP16.
// Each task processes consecutive rows of one group and owns both outputs.
class EncodeRows {
    TQue<TPosition::VECIN,2> in;
    TQue<TPosition::VECOUT,2> out;
    TBuf<TPosition::VECCALC> tmp;
    static constexpr int chunk=4096;
public:
    __aicore__ inline void Run(TPipe& pipe, GM_ADDR x,GM_ADDR y,GM_ADDR encoded,int n,int d) {
        pipe.InitBuffer(in,2,chunk*4);
        pipe.InitBuffer(out,2,chunk*4);
        pipe.InitBuffer(tmp,chunk*4);
        GlobalTensor<float> left,right;
        left.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x));
        right.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        GlobalTensor<half> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(encoded));
        const int tasks=n*n/chunk, groups=n/d, rows=chunk/d;
        const int count=(x==y)?tasks:2*tasks;
        constexpr float a=127.f/128.f;
        constexpr float inv=8.0156707763671875f; // FP32(128 / sqrt(255))
        for(int id=GetBlockIdx(); id<count; id+=GetBlockNum()) {
            const int t=id%tasks, r=(t/groups)*rows, c=t%groups;
            const int rd=r*n+c*d;
            const int wr=(id/tasks)*2*n*n+((r/128)*groups+c)*(128*2*d)+(r%128)*(2*d);
            auto v=in.AllocTensor<float>();
            const DataCopyParams load{uint16_t(rows),uint16_t(d/8),uint16_t((n-d)/8),0};
            if(id<tasks) DataCopy(v,left[rd],load);
            else DataCopy(v,right[rd],load);
            in.EnQue(v);
            v=in.DeQue<float>();
            auto h=out.AllocTensor<half>();
            auto t32=tmp.Get<float>();
            Muls(t32,v,a,chunk);
            PipeBarrier<PIPE_V>();
            Cast(h,t32,RoundMode::CAST_RINT,chunk);
            PipeBarrier<PIPE_V>();
            Cast(t32,h,RoundMode::CAST_NONE,chunk);
            PipeBarrier<PIPE_V>();
            Axpy(v,t32,-a,chunk);
            PipeBarrier<PIPE_V>();
            Muls(t32,v,inv,chunk);
            PipeBarrier<PIPE_V>();
            Cast(h[chunk],t32,RoundMode::CAST_RINT,chunk);
            in.FreeTensor(v);
            out.EnQue(h);
            h=out.DeQue<half>();
            const DataCopyParams store{uint16_t(rows),uint16_t(d/16),0,uint16_t(d/16)};
            DataCopy(dst[wr],h[chunk],store);
            DataCopy(dst[wr+d],h,store);
            out.FreeTensor(h);
        }
    }
};

#endif

} // namespace

extern "C" __global__ __aicore__ void mp_basis_encode(GM_ADDR left,GM_ADDR right,GM_ADDR packed,int n,int d) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    EncodeRows().Run(pipe,left,right,packed,n,d);
#endif
}
