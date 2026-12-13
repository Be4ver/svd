#include <kernel_operator.h>
#include "fused_common.hpp"
using namespace AscendC;

// FP16 GM Householder QR in panels of 64. All 20 AIC / 40 AIV participate.
// Each pivot has one owner; tail columns have disjoint owners. Reflectors and
// all dot products are FP32. Apply a whole panel to each FP32 UB column before
// rounding back to FP16 GM, rather than rounding after each rank-one update.
// The existing mixed DeviceBarrier publishes reflectors and acknowledges all
// tail readers before the same 64 reflector slots are reused. AICs only join
// the phase barriers; all QR arithmetic in this FP16 backend belongs to AIV.
#ifdef __DAV_C220_VEC__
namespace {
class HalfQr {
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    LocalTensor<float> x,v,product,scratch,scalar;
    LocalTensor<half> h,tile;
    GlobalTensor<half> input,a,r;
    GlobalTensor<float> y,tau;
    int m,n,mp,ld,m2v,v2s,s2v,v2m3,m3v,m3m2,s2m3;
public:
    __aicore__ inline void Init(GM_ADDR in,GM_ADDR matrix,GM_ADDR reflectors,
        GM_ADDR coefficients,GM_ADDR out,int rows,int cols,int inputLd) {
        m=rows;n=cols;mp=(m+63)/64*64;ld=inputLd;
        input.SetGlobalBuffer((__gm__ half*)in); a.SetGlobalBuffer((__gm__ half*)matrix);
        r.SetGlobalBuffer((__gm__ half*)out); y.SetGlobalBuffer((__gm__ float*)reflectors);
        tau.SetGlobalBuffer((__gm__ float*)coefficients);
        pipe.InitBuffer(storage,180*1024);
        x=storage.Get<float>();v=x[8192];product=x[16384];scratch=x[24576];scalar=x[32768];
        h=x[32832].ReinterpretCast<half>();tile=h[8192];
        m2v=pipe.FetchEventID(HardEvent::MTE2_V);v2s=pipe.FetchEventID(HardEvent::V_S);
        s2v=pipe.FetchEventID(HardEvent::S_V);v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
        m3v=pipe.FetchEventID(HardEvent::MTE3_V);m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
        s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
    }
    // Gather 32 strided half scalars with an MTE2 block descriptor. The UB
    // records are padded to 32 bytes, then packed locally before one GM store.
    __aicore__ inline void Gather(GlobalTensor<half> src,int64_t offset,int stride,
        int count,int destination) {
        SetFlag<HardEvent::MTE3_MTE2>(m3m2);WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopyExtParams cp{static_cast<uint16_t>(count),2,
            static_cast<uint32_t>(stride*2-2),0,0};
        DataCopyPad(tile,src[offset],cp,DataCopyPadExtParams<half>{true,0,15,(half)0});
        SetFlag<HardEvent::MTE2_V>(m2v);WaitFlag<HardEvent::MTE2_V>(m2v);
        SetFlag<HardEvent::V_S>(v2s);WaitFlag<HardEvent::V_S>(v2s);
        for(int i=0;i<count;++i) h.SetValue(destination+i,tile.GetValue(i*16));
    }
    __aicore__ inline void PackInput() {
        for(int c=GetBlockIdx();c<n;c+=GetBlockNum()*2) {
            for(int base=0;base<mp;base+=32) {
                SetFlag<HardEvent::S_V>(s2v);WaitFlag<HardEvent::S_V>(s2v);
                Duplicate(h,(half)0,32);
                const int count=min(32,max(0,m-base));
                if(count) Gather(input,static_cast<int64_t>(base)*ld+c,ld,count,0);
                SetFlag<HardEvent::S_MTE3>(s2m3);WaitFlag<HardEvent::S_MTE3>(s2m3);
                SetFlag<HardEvent::V_MTE3>(v2m3);WaitFlag<HardEvent::V_MTE3>(v2m3);
                DataCopy(a[static_cast<int64_t>(c)*mp+base],h,32);
                SetFlag<HardEvent::MTE3_V>(m3v);WaitFlag<HardEvent::MTE3_V>(m3v);
            }
        }
    }
    __aicore__ inline void LoadColumn(int c) {
        SetFlag<HardEvent::MTE3_MTE2>(m3m2);WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        DataCopy(h,a[static_cast<int64_t>(c)*mp],mp);
        SetFlag<HardEvent::MTE2_V>(m2v);WaitFlag<HardEvent::MTE2_V>(m2v);
        Cast(x,h,RoundMode::CAST_NONE,mp);
    }
    __aicore__ inline void StoreColumn(int c) {
        Cast(h,x,RoundMode::CAST_RINT,mp);
        SetFlag<HardEvent::V_MTE3>(v2m3);WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopy(a[static_cast<int64_t>(c)*mp],h,mp);
        SetFlag<HardEvent::MTE3_V>(m3v);WaitFlag<HardEvent::MTE3_V>(m3v);
    }
    __aicore__ inline float Sum() {
        ReduceSum(scalar,product,scratch,mp);
        SetFlag<HardEvent::V_S>(v2s);WaitFlag<HardEvent::V_S>(v2s);
        return scalar.GetValue(0);
    }
    __aicore__ inline void Apply(int j) {
        DataCopy(v,y[static_cast<int64_t>(j)*mp],mp);
        DataCopy(scalar,tau[j*8],8);
        SetFlag<HardEvent::MTE2_V>(m2v);WaitFlag<HardEvent::MTE2_V>(m2v);
        SetFlag<HardEvent::V_S>(v2s);WaitFlag<HardEvent::V_S>(v2s);
        const float coefficient=scalar.GetValue(0);
        Mul(product,x,v,mp);
        const float dot=Sum()*coefficient;
        Muls(product,v,dot,mp);Sub(x,x,product,mp);
    }
    __aicore__ inline void Pivot(int column,int slot) {
        LoadColumn(column);
        for(int j=0;j<slot;++j) Apply(j);
        Mul(product,x,x,mp);
        if(column) Duplicate(product,0.0f,column);
        const float norm=sqrt(max(0.0f,Sum()));
        const float alpha=x.GetValue(column);
        const float beta=alpha>=0.0f?-norm:norm;
        const float coefficient=norm>0.0f?(beta-alpha)/beta:0.0f;
        SetFlag<HardEvent::S_V>(s2v);WaitFlag<HardEvent::S_V>(s2v);
        if(norm>0.0f) Muls(v,x,1.0f/(alpha-beta),mp);
        else Duplicate(v,0.0f,mp);
        if(column) Duplicate(v,0.0f,column);
        SetFlag<HardEvent::V_S>(v2s);WaitFlag<HardEvent::V_S>(v2s);
        v.SetValue(column,1.0f);x.SetValue(column,beta);
        // VEC operands must start at a 32-byte UB boundary. Clear at most
        // seven boundary floats with scalar stores, then use aligned VEC.
        const int tail=(column+8)/8*8;
        for(int i=column+1;i<min(mp,tail);++i) x.SetValue(i,0.0f);
        SetFlag<HardEvent::S_V>(s2v);WaitFlag<HardEvent::S_V>(s2v);
        if(mp>tail) Duplicate(x[tail],0.0f,mp-tail);
        Duplicate(scalar,coefficient,8);
        SetFlag<HardEvent::V_MTE3>(v2m3);WaitFlag<HardEvent::V_MTE3>(v2m3);
        SetFlag<HardEvent::S_MTE3>(s2m3);WaitFlag<HardEvent::S_MTE3>(s2m3);
        DataCopy(y[static_cast<int64_t>(slot)*mp],v,mp);
        DataCopy(tau[slot*8],scalar,8);
        SetFlag<HardEvent::MTE3_V>(m3v);WaitFlag<HardEvent::MTE3_V>(m3v);
        StoreColumn(column);
    }
    __aicore__ inline void UpdateTail(int panel,int width) {
            for(int c=panel+width+GetBlockIdx();c<n;c+=GetBlockNum()*2) {
                LoadColumn(c);
                for(int j=0;j<width;++j) Apply(j);
                StoreColumn(c);
            }
    }
    __aicore__ inline void Extract() {
        for(int row=GetBlockIdx();row<n;row+=GetBlockNum()*2) {
            for(int base=0;base<n;base+=32)
                Gather(a,static_cast<int64_t>(base)*mp+row,mp,min(32,n-base),base);
            SetFlag<HardEvent::S_MTE3>(s2m3);WaitFlag<HardEvent::S_MTE3>(s2m3);
            DataCopyExtParams cp{1,static_cast<uint32_t>(n*2),0,0,0};
            DataCopyPad(r[static_cast<int64_t>(row)*n],h,cp);
            SetFlag<HardEvent::MTE3_V>(m3v);WaitFlag<HardEvent::MTE3_V>(m3v);
        }
    }
};
}
#endif

extern "C" __global__ __aicore__ void mp_half_qr(GM_ADDR input,GM_ADDR matrix,
    GM_ADDR y,GM_ADDR tau,GM_ADDR r,GM_ADDR completion,int32_t m,int32_t n,int32_t ld) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
#ifdef __DAV_C220_VEC__
    HalfQr op;op.Init(input,matrix,y,tau,r,m,n,ld);
    op.PackInput();
#endif
    blocked_jacobi::DeviceBarrier(); // padded FP16 columns -> pivot owners
    for(int panel=0;panel<n;panel+=64) {
        const int width=min(64,n-panel);
        for(int j=0;j<width;++j) {
#ifdef __DAV_C220_VEC__
            if(GetBlockIdx()==j%40) op.Pivot(panel+j,j);
#endif
            blocked_jacobi::DeviceBarrier(); // v/tau -> subsequent pivot readers
        }
#ifdef __DAV_C220_VEC__
        op.UpdateTail(panel,width);
#endif
        blocked_jacobi::DeviceBarrier(); // all tail writes/readers -> slot reuse
    }
#ifdef __DAV_C220_VEC__
    op.Extract();
#endif
    blocked_jacobi::DeviceBarrier(); // compact R -> completion publication
#ifdef __DAV_C220_VEC__
    GlobalTensor<int64_t> done;done.SetGlobalBuffer((__gm__ int64_t*)completion);
    const int lane=GetBlockIdx();
    done.SetValue(lane*8,0x485152);done.SetValue(lane*8+1,lane);
    DataCacheCleanAndInvalid<int64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(done[lane*8]);
#endif
    blocked_jacobi::DeviceBarrier(); // all lane completion records -> host
}
