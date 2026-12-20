#include "kernel_operator.h"
#include "projection_contract.hpp"
using namespace AscendC;
using namespace projection_contract;

namespace {

// A lane owns every kLanes-th contiguous tile. The single-use publication
// line for (phase,lane) is read on host only after ACL stream completion.
__aicore__ inline void Publish(GM_ADDR completion, int phase, int processed) {
    GlobalTensor<int32_t> status;
    status.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(completion));
    const int offset=GetBlockIdx()*(kLineBytes/sizeof(int32_t));
    status.SetValue(offset, kComplete+phase);
    status.SetValue(offset+1, GetBlockIdx());
    status.SetValue(offset+2, processed);
    DataCacheCleanAndInvalid<int32_t,CacheLine::SINGLE_CACHE_LINE,
        DcciDst::CACHELINE_OUT>(status[offset]);
}

#ifdef __DAV_C220_VEC__
// Load one tile from each completed product. The GM stride is in bytes.
// DataCopyPad advances each UB row to the next 32-byte boundary.
__aicore__ inline void MergePlanes(TPipe& pipe,LocalTensor<float> x,GM_ADDR input,
        GM_ADDR output,GM_ADDR completion,int count,int stride,float factor) {
#if defined(SVD_FLOAT_PROJECTION)
    using Partial=float;
#else
    using Partial=int32_t;
#endif
    GlobalTensor<Partial> src;
    GlobalTensor<float> dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ Partial*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    auto rows=x[2*kMergeTile].ReinterpretCast<Partial>();
#if !defined(SVD_FLOAT_PROJECTION)
    auto current=x[kMergeTile];
#endif
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m2=pipe.FetchEventID(HardEvent::V_MTE2);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V);
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    int processed=0;
    for(int start=GetBlockIdx()*kMergeTile;start<count;start+=kLanes*kMergeTile) {
        const int len=count-start<kMergeTile ? count-start : kMergeTile;
        const int pitch=(len+7)/8*8;
        const uint32_t bytes=len*sizeof(Partial);
        const DataCopyExtParams read{kDigits,bytes,static_cast<uint32_t>((stride-len)*4),0,0};
        SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
        DataCopyPad(rows,src[start],read,DataCopyPadExtParams<Partial>{false,0,0,0});
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        for(int j=0;j<kDigits;++j) {
#if defined(SVD_FLOAT_PROJECTION)
            if(!j) Muls(x,rows,1.f,len);
            else {
                Muls(x,x,static_cast<float>(kRadix),len);
                Add(x,rows[j*pitch],x,len);
            }
#else
            if(!j) Cast(x,rows,RoundMode::CAST_RINT,len);
            else {
                Cast(current,rows[j*pitch],RoundMode::CAST_RINT,len);
                Muls(x,x,static_cast<float>(kRadix),len);
                Add(x,current,x,len);
            }
#endif
        }
        Muls(x,x,factor,len);
        SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
        DataCopyPad(dst[start],x,DataCopyExtParams{1,bytes,0,0,0});
        SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
        processed+=len;
    }
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    Publish(completion,2,processed);
}
#endif

#if !defined(SVD_FLOAT_PROJECTION) && defined(__DAV_C220_VEC__)
#if defined(SVD_RADIX256_PROJECTION)
// The original four tile slots remain x, carry, nearest and the two
// narrow conversion buffers. Six private FP32 tiles hold exact integer
// digits until a backwards carry has made each of them representable.
__aicore__ inline void Expand256(LocalTensor<float> x,int len) {
    auto carry=x[kTile];
    auto nearest=x[2*kTile].ReinterpretCast<int32_t>();
    auto planes=x[4*kTile];
    for(int j=0;j<kDigits;++j) {
        auto current=planes[j*kTile];
        Cast(nearest,x,RoundMode::CAST_RINT,len);
        Cast(current,nearest,RoundMode::CAST_NONE,len);
        if(j+1<kDigits) {
            Sub(x,x,current,len);
            Muls(x,x,256.f,len);
        }
    }
    // Rounding to nearest can give +128. A lower plane can add one
    // more. Recode 128,129 as -128,-127 and increment the preceding
    // digit, preserving the represented value exactly in both cases.
    for(int j=kDigits-1;j>0;--j) {
        auto current=planes[j*kTile],previous=planes[(j-1)*kTile];
        Adds(carry,current,-127.f,len);
        Maxs(carry,carry,0.f,len);
        Mins(carry,carry,1.f,len);
        Add(previous,previous,carry,len);
        Axpy(current,carry,-256.f,len);
    }
}
#endif

// A[m,n] -> successive digit blocks, V[n,n] -> upper triangular block Toeplitz.
// The columns of each row have contiguous groups of n signed digits.
__aicore__ inline void PackedRight(TPipe& pipe,LocalTensor<float> x,GM_ADDR input,
        GM_ADDR output,GM_ADDR completion,int count,int mode,int n,float factor) {
    auto y=x[kTile];
    auto integers=x[2*kTile].ReinterpretCast<int32_t>();
    auto halves=x[3*kTile].ReinterpretCast<half>();
    auto bytes=x[3*kTile+kTile/2].ReinterpretCast<int8_t>();
    auto zeros=x.ReinterpretCast<int8_t>();
    GlobalTensor<float> src,dst;
    GlobalTensor<int32_t> products;
    GlobalTensor<int8_t> packed;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    products.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(input));
    packed.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m2=pipe.FetchEventID(HardEvent::V_MTE2);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V);
    const int m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    int processed=0;
    const int tile=PackedTile(count,n);
    for(int start=GetBlockIdx()*tile; start<count; start+=kLanes*tile) {
        const int len=count-start<tile?count-start:tile;
        const auto rows=static_cast<uint16_t>(len/n);
        const int base=start*kDigits;
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
        if(mode==5) {
            const DataCopyParams load{rows,static_cast<uint16_t>(n/8),
                static_cast<uint16_t>((kDigits-1)*n/8),0};
            for(int j=0;j<kDigits;++j) {
                SetFlag<HardEvent::V_MTE2>(v2m2); WaitFlag<HardEvent::V_MTE2>(v2m2);
                DataCopy(integers,products[base+j*n],load);
                SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
                if (!j) Cast(x,integers,RoundMode::CAST_RINT,len);
                else {
                    Cast(y,integers,RoundMode::CAST_RINT,len);
                    Muls(x,x,static_cast<float>(kRadix),len);
                    Add(x,x,y,len);
                }
            }
            Muls(x,x,factor,len);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            DataCopy(dst[start],x,len);
            SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
        } else {
            DataCopy(x,src[start],len);
            SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
            Muls(x,x,factor,len);
            const DataCopyParams store{rows,static_cast<uint16_t>(n/32),0,
                static_cast<uint16_t>((kDigits-1)*n/32)};
#if defined(SVD_RADIX256_PROJECTION)
            Expand256(x,len);
#endif
            for(int j=0;j<kDigits;++j) {
#if defined(SVD_RADIX256_PROJECTION)
                Cast(halves,x[(4+j)*kTile],RoundMode::CAST_RINT,len);
                Cast(bytes,halves,RoundMode::CAST_RINT,len);
#else
                Cast(integers,x,RoundMode::CAST_RINT,len);
                Cast(y,integers,RoundMode::CAST_NONE,len);
                Cast(halves,y,RoundMode::CAST_RINT,len);
                Cast(bytes,halves,RoundMode::CAST_RINT,len);
                Sub(x,x,y,len);
                Muls(x,x,static_cast<float>(kRadix),len);
#endif
                SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
                const int copies=mode==3?1:kDigits-j;
                for(int i=0;i<copies;++i)
                    DataCopy(packed[base+i*kDigits*n*n+(i+j)*n],bytes,store);
                SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
            }
            if (mode==4) {
                // The residual is dead. Use the contiguous X+Y scratch for
                // up to six zero blocks per row (at most 24576 bytes).
                Duplicate(x,0.f,(kDigits-1)*len/4);
                SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
                for(int i=1;i<kDigits;++i)
                    DataCopy(packed[base+i*kDigits*n*n],zeros,
                        DataCopyParams{rows,static_cast<uint16_t>(i*n/32),0,
                            static_cast<uint16_t>((kDigits-i)*n/32)});
                SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
            }
        }
        processed+=len;
    }
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    Publish(completion,mode-3,processed);
}
#endif
} // namespace

// Modes 0/1 expand A (forward) or L (reverse) into signed digits.
// Mode 2 consumes one complete anti-diagonal dot and accumulates in FP32.
// Modes 3/4/5 use layer as the short dimension of a packed right product.
// Mode 6 uses layer as the aligned stride of independent result planes.
// All modes are AIV-only and use the caller's single ordered stream.
extern "C" __global__ __aicore__ void mp_projection(
    GM_ADDR input, GM_ADDR output, GM_ADDR completion, int32_t count,
    int32_t mode, int32_t layer, int32_t digits, float factor)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#ifdef __DAV_C220_VEC__
    TPipe pipe;
    TBuf<TPosition::VECCALC> scratch;
    constexpr int slots=4+(kDigitBits==8?kDigits:0);
    static_assert(kTile*slots*sizeof(float)<=192*1024);
    pipe.InitBuffer(scratch,kTile*slots*sizeof(float));
    // The first 64 KiB contain x/y/nearest at 16 KiB each, 8 KiB of
    // exact half digits, and 4 KiB of packed bytes.
    auto x=scratch.Get<float>();
    if(mode==kMergePlanes) {
        MergePlanes(pipe,x,input,output,completion,count,layer,factor);
        return;
    }
#if !defined(SVD_FLOAT_PROJECTION)
    if (mode>=3) {
        PackedRight(pipe,x,input,output,completion,count,mode,layer,factor);
        return;
    }
#endif
    auto y=x[kTile];
    auto nearest=x[2*kTile].ReinterpretCast<int32_t>();
    auto asHalf=x[3*kTile].ReinterpretCast<half>();
    GlobalTensor<float> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
#if defined(SVD_FLOAT_PROJECTION)
    auto packed=y;
    GlobalTensor<float> slices;
    slices.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
#else
    auto packed=x[3*kTile+kTile/2].ReinterpretCast<int8_t>();
    GlobalTensor<int8_t> slices;
    GlobalTensor<int32_t> products;
    slices.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(output));
    products.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(input));
#endif
    const int m2v=pipe.FetchEventID(HardEvent::MTE2_V);
    const int v2m3=pipe.FetchEventID(HardEvent::V_MTE3);
    const int m3v=pipe.FetchEventID(HardEvent::MTE3_V);
    const int m3m2=pipe.FetchEventID(HardEvent::MTE3_MTE2);
    const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
    int processed=0;
    for(int start=GetBlockIdx()*kTile; start<count; start+=kLanes*kTile) {
        const int len=count-start<kTile ? count-start : kTile;
        const DataCopyExtParams cp{1,static_cast<uint32_t>(len*4),0,0,0};
        const DataCopyPadExtParams<float> pad{false,0,0,0};
        SetFlag<HardEvent::MTE3_MTE2>(m3m2); WaitFlag<HardEvent::MTE3_MTE2>(m3m2);
#if !defined(SVD_FLOAT_PROJECTION)
        if (mode==2)
            DataCopyPad(nearest,products[start],cp,DataCopyPadExtParams<int32_t>{false,0,0,0});
        else
#endif
            DataCopyPad(x,src[start],cp,pad);
        if (mode==2 && layer) DataCopyPad(y,dst[start],cp,pad);
        SetFlag<HardEvent::MTE2_V>(m2v); WaitFlag<HardEvent::MTE2_V>(m2v);
        if (mode<2) {
            Muls(x,x,factor,len);
#if defined(SVD_RADIX256_PROJECTION)
            Expand256(x,len);
#endif
            for (int j=0; j<digits; ++j) {
#if defined(SVD_RADIX256_PROJECTION)
                Cast(asHalf,x[(4+j)*kTile],RoundMode::CAST_RINT,len);
                Cast(packed,asHalf,RoundMode::CAST_RINT,len);
#else
                // Round directly to integer before narrowing. A preliminary
                // half conversion would lose the low bits of the residual.
                Cast(nearest,x,RoundMode::CAST_RINT,len);
                Cast(y,nearest,RoundMode::CAST_NONE,len);
#if !defined(SVD_FLOAT_PROJECTION)
                Cast(asHalf,y,RoundMode::CAST_RINT,len);
                Cast(packed,asHalf,RoundMode::CAST_RINT,len);
#endif
                Sub(x,x,y,len);
                Muls(x,x,static_cast<float>(kRadix),len);
#endif
                const int plane=mode ? digits-1-j : j;
                const int64_t offset=static_cast<int64_t>(plane)*count+start;
                SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
                DataCopyPad(slices[offset],packed,
                            DataCopyExtParams{1,static_cast<uint32_t>(len*kDigitBytes),0,0,0});
                SetFlag<HardEvent::MTE3_V>(m3v); WaitFlag<HardEvent::MTE3_V>(m3v);
            }
        } else {
#if !defined(SVD_FLOAT_PROJECTION)
            Cast(x,nearest,RoundMode::CAST_RINT,len);
#endif
            if (layer) {
                Muls(y,y,static_cast<float>(kRadix),len);
                Add(x,x,y,len);
            }
            if (layer+1==digits) Muls(x,x,factor,len);
            SetFlag<HardEvent::V_MTE3>(v2m3); WaitFlag<HardEvent::V_MTE3>(v2m3);
            DataCopyPad(dst[start],x,cp);
        }
        processed+=len;
    }
    SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
    Publish(completion, mode<2 ? mode : layer+2, processed);
#endif
}
