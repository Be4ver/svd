#pragma once
#include "svd_vector.hpp"

namespace svd_ring {
using namespace AscendC;
using Vec=LocalTensor<float>;

// One resident panel per AIV. The even/odd row ring returns to its initial
// order after every sweep. Each vector repeat processes an independent pair.
template<bool Complex>
class Jacobi {
    static constexpr int kPitch=16, kPlane=20*1024;
    static constexpr int kProducts=2*kPitch*64, kParams=24*kPitch, kBroadcast=5*8*kPitch;
    static constexpr int words=2*kPlane+kProducts+kParams+kBroadcast+16;
    static constexpr float kMinPivotNorm=0x1p-30f;
    static_assert(words*4<=184*1024);
public:
    __aicore__ inline void Run(TPipe& pipe,GM_ADDR input,GM_ADDR sigma,GM_ADDR output,
                               GM_ADDR status,int order,int cols,int length,int maxSweeps,float tol,
                               bool normalize) {
        const uint64_t start=GetSystemCycle();
        order_=(order+1)/2*2; cols_=cols; length_=length;
        slots_=order_/2; plane_=order_*length;
        pipe.InitBuffer(buffer_,words*4);
        a_=buffer_.Get<float>(); b_=a_[kPlane]; products_=b_[kPlane];
        p_=products_[kProducts]; coeff_=p_[kParams];
        v2s_=pipe.FetchEventID(HardEvent::V_S);
        GlobalTensor<float> in, out, norms;
        in.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        norms.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sigma));
        const int normSize=(order+7)/8*8;
        const int count=(Complex?2:1)*plane_;
        DataCopy(a_,in,count);
        PipeBarrier<PIPE_ALL>(); // Load both planes, including any appended identity.
        const uint64_t loaded = GetSystemCycle();
        int rotations = 0, sweeps = 0;
        auto src = a_, dst = b_;
        Duplicate(p_, 0.0f, kParams);
        Duplicate(p_[One], 1.0f, kPitch);
        Duplicate(p_[Target], 0x1p60f, kPitch);
        Duplicate(p_[MinusOne], -1.0f, kPitch);
        // Both solvers budget updates separately from the last complete check.
        while (sweeps <= maxSweeps) {
            Duplicate(p_[Activity], 0.0f, kPitch);
            for (int round = 0; round < order_ - 1; ++round) {
                Gram(src);
                Angles(tol);
                if (sweeps == maxSweeps) {
                    // Preserve every row while advancing the same pair ring.
                    Duplicate(coeff_, 1.0f, 8 * kPitch);
                    Duplicate(coeff_[8 * kPitch], 0.0f, 32 * kPitch);
                }
                Rotate(src, dst);
                auto tmp = src;
                src = dst;
                dst = tmp;
            }
            WholeReduceSum(products_, p_[Activity], kPitch, 1, 1, 1, 8);
            SetFlag<HardEvent::V_S>(v2s_);
            WaitFlag<HardEvent::V_S>(v2s_); // Sweep: Scalar reads the final activity sum.
            rotations = static_cast<int>(products_.GetValue(0));
            if (!rotations || sweeps == maxSweeps) break;
            ++sweeps;
        }
        const uint64_t solved = GetSystemCycle();
        Finish(src, normalize, normSize);
        PipeBarrier<PIPE_ALL>(); // Normalize: release norms and rows to MTE3.
        const uint64_t ready = GetSystemCycle();
        DataCopy(norms,p_,normSize);
        if(output) {
            out.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
            DataCopy(out,src,count);
        }
        PipeBarrier<PIPE_ALL>(); // Drain all factors before status publication.
        svd_vector::Publish<Complex>(coeff_[kBroadcast],status,order,sweeps,rotations,0,start,loaded,solved,ready);
    }

private:
    enum Field {
        One = 12 * kPitch, Activity = 13 * kPitch, Cos = 14 * kPitch,
        Sr = 15 * kPitch, Si = 16 * kPitch, NegSr = 17 * kPitch, NegSi = 18 * kPitch,
        Target = 19 * kPitch, MinusOne = 22 * kPitch
    };

    // Accumulate disjoint 64-column strips into the same partial
    // lanes; reduce only once per row. Stride includes H, mask excludes it.
    __aicore__ inline void Dot(Vec x,Vec y,Vec out,int rows,bool imag) {
        const uint8_t step=length_/8;
        const BinaryRepeatParams rep{1,1,1,8,step,step};
        auto tmp=products_[kPitch*64];
        const uint64_t n=cols_<64?cols_:64;
        if(Complex && imag) {
            Mul(products_,x[plane_],y,n,rows,rep);
            Mul(tmp,x,y[plane_],n,rows,rep);
        } else {
            Mul(products_,x,y,n,rows,rep);
            if constexpr(Complex) MulAddDst(products_,x[plane_],y[plane_],n,rows,rep);
        }
        for(int off=64;off<cols_;off+=64) {
            const uint64_t mask=cols_-off<64?cols_-off:64;
            if(Complex && imag) {
                MulAddDst(products_,x[plane_+off],y[off],mask,rows,rep);
                MulAddDst(tmp,x[off],y[plane_+off],mask,rows,rep);
            } else {
                MulAddDst(products_,x[off],y[off],mask,rows,rep);
                if constexpr(Complex) MulAddDst(products_,x[plane_+off],y[plane_+off],mask,rows,rep);
            }
        }
        if(Complex && imag) Sub(products_,products_,tmp,n,rows,{1,1,1,8,8,8});
        WholeReduceSum(out,products_,n,rows,1,1,8);
    }

    __aicore__ inline void Norms(Vec src,Vec result,int rows) {
        Dot(src,src,result,rows,false);
    }

    __aicore__ inline void Gram(Vec src) {
        auto y=src[slots_*length_];
        if(slots_==kPitch) Norms(src,p_,2*kPitch);
        else {
            Norms(src,p_,slots_);
            Norms(y,p_[kPitch],slots_);
        }
        Dot(src,y,p_[2*kPitch],slots_,false);
        if constexpr(Complex) Dot(src,y,p_[3*kPitch],slots_,true);
    }

    __aicore__ inline void Angles(float tol)
    {
        // delta=(b-a)/2, complex t=sign(delta)*g/(|delta|+hypot(delta,|g|)).
        // A single matrix scale cannot protect two small but correlated
        // rows. Rescale every pair before squaring. |scaled g| <= 2^60
        // by Cauchy-Schwarz, and the multiplier is bounded by 2^120.
        constexpr int n = kPitch;
        auto a = p_, b = p_[n], r = p_[2*n], i = p_[3*n];
        auto d = p_[4*n], den = p_[5*n], mag = p_[6*n], threshold = p_[7*n];
        auto h = p_[8*n], tmp = p_[9*n], factor = p_[10*n], scale = p_[11*n];
        auto sign = p_[20*n].ReinterpretCast<uint8_t>();
        auto active = p_[21*n].ReinterpretCast<uint8_t>();
        // Keep the same normal-mask repeat for all operations. A
        // count-mode arithmetic call would reset mask mode at every step.
        constexpr uint64_t mask = n;
        const BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
        const UnaryRepeatParams un{1, 1, 8, 8};
        Max(scale, a, b, mask, 1, bin);
        Maxs(scale, scale, kMinPivotNorm*kMinPivotNorm, mask, 1, un);
        Div(scale, p_[Target], scale, mask, 1, bin);
        Sub(d, b, a, mask, 1, bin);
        Mul(d, d, scale, mask, 1, bin);
        Muls(d, d, 0.5f, mask, 1, un);
        Mul(r, r, scale, mask, 1, bin);
        if constexpr(Complex) Mul(i, i, scale, mask, 1, bin);
        Mul(mag, r, r, mask, 1, bin);
        if constexpr(Complex) MulAddDst(mag, i, i, mask, 1, bin);
        Mul(h, d, d, mask, 1, bin);
        Add(h, h, mag, mask, 1, bin);
        Sqrt(h, h, mask, 1, un);
        Abs(den, d, mask, 1, un);
        Add(den, den, h, mask, 1, bin);
        Maxs(den, den, 1e-30f, mask, 1, un);
        // Both scaled squared norms are <= 2^60. Compare squared
        // magnitudes in the same units as the complex batched kernel.
        Maxs(tmp, a, kMinPivotNorm*kMinPivotNorm, mask, 1, un);
        Maxs(threshold, b, kMinPivotNorm*kMinPivotNorm, mask, 1, un);
        Mul(tmp, tmp, scale, mask, 1, bin);
        Mul(threshold, threshold, scale, mask, 1, bin);
        Mul(threshold, threshold, tmp, mask, 1, bin);
        Muls(threshold, threshold, tol * tol, mask, 1, un);
        // A width-one panel has only 16 pairs. Use a partial repeat, as
        // in the batched solver, to produce and consume the same mask.
        CompareScalar(sign, d, 0.0f, CMPMODE::GE, mask, 1, un);
        Select(factor, sign, p_[One], p_[MinusOne], SELMODE::VSEL_TENSOR_TENSOR_MODE,
               mask, 1, bin);
        Compare(active, mag, threshold, CMPMODE::GT, mask, 1, bin);
        Select(factor, active, factor, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, 1, bin);
        Abs(tmp, factor, mask, 1, un);
        Add(p_[Activity], p_[Activity], tmp, mask, 1, bin);
        Div(factor, factor, den, mask, 1, bin);
        Mul(r, r, factor, mask, 1, bin);
        if constexpr(Complex) Mul(i, i, factor, mask, 1, bin);
        Mul(h, r, r, mask, 1, bin);
        if constexpr(Complex) MulAddDst(h, i, i, mask, 1, bin);
        Adds(h, h, 1.0f, mask, 1, un);
        Sqrt(h, h, mask, 1, un);
        Div(p_[Cos], p_[One], h, mask, 1, bin);
        Mul(p_[Sr], p_[Cos], r, mask, 1, bin);
        if constexpr(Complex) Mul(p_[Si], p_[Cos], i, mask, 1, bin);
        Muls(p_[NegSr], p_[Sr], -1.0f, mask, 1, un);
        if constexpr(Complex) Muls(p_[NegSi], p_[Si], -1.0f, mask, 1, un);
        Brcb(coeff_, p_[Cos], (Complex?5:4) * n / 8, {1, 8});
    }

    // Apply x'=c*x-s*y or y'=c*y+conj(s)*x directly at its next ring
    // position. Exactly the same rotation updates the appended rows of H.
    template<bool First>
    __aicore__ inline void Segment(Vec src, Vec dst, int from, int to, int count)
    {
        const int side = First ? 0 : slots_, other = slots_ - side;
        auto x = src[(side + from) * length_], y = src[(other + from) * length_];
        auto o = dst[to * length_];
        auto c = coeff_[from * 8];
        auto sr = c[(First ? 3 : 1) * 8 * kPitch];
        auto si = c[2 * 8 * kPitch], negSi = c[4 * 8 * kPitch];
        const uint8_t step = length_ / 8;
        const BinaryRepeatParams rep{1, 1, 0, step, step, 1};
        for(int off=0;off<length_;off+=64) {
            const uint64_t mask=length_-off<64?length_-off:64;
            const int io=off+plane_;
            Mul(o[off],x[off],c,mask,count,rep);
            if constexpr(Complex) Mul(o[io],x[io],c,mask,count,rep);
            MulAddDst(o[off],y[off],sr,mask,count,rep);
            if constexpr(Complex) MulAddDst(o[io],y[io],sr,mask,count,rep);
            if constexpr(Complex) MulAddDst(o[off],y[io],si,mask,count,rep);
            if constexpr(Complex) MulAddDst(o[io],y[off],negSi,mask,count,rep);
        }
    }

    __aicore__ inline void Rotate(Vec src, Vec dst)
    {
        const int w = 1, last = slots_ - w;
        Segment<true>(src, dst, 0, 0, w);
        if (last == 0) {
            Segment<false>(src, dst, 0, slots_, w);
            return;
        }
        Segment<false>(src, dst, last, last, w);
        Segment<false>(src, dst, 0, slots_ + w, last);
        Segment<true>(src, dst, w, slots_, w);
        if (last > w) Segment<true>(src, dst, 2 * w, w, last - w);
    }

    __aicore__ inline void Finish(Vec src, bool normalize, int normSize)
    {
        const int rows = 2 * slots_;
        Duplicate(p_, 0.0f, normSize);
        Norms(src, p_, rows);
        Sqrt(p_, p_, normSize);
        if (!normalize) return;
        auto inv = p_[2 * kPitch], ones = p_[4 * kPitch];
        Duplicate(ones, 1.0f, normSize);
        Maxs(inv, p_, 1e-30f, normSize);
        Div(inv, ones, inv, normSize);
        Brcb(coeff_, inv, normSize / 8, {1, 8});
        const uint8_t step = length_ / 8;
        const BinaryRepeatParams rep{1, 1, 0, step, step, 1};
        for(int off=0;off<cols_;off+=64) {
            const uint64_t mask=cols_-off<64?cols_-off:64;
            const int io=off+plane_;
            Mul(src[off],src[off],coeff_,mask,rows,rep);
            if constexpr(Complex) Mul(src[io],src[io],coeff_,mask,rows,rep);
        }
    }

    TBuf<TPosition::VECCALC> buffer_;
    Vec a_, b_, products_, p_, coeff_;
    int order_, cols_, length_, slots_, plane_;
    TEventID v2s_;
};
} // namespace svd_ring
