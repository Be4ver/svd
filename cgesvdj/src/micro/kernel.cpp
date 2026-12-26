#include "kernel_operator.h"
#include "contract.hpp"

namespace bcj {
using namespace AscendC;
using Vec = LocalTensor<float>;

// AIV-only resident path derived from BatchedGesvdj/square_rotation.hpp.
// A pair slot holds the same two rows for one matrix throughout a round.
class Jacobi {
public:
    __aicore__ inline void Init(TPipe& pipe, int order, int columns, int length, int width)
    {
        order_ = order;
        cols_ = columns;
        length_ = length;
        width_ = width;
        slots_ = order / 2 * width;
        plane_ = 2 * slots_ * length;
        pipe.InitBuffer(buffer_, kUbWords * sizeof(float));
        a_ = buffer_.Get<float>();
        b_ = a_[2 * kPlane];
        products_ = a_[4 * kPlane];
        p_ = products_[kProducts];
        coeff_ = p_[kParams];
        trace_ = coeff_[kBroadcast].ReinterpretCast<uint64_t>();
        v2s_ = pipe.FetchEventID(HardEvent::V_S);
    }

    __aicore__ inline void Run(GM_ADDR input, GM_ADDR sigma, GM_ADDR output, GM_ADDR trace,
        int panels, int workers, int maxSweeps, float tol, int flags)
    {
        GlobalTensor<float> in, out, norms;
        GlobalTensor<uint64_t> stats;
        in.SetGlobalBuffer((__gm__ float*)input);
        norms.SetGlobalBuffer((__gm__ float*)sigma);
        stats.SetGlobalBuffer((__gm__ uint64_t*)trace);
        const bool vectors = flags & 1, normalize = flags & 2;
        if (vectors) out.SetGlobalBuffer((__gm__ float*)output);
        const int worker = GetBlockIdx();
        const int normSize = (2 * slots_ + 7) / 8 * 8;
        for (int panel = worker; panel < panels; panel += workers) {
            const int64_t offset = static_cast<int64_t>(panel) * 2 * plane_;
            const uint64_t start = GetSystemCycle();
            DataCopy(a_, in[offset], 2 * plane_);
            PipeBarrier<PIPE_ALL>(); // Load: private MTE2 input must precede Vector reads.
            const uint64_t loaded = GetSystemCycle();
            int rotations = 0, sweeps = 0;
            auto src = a_, dst = b_;
            Duplicate(p_, 0.0f, kParams);
            Duplicate(p_[One], 1.0f, kPitch);
            Duplicate(p_[Target], 0x1p60f, kPitch);
            Duplicate(p_[MinusOne], -1.0f, kPitch);
            // cgesvdj budgets updates separately from the last complete check.
            for (; sweeps <= maxSweeps;) {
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
            DataCopy(norms[static_cast<int64_t>(panel) * normSize], p_, normSize);
            if (vectors) DataCopy(out[offset], src, 2 * plane_);
            PipeBarrier<PIPE_ALL>(); // Store: drain both outputs before timing and UB reuse.
            const uint64_t stored = GetSystemCycle();
            trace_.SetValue(PanelId, panel);
            trace_.SetValue(WorkerId, worker);
            trace_.SetValue(Sweeps, sweeps);
            trace_.SetValue(LastRotations, rotations);
            trace_.SetValue(LoadCycles, loaded - start);
            trace_.SetValue(SolveCycles, solved - loaded);
            trace_.SetValue(NormalizeCycles, ready - solved);
            trace_.SetValue(StoreCycles, stored - ready);
            PipeBarrier<PIPE_ALL>(); // Publish the completed Scalar trace to MTE3.
            DataCopy(stats[static_cast<int64_t>(panel) * TraceWords], trace_, TraceWords);
            PipeBarrier<PIPE_ALL>(); // The next panel may overwrite the private trace.
        }
    }

private:
    enum Field {
        One = 12 * kPitch, Activity = 13 * kPitch, Cos = 14 * kPitch,
        Sr = 15 * kPitch, Si = 16 * kPitch, NegSr = 17 * kPitch, NegSi = 18 * kPitch,
        Target = 19 * kPitch, MinusOne = 22 * kPitch
    };

    __aicore__ inline void Norms(Vec src, Vec result, int rows)
    {
        const uint8_t step = length_ / 8, compact = cols_ / 8;
        auto im = src[plane_];
        const BinaryRepeatParams rep{1, 1, 1, compact, step, step};
        Mul(products_, src, src, uint64_t(cols_), rows, rep);
        MulAddDst(products_, im, im, uint64_t(cols_), rows, rep);
        WholeReduceSum(result, products_, cols_, rows, 1, 1, compact);
    }

    __aicore__ inline void Gram(Vec src)
    {
        const uint8_t step = length_ / 8, compact = cols_ / 8;
        const BinaryRepeatParams rep{1, 1, 1, compact, step, step};
        auto xr = src, yr = src[slots_ * length_];
        auto xi = xr[plane_], yi = yr[plane_];
        Norms(xr, p_, slots_);
        Norms(yr, p_[kPitch], slots_);
        // g = x y^H. Combine each pair of products before reduction.
        Mul(products_, xr, yr, uint64_t(cols_), slots_, rep);
        MulAddDst(products_, xi, yi, uint64_t(cols_), slots_, rep);
        WholeReduceSum(p_[2 * kPitch], products_, cols_, slots_, 1, 1, compact);
        auto tmp = products_[kPitch * 32];
        Mul(products_, xi, yr, uint64_t(cols_), slots_, rep);
        Mul(tmp, xr, yi, uint64_t(cols_), slots_, rep);
        Sub(products_, products_, tmp, slots_ * cols_);
        WholeReduceSum(p_[3 * kPitch], products_, cols_, slots_, 1, 1, compact);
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
        Max(scale, a, b, n);
        Maxs(scale, scale, 0x1p-60f, n);
        Div(scale, p_[Target], scale, n);
        Sub(d, b, a, n);
        Mul(d, d, scale, n);
        Muls(d, d, 0.5f, n);
        Mul(r, r, scale, n);
        Mul(i, i, scale, n);
        Mul(mag, r, r, n);
        MulAddDst(mag, i, i, n);
        Mul(h, d, d, n);
        Add(h, h, mag, n);
        Sqrt(h, h, n);
        Abs(den, d, n);
        Add(den, den, h, n);
        Maxs(den, den, 1e-30f, n);
        Sqrt(tmp, a, n);
        Sqrt(threshold, b, n);
        Mul(threshold, threshold, tmp, n);
        Mul(threshold, threshold, scale, n);
        Muls(threshold, threshold, tol, n);
        Sqrt(mag, mag, n);
        Compare(active, mag, threshold, CMPMODE::GT, n);
        CompareScalar(sign, d, 0.0f, CMPMODE::GE, n);
        Select(factor, sign, p_[One], p_[MinusOne], SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        Select(factor, active, factor, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
        Abs(tmp, factor, n);
        Add(p_[Activity], p_[Activity], tmp, n);
        Div(factor, factor, den, n);
        Mul(r, r, factor, n);
        Mul(i, i, factor, n);
        Mul(h, r, r, n);
        MulAddDst(h, i, i, n);
        Adds(h, h, 1.0f, n);
        Sqrt(h, h, n);
        Div(p_[Cos], p_[One], h, n);
        Mul(p_[Sr], p_[Cos], r, n);
        Mul(p_[Si], p_[Cos], i, n);
        Muls(p_[NegSr], p_[Sr], -1.0f, n);
        Muls(p_[NegSi], p_[Si], -1.0f, n);
        Brcb(coeff_, p_[Cos], 5 * n / 8, {1, 8});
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
        const uint64_t mask = length_;
        Mul(o, x, c, mask, count, rep);
        Mul(o[plane_], x[plane_], c, mask, count, rep);
        MulAddDst(o, y, sr, mask, count, rep);
        MulAddDst(o[plane_], y[plane_], sr, mask, count, rep);
        MulAddDst(o, y[plane_], si, mask, count, rep);
        MulAddDst(o[plane_], y, negSi, mask, count, rep);
    }

    __aicore__ inline void Rotate(Vec src, Vec dst)
    {
        const int w = width_, last = slots_ - w;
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
        Mul(src, src, coeff_, uint64_t(cols_), rows, rep);
        Mul(src[plane_], src[plane_], coeff_, uint64_t(cols_), rows, rep);
    }

    TBuf<TPosition::VECCALC> buffer_;
    Vec a_, b_, products_, p_, coeff_;
    LocalTensor<uint64_t> trace_;
    int order_, cols_, length_, width_, slots_, plane_;
    TEventID v2s_;
};
} // namespace bcj

extern "C" __global__ __aicore__ void batched_cgesvdj(GM_ADDR input, GM_ADDR sigma,
    GM_ADDR output, GM_ADDR trace, int32_t panels, int32_t workers, int32_t order,
    int32_t columns, int32_t length, int32_t width, int32_t maxSweeps, float tol, int32_t flags)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    bcj::Jacobi solver;
    solver.Init(pipe, order, columns, length, width);
    solver.Run(input, sigma, output, trace, panels, workers, maxSweeps, tol, flags);
}
