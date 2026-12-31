#include "../svd_device_input.hpp"
#include "kernel_operator.h"
#include "contract.hpp"
#include "../svd_replay.hpp"
#include "qr.hpp"
#include "sparse.hpp"

namespace bcj {
using namespace AscendC;
using Vec = LocalTensor<float>;

// AIV-only resident path derived from BatchedGesvdj/square_rotation.hpp.
// A pair slot holds the same two rows for one matrix throughout a round.
class Jacobi {
public:
    __aicore__ inline void Init(TPipe& pipe)
    {
        pipe.InitBuffer(buffer_, kUbWords * sizeof(float));
        a_ = buffer_.Get<float>();
        s2v_ = pipe.FetchEventID(HardEvent::S_V);
        v2s_ = pipe.FetchEventID(HardEvent::V_S);
    }

    // The narrow final wave uses the same UB, event IDs and AIVs.
    __aicore__ inline void Configure(int order, int columns, int length, int width)
    {
        order_ = order;
        cols_ = columns;
        length_ = length;
        width_ = width;
        slots_ = order / 2 * width;
        plane_ = 2 * slots_ * length;
        const bool compact = plane_ > kPlane;
        b_ = a_[(compact ? 2 * plane_ : 2 * kPlane) + kSkew];
        p_ = a_[4 * kPlane + kSkew];
        pitch_ = slots_ <= 16 ? 16 : slots_ <= 32 ? 32 : slots_ <= 64 ? 64 : 128;
        coeff_ = p_[kParams];
        map_ = coeff_[kBroadcast].ReinterpretCast<uint32_t>();
        chunks_ = map_[2 * kPitch];
        trace_ = chunks_[3 * kPitch].ReinterpretCast<uint64_t>();
        reuse_ = (slots_ >= 24 && order_ >= 6) || order_ == 32 || order_ == 24;
        if (reuse_) {
            if (cols_ == 24) {
                const int step = (slots_ + 7) / 8 * 8;
                for (int block = 0; block < 3; ++block) {
                    for (int j = 0; j < slots_; ++j)
                        chunks_.SetValue(block * step + j, (3 * j + block) * sizeof(float));
                    for (int j = slots_; j < step; ++j)
                        chunks_.SetValue(block * step + j, 0);
                }
            }
            // Map the diagonal onto the same ring permutation as Rotate.
            for (int j = 0; j < pitch_; ++j) {
                const int x = j >= slots_ || j < width ? j :
                    j >= slots_ - width ? pitch_ + j : j + width;
                const int y = j >= slots_ ? pitch_ + j :
                    j < width ? j + width : pitch_ + j - width;
                map_.SetValue(j, x * sizeof(float));
                map_.SetValue(pitch_ + j, y * sizeof(float));
            }
            SetFlag<HardEvent::S_V>(s2v_);
            WaitFlag<HardEvent::S_V>(s2v_); // Make the scalar permutation visible to Gather.
        }
    }

    // b_ is unused until SquareQr / DenseSweep. Compact panels have
    // exactly 2*32*6*32 words left, enough for both data planes without H.
    __aicore__ inline void Prepare(GlobalTensor<float> exponents,int padded)
    {
        const int rows=order_*width_, pitch=width_*cols_;
        for(int side=0;side<2;++side) {
            for(int i=0;i<rows;i+=128)
                Copy(b_[(side*rows+i)*cols_],a_[side*plane_+i*length_],uint64_t(cols_),
                     uint8_t(min(128,rows-i)),{1,1,uint8_t(cols_/8),uint8_t(length_/8)});
        }
        PipeBarrier<PIPE_V>();
        auto bits=b_.ReinterpretCast<uint32_t>();
        auto mag=b_.ReinterpretCast<int32_t>();
        ShiftLeft(bits,bits,1u,2*rows*cols_);
        PipeBarrier<PIPE_V>();
        ShiftRight(bits,bits,1u,2*rows*cols_);
        PipeBarrier<PIPE_V>();
        for(int n=2*order_;n>1;) {
            const int half=(n+1)/2;
            Max(mag,mag,mag[half*pitch],(n-half)*pitch);
            PipeBarrier<PIPE_V>();
            n=half;
        }
        PipeBarrier<PIPE_ALL>(); // peak lanes -> Scalar. p_ not live yet.
        const int step=width_*length_;
        for(int lane=0;lane<width_;++lane) {
            int peak=0;
            for(int j=0;j<cols_;++j) peak=max(peak,mag.GetValue(lane*cols_+j));
            int e=svd_pre::ScaleExponent(peak,39);
            p_.SetValue(lane,float(e));
            if(!e) continue;
            for(int side=0;side<2;++side) {
                auto x=a_[side*plane_+lane*length_];
                if(e==svd_pre::invalid || e < -110 || step>=2048) {
                    for(int row=0;row<order_;++row) {
                        if(e==svd_pre::invalid) Duplicate(x[row*step],0.f,cols_);
                        else svd_pre::Scale(x[row*step],cols_,e);
                    }
                } else {
                    const UnaryRepeatParams rep{1,1,uint8_t(step/8),uint8_t(step/8)};
                    Muls(x,x,svd_pre::Pow2(-e),uint64_t(cols_),uint8_t(order_),rep);
                }
            }
        }
        for(int i=width_;i<padded;++i) p_.SetValue(i,0.f);
        PipeBarrier<PIPE_ALL>(); // publish lane exponents, release scaled B.
        DataCopy(exponents,p_,padded);
        PipeBarrier<PIPE_ALL>(); // MTE3 consumes p_ before angle/QR reuse.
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
        const int expSize = (width_ + 7) / 8 * 8;
        for (int panel = worker; panel < panels; panel += workers) {
            const int64_t offset = static_cast<int64_t>(panel) * 2 * plane_;
            const uint64_t start = GetSystemCycle();
            DataCopy(a_, in[offset], 2 * plane_);
            PipeBarrier<PIPE_ALL>(); // Load: private MTE2 input must precede Vector reads.
            const int64_t record=int64_t(panel)*(normSize+expSize);
            Prepare(norms[record+normSize],expSize);
            const uint64_t loaded = GetSystemCycle();
            int rotations = 0, sweeps = 0;
            const bool compact = plane_ > kPlane;
            if (flags & 4) SquareQr(a_, b_, p_, order_, width_, length_, s2v_, compact);
            auto src = a_, dst = b_;
            const int n = pitch_;
            // At k=1 the other row is entirely padding. No Jacobi pair
            // exists, but the normal output and status stores still run.
            const int limit = (flags & 8) ? 0 : maxSweeps;
            if (limit) ResetAngles(n);
            int sparseTries = (order_ == 32 || order_ == 24) ? 2 : 0;
            for (; sweeps < limit;) {
                Duplicate(p_[Activity * n], 0.0f, n);
                if (order_ == 32 && length_ == 64 && width_ == 4) {
                    DenseSweep<32, 4, 64>(src, dst, tol);
                } else if (order_ == 32 && length_ == 64 && width_ == 3) {
                    DenseSweep<32, 3, 64>(src, dst, tol);
                } else if (order_ == 32 && length_ == 64 && width_ == 2) {
                    DenseSweep<32, 2, 64>(src, dst, tol);
                } else if (order_ == 32 && length_ == 64 && width_ == 1) {
                    DenseSweep<32, 1, 64>(src, dst, tol);
                } else if (order_ == 24 && length_ == 48 && width_ == 8) {
                    DenseSweep<24, 8, 48>(src, dst, tol);
                } else if (order_ == 24 && length_ == 48 && width_ == 7) {
                    DenseSweep<24, 7, 48>(src, dst, tol);
                } else if (order_ == 24 && length_ == 48 && width_ == 4) {
                    DenseSweep<24, 4, 48>(src, dst, tol);
                } else if (order_ == 24 && length_ == 48 && width_ == 2) {
                    DenseSweep<24, 2, 48>(src, dst, tol);
                } else if (order_ == 24 && length_ == 24 && width_ == 10) {
                    DenseSweep<24, 10, 24>(src, dst, tol);
                } else if (order_ == 24 && length_ == 24 && width_ == 9) {
                    DenseSweep<24, 9, 24>(src, dst, tol);
                } else if (order_ == 24 && length_ == 24 && width_ == 8) {
                    DenseSweep<24, 8, 24>(src, dst, tol);
                } else if (order_ == 24 && length_ == 24 && width_ == 7) {
                    DenseSweep<24, 7, 24>(src, dst, tol);
                } else {
                    DenseSweep<0, 0, 0>(src, dst, tol);
                }
                auto activity = p_[Activity * n];
                if (n == 128) Add(activity, activity, activity[64], 64);
                WholeReduceSum(dst, activity, n > 64 ? 64 : n, 1, 1, 1, 8);
                SetFlag<HardEvent::V_S>(v2s_);
                WaitFlag<HardEvent::V_S>(v2s_); // Sweep: Scalar reads the final activity sum.
                rotations = static_cast<int>(dst.GetValue(0));
                ++sweeps;
                if (!rotations) break;
                // Re-enter sparse polish up to twice on 24x24 and 32x32, leaving
                // room for a fallback dense sweep.
                const int sparseThresh = (order_ == 32 ? 80 : 60) * width_;
                if (sparseTries > 0 && rotations <= sparseThresh && maxSweeps - sweeps >= 6) {
                    --sparseTries;
                    const bool doneSparse = (order_ == 32)
                        ? SparsePanel<32>(src, dst, p_, chunks_, width_, length_, tol, sweeps, maxSweeps, v2s_, s2v_)
                        : SparsePanel<24>(src, dst, p_, chunks_, width_, length_, tol, sweeps, maxSweeps, v2s_, s2v_);
                    if (doneSparse) {
                        rotations = 0;
                        break;
                    }
                    ResetAngles(n);
                }
            }
            const uint64_t solved = GetSystemCycle();
            products_ = dst;
            Finish(src, normalize, normSize);
            PipeBarrier<PIPE_ALL>(); // Normalize: release norms and rows to MTE3.
            const uint64_t ready = GetSystemCycle();
            DataCopy(norms[record], p_, normSize);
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
    enum Field { One = 12, Activity, Cos, Sr, Si, NegSr, NegSi, Target, MinusOne = 22 };

    __aicore__ inline void ResetAngles(int n)
    {
        Duplicate(p_, 0.0f, 4 * n);
        Duplicate(p_[One * n], 1.0f, n);
        Duplicate(p_[Target * n], 0x1p60f, n);
        Duplicate(p_[MinusOne * n], -1.0f, n);
    }

    // Fixed strides on the busiest full-output panels let CCEC issue the
    // same repeat parameters throughout a sweep. Other shapes use runtime strides.
    template<int Order, int Width, int Length>
    __aicore__ inline void DenseSweep(Vec& src, Vec& dst, float tol)
    {
        if constexpr (Order != 0) {
            order_ = cols_ = Order;
            length_ = Length;
            width_ = Width;
            slots_ = (Order / 2) * Width;
            pitch_ = slots_ <= 16 ? 16 : slots_ <= 32 ? 32 : slots_ <= 64 ? 64 : 128;
            plane_ = Order * Width * Length;
            reuse_ = true;
        }
        const bool compact = plane_ > kPlane;
        for (int round = 0; round < order_ - 1; ++round) {
            products_ = dst;
            Gram(src, !reuse_ || round == 0);
            // The next sweep measures both diagonals again. As in the real
            // panel solver, skip the final recurrence and ring Gather.
            Angles(tol, reuse_ && round + 2 < order_);
            if (compact) {
                RotateCompact(src, dst);
            } else {
                Rotate(src, dst);
                auto tmp = src;
                src = dst;
                dst = tmp;
            }
        }
    }

    __aicore__ inline void Norms(Vec src, Vec result, int rows)
    {
        const uint8_t step = length_ / 8, compact = cols_ / 8;
        auto im = src[plane_];
        const BinaryRepeatParams rep{1, 1, 1, compact, step, step};
        Mul(products_, src, src, uint64_t(cols_), rows, rep);
        MulAddDst(products_, im, im, uint64_t(cols_), rows, rep);
        WholeReduceSum(result, products_, cols_, rows, 1, 1, compact);
    }

    __aicore__ inline void DotSum(Vec result)
    {
        if (cols_ == 32 && slots_ >= 32 && (slots_ % 16) == 0) {
            auto chunks = p_[4 * pitch_], pairs = chunks[4 * pitch_];
            BlockReduceSum(chunks, products_, slots_ / 2, 64, 1, 1, 8);
            PairReduceSum(pairs, chunks, slots_ / 16, 64, 1, 1, 8);
            PairReduceSum(result, pairs, (slots_ + 31) / 32, 64, 1, 1, 8);
            if (slots_ % 32) Duplicate(result[slots_], 0.0f, 16);
        } else if (cols_ == 16 && slots_ % 32 == 0) {
            auto sums = p_[4 * pitch_];
            BlockReduceSum(sums, products_, slots_ / 4, 64, 1, 1, 8);
            PairReduceSum(result, sums, slots_ / 32, 64, 1, 1, 8);
        } else if (cols_ == 8 && slots_ % 8 == 0) {
            BlockReduceSum(result, products_, slots_ / 8, 64, 1, 1, 8);
        } else if (cols_ == 24 && reuse_) {
            const int step = (slots_ + 7) / 8 * 8;
            auto sums = p_[4 * pitch_], parts = p_[7 * pitch_];
            BlockReduceSum(sums, products_, (slots_ * 3 + 7) / 8, 64, 1, 1, 8);
            Gather(parts, sums, chunks_, 0, 3 * step);
            Add(result, parts, parts[step], slots_);
            Add(result, result, parts[2 * step], slots_);
        } else {
            WholeReduceSum(result, products_, cols_, slots_, 1, 1, cols_ / 8);
        }
    }

    __aicore__ inline void Gram(Vec src, bool refresh)
    {
        const uint8_t step = length_ / 8, compact = cols_ / 8;
        const BinaryRepeatParams rep{1, 1, 1, compact, step, step};
        auto xr = src, yr = src[slots_ * length_];
        auto xi = xr[plane_], yi = yr[plane_];
        const int n = pitch_;
        if (refresh) {
            Norms(xr, p_, slots_);
            Norms(yr, p_[n], slots_);
        }
        // g = x y^H. Combine each pair of products before reduction.
        Mul(products_, xr, yr, uint64_t(cols_), slots_, rep);
        MulAddDst(products_, xi, yi, uint64_t(cols_), slots_, rep);
        DotSum(p_[2 * n]);
        auto tmp = products_[slots_ * cols_];
        Mul(products_, xi, yr, uint64_t(cols_), slots_, rep);
        Mul(tmp, xr, yi, uint64_t(cols_), slots_, rep);
        Sub(products_, products_, tmp, slots_ * cols_);
        DotSum(p_[3 * n]);
    }

    __aicore__ inline void Angles(float tol, bool updateNorms)
    {
        // delta=(b-a)/2, complex t=sign(delta)*g/(|delta|+hypot(delta,|g|)).
        // A single matrix scale cannot protect two small but correlated
        // rows. Rescale every pair before squaring. |scaled g| <= 2^60
        // by Cauchy-Schwarz, and the multiplier is bounded by 2^120.
        const int n = pitch_;
        const uint64_t mask = n > 64 ? 64 : n;
        const uint8_t repeats = n > 64 ? 2 : 1;
        const UnaryRepeatParams un{1, 1, 8, 8};
        const BinaryRepeatParams bin{1, 1, 1, 8, 8, 8};
        auto a = p_, b = p_[n], gr = p_[2*n], gi = p_[3*n];
        auto r = coeff_, i = p_[23*n];
        auto d = p_[4*n], den = p_[5*n], mag = p_[6*n], threshold = p_[7*n];
        auto h = p_[8*n], tmp = p_[9*n], factor = p_[10*n], scale = p_[11*n];
        auto sign = p_[20*n].ReinterpretCast<uint8_t>();
        auto active = p_[21*n].ReinterpretCast<uint8_t>();
        Max(scale, a, b, mask, repeats, bin);
        // A cached diagonal can lose accuracy by cancellation. Bound the
        // scaled dot components independently, even for rank-deficient pairs.
        Abs(tmp, gr, mask, repeats, un);
        Abs(h, gi, mask, repeats, un);
        Max(scale, scale, tmp, mask, repeats, bin);
        Max(scale, scale, h, mask, repeats, bin);
        Sub(d, b, a, mask, repeats, bin);
        Maxs(scale, scale, 0x1p-60f, mask, repeats, un);
        CompareScalar(sign, d, 0.0f, CMPMODE::GE, mask, repeats, un);
        Div(scale, p_[Target*n], scale, mask, repeats, bin);
        Muls(d, d, 0.5f, mask, repeats, un);
        Select(factor, sign, p_[One*n], p_[MinusOne*n], SELMODE::VSEL_TENSOR_TENSOR_MODE,
               mask, repeats, bin);
        Mul(r, gr, scale, mask, repeats, bin);
        Mul(i, gi, scale, mask, repeats, bin);
        Mul(d, d, scale, mask, repeats, bin);
        // Compare |scale*g|² to tol²*(scale*a)*(scale*b). The same
        // positive scale bounds both diagonal entries by 2^60, so even
        // their product fits in FP32. Never form the unscaled a*b.
        // A cancelled row can have a zero squared norm and a nonzero dot.
        // Bound the test denominator, keeping the actual norms for output.
        Maxs(tmp, a, kMinPivotNorm * kMinPivotNorm, mask, repeats, un);
        Maxs(threshold, b, kMinPivotNorm * kMinPivotNorm, mask, repeats, un);
        Mul(tmp, tmp, scale, mask, repeats, bin);
        Mul(threshold, threshold, scale, mask, repeats, bin);
        Mul(mag, r, r, mask, repeats, bin);
        Mul(h, d, d, mask, repeats, bin);
        Abs(den, d, mask, repeats, un);
        Mul(threshold, threshold, tmp, mask, repeats, bin);
        MulAddDst(mag, i, i, mask, repeats, bin);
        Muls(threshold, threshold, tol * tol, mask, repeats, un);
        Add(h, h, mag, mask, repeats, bin);
        Compare(active, mag, threshold, CMPMODE::GT, mask, repeats, bin);
        Sqrt(h, h, mask, repeats, un);
        Select(factor, active, factor, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, mask, repeats, bin);
        Add(den, den, h, mask, repeats, bin);
        Abs(tmp, factor, mask, repeats, un);
        Maxs(den, den, 1e-30f, mask, repeats, un);
        Add(p_[Activity*n], p_[Activity*n], tmp, mask, repeats, bin);
        Div(factor, factor, den, mask, repeats, bin);
        Mul(r, r, factor, mask, repeats, bin);
        Mul(i, i, factor, mask, repeats, bin);
        Mul(h, r, r, mask, repeats, bin);
        MulAddDst(h, i, i, mask, repeats, bin);
        Adds(h, h, 1.0f, mask, repeats, un);
        Sqrt(h, h, mask, repeats, un);
        if (updateNorms) {
            // Diagonal of J G J^H. Each sweep starts with measured norms,
            // so an idle sweep always tests the current, unmodified rows.
            auto next = p_[4*n], shift = p_[6*n];
            Mul(shift, r, gr, mask, repeats, bin);
            MulAddDst(shift, i, gi, mask, repeats, bin);
            Sub(next, a, shift, mask, repeats, bin);
            Add(next[n], b, shift, mask, repeats, bin);
            Maxs(next, next, 0.0f, 2*n);
            Gather(p_, next, map_, 0, 2*n);
        }
        Div(p_[Cos*n], p_[One*n], h, mask, repeats, bin);
        Mul(p_[Sr*n], p_[Cos*n], r, mask, repeats, bin);
        Mul(p_[Si*n], p_[Cos*n], i, mask, repeats, bin);
        Muls(p_[NegSr*n], p_[Sr*n], -1.0f, mask, repeats, un);
        Muls(p_[NegSi*n], p_[Si*n], -1.0f, mask, repeats, un);
        Brcb(coeff_, p_[Cos*n], 5 * n / 8, {1, 8});
    }

    // Apply x'=c*x-s*y or y'=c*y+conj(s)*x directly at its next ring
    // position. Exactly the same rotation updates the appended rows of H.
    template<bool First, int Term>
    __aicore__ inline void Segment(Vec src, Vec dst, int from, int to, int count)
    {
        const int side = First ? 0 : slots_, other = slots_ - side;
        auto x = src[(side + from) * length_], y = src[(other + from) * length_];
        auto o = dst[to * length_];
        auto c = coeff_[from * 8];
        auto sr = c[(First ? 3 : 1) * 8 * pitch_];
        auto si = c[2 * 8 * pitch_], negSi = c[4 * 8 * pitch_];
        const uint8_t step = length_ / 8;
        const BinaryRepeatParams rep{1, 1, 0, step, step, 1};
        const uint64_t mask = length_;
        if constexpr (Term == 0) {
            Mul(o, x, c, mask, count, rep);
            Mul(o[plane_], x[plane_], c, mask, count, rep);
        } else if constexpr (Term == 1) {
            MulAddDst(o, y, sr, mask, count, rep);
            MulAddDst(o[plane_], y[plane_], sr, mask, count, rep);
        } else {
            MulAddDst(o, y[plane_], si, mask, count, rep);
            MulAddDst(o[plane_], y, negSi, mask, count, rep);
        }
    }

    // Full 32x32, 5 or 6 lanes. Keep x' in the spare plane, update y
    // in place, then shift y via the released x slots. No overlapping Copy.
    __aicore__ inline void RotateCompact(Vec src, Vec dst)
    {
        const int w = width_, last = slots_ - w;
        const int size = slots_ * 64;
        const BinaryRepeatParams rep{1, 1, 0, 8, 8, 1};
        auto xr = src, yr = src[size], xi = src[plane_], yi = xi[size];
        auto ur = dst, ui = dst[size];
        auto c = coeff_, sr = c[1024], si = c[2048], negR = c[3072], negI = c[4096];
        Mul(ur, xr, c, 64, slots_, rep);
        Mul(ui, xi, c, 64, slots_, rep);
        MulAddDst(ur, yr, negR, 64, slots_, rep);
        MulAddDst(ui, yi, negR, 64, slots_, rep);
        MulAddDst(ur, yi, si, 64, slots_, rep);
        MulAddDst(ui, yr, negI, 64, slots_, rep);
        Mul(yr, yr, c, 64, slots_, rep);
        Mul(yi, yi, c, 64, slots_, rep);
        MulAddDst(yr, xr, sr, 64, slots_, rep);
        MulAddDst(yi, xi, sr, 64, slots_, rep);
        MulAddDst(yr, xi, si, 64, slots_, rep);
        MulAddDst(yi, xr, negI, 64, slots_, rep);
        for (int j = 0; j < 2; ++j) {
            auto x = src[j * plane_], y = x[size], u = dst[j * size];
            Copy(x, y, 64, slots_, {1, 1, 8, 8});
            Copy(y[64 * w], x, 64, last, {1, 1, 8, 8});
            Copy(y, u[64 * w], 64, w, {1, 1, 8, 8});
            Copy(x, u, 64, w, {1, 1, 8, 8});
            Copy(x[64 * w], u[128 * w], 64, last - w, {1, 1, 8, 8});
        }
    }

    __aicore__ inline void Rotate(Vec src, Vec dst)
    {
        RotateTerm<0>(src, dst);
        RotateTerm<1>(src, dst);
        RotateTerm<2>(src, dst);
    }

    template<int Term>
    __aicore__ inline void RotateTerm(Vec src, Vec dst)
    {
        const int w = width_, last = slots_ - w;
        Segment<true, Term>(src, dst, 0, 0, w);
        if (last == 0) {
            Segment<false, Term>(src, dst, 0, slots_, w);
            return;
        }
        Segment<false, Term>(src, dst, last, last, w);
        Segment<false, Term>(src, dst, 0, slots_ + w, last);
        Segment<true, Term>(src, dst, w, slots_, w);
        if (last > w) Segment<true, Term>(src, dst, 2 * w, w, last - w);
    }

    __aicore__ inline void Finish(Vec src, bool normalize, int normSize)
    {
        Duplicate(p_, 0.0f, normSize);
        // A repeat count is uint8_t. A full panel can have 256 rows.
        if (slots_ < 128) {
            Norms(src, p_, 2 * slots_);
        } else {
            Norms(src, p_, slots_);
            Norms(src[slots_ * length_], p_[slots_], slots_);
        }
        Sqrt(p_, p_, normSize);
        if (!normalize) return;
        auto inv = p_[2 * kPitch], ones = p_[4 * kPitch];
        Duplicate(ones, 1.0f, normSize);
        Maxs(inv, p_, 1e-30f, normSize);
        Div(inv, ones, inv, normSize);
        Brcb(coeff_, inv, normSize / 8, {1, 8});
        const uint8_t step = length_ / 8;
        const BinaryRepeatParams rep{1, 1, 0, step, step, 1};
        for (int side = 0; side < 2; ++side) {
            auto row = src[side * slots_ * length_], scale = coeff_[side * slots_ * 8];
            Mul(row, row, scale, uint64_t(cols_), slots_, rep);
            Mul(row[plane_], row[plane_], scale, uint64_t(cols_), slots_, rep);
        }
    }

    TBuf<TPosition::VECCALC> buffer_;
    Vec a_, b_, products_, p_, coeff_;
    LocalTensor<uint64_t> trace_;
    int order_, cols_, length_, width_, slots_, plane_, pitch_;
    LocalTensor<uint32_t> map_, chunks_;
    bool reuse_;
    TEventID v2s_, s2v_;
};
} // namespace bcj

extern "C" __global__ __aicore__ void batched_cgesvdj(GM_ADDR input, GM_ADDR sigma,
    GM_ADDR output, GM_ADDR trace, int32_t panels, int32_t workers, int32_t order,
    int32_t columns, int32_t length, int32_t width, int32_t maxSweeps, float tol, int32_t flags,
    int32_t tailPanels, int32_t tailWidth, int32_t passes)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    bcj::Jacobi solver;
    solver.Init(pipe);
    const int64_t base = int64_t(panels) * 2 * width * order * length * sizeof(float);
    const int64_t values = int64_t(panels) * (((order * width + 7) / 8 + (width + 7) / 8) * 8) * sizeof(float);
    const int64_t records = int64_t(panels) * bcj::TraceWords * sizeof(uint64_t);
    const int64_t clocks = records + int64_t(tailPanels) * bcj::TraceWords * sizeof(uint64_t);
    int current = 0;
    for (int rep = 0; rep < passes; ++rep) {
        const uint64_t start = AscendC::GetSystemCycle();
        for (int part = 0; part <= int(tailPanels != 0); ++part) {
            if (part && int(AscendC::GetBlockIdx()) >= tailPanels) continue;
            const int w = part ? tailWidth : width;
            if (current != w) {
                solver.Configure(order, columns, length, w);
                current = w;
            }
            const int64_t offset = part ? base : 0;
            solver.Run(input + offset, sigma + (part ? values : 0),
                       (flags & 1) ? output + offset : nullptr, trace + (part ? records : 0),
                       part ? tailPanels : panels, workers, maxSweeps, tol, flags);
        }
        if (passes > 1) svd_replay::Record(trace + clocks, rep, workers, start);
    }
}
