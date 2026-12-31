#pragma once
#include "kernel_operator.h"
#include "rotation_prepare.hpp"
#include "round_activity_policy.hpp"
#include "rotation_prepare_plan.hpp"
#include "rotation_angles.hpp"
#include "half_balance.hpp"
#include "block_rotation128.hpp"
#include "sparse_gram_refinement.hpp"

namespace blocked_jacobi {
using namespace AscendC;
class SparseGramRefinement;

// Small symmetric eigensolve: R G R^T = diagonal. Only Cube applies R to X.
// A circle schedule batches d/2 disjoint pivots per round. The schedule is
// conjugated into [P rows, Q rows], so all row arithmetic is contiguous.
class BlockRotationSmall {
public:
    __aicore__ inline void Init(TPipe* pipe, int32_t d)
    {
        // Compact matrices + batched workspaces + immutable Gather maps.
        // The first 128 KiB is also Pack/pre/postprocessing scratch. C220
        // reserves 8 KiB of its 192 KiB UB for APIs: at most 184 KiB is ours.
        pipe->InitBuffer(buf_, (d == 64 ? 184 : 180) * 1024);
        auto memory = buf_.Get<float>();
        g_ = memory; r_ = memory[4096]; trans_ = memory[8192]; rNext_ = memory[12288];
        tmp_ = memory[16384];
        tmp2_ = memory[d == 64 ? 20480 : 18432];
        cos_ = memory[d == 64 ? 24576 : 20480];
        sin_ = memory[d == 64 ? 28672 : 22528];
        broadcast_ = memory[24576];
        params_ = memory[d == 64 ? 32768 : 28672];
        auto indices = memory.ReinterpretCast<uint32_t>();
        // Between the last parameter mask and the full-pair gather tables.
        // The two cross-only planes end at 38016 (d=64) or 34944 (d=32).
        crossIdx_ = indices[33920];
        shiftIdx_ = indices[33920+d*d/2];
        permuteIdx_ = indices[d == 64 ? 38080 : 36864];
        nextRowIdx_ = indices[d == 64 ? 42176 : 40960];
        aIdx_ = indices[d == 64 ? 46272 : 45056];
        bIdx_ = indices[d == 64 ? 46336 : 45120];
        cIdx_ = indices[d == 64 ? 46400 : 45184];
        identityMask_ = memory[d == 64 ? 46464 : 45248].ReinterpretCast<uint8_t>();
        // FP16 pivot byte offsets live permanently above identityMask_.
        aIdxH_ = indices[d == 64 ? 46592 : 45312];
        bIdxH_ = indices[d == 64 ? 46656 : 45376];
        cIdxH_ = indices[d == 64 ? 46720 : 45440];
        activeMask_ = params_[1088].ReinterpretCast<uint8_t>();
        signMask_ = params_[1120].ReinterpretCast<uint8_t>();
        fullReady_ = false; crossReady_ = false; identityMaskPrepared_ = false;
        m2v_ = pipe->FetchEventID(HardEvent::MTE2_V);
        v2m2_ = pipe->FetchEventID(HardEvent::V_MTE2);
        v2s_ = pipe->FetchEventID(HardEvent::V_S);
        s2v_ = pipe->FetchEventID(HardEvent::S_V);
        v2m3_ = pipe->FetchEventID(HardEvent::V_MTE3);
        s2m3_ = pipe->FetchEventID(HardEvent::S_MTE3);
        m3v_ = pipe->FetchEventID(HardEvent::MTE3_V);
    }

    __aicore__ inline LocalTensor<float> Scratch() { return g_; }

    template<typename ROT_T>
    __aicore__ inline bool Run(GlobalTensor<float> gram, GlobalTensor<ROT_T> rotations,
                               GlobalTensor<float> flags, int32_t job, int32_t d,
                               int32_t sweeps, float tol, bool crossOnly, bool requireIdentity = true,
                               int32_t rotationSlot = 0, int32_t rotationSlots = 1,
                               SparseGramRefinement* refinement = nullptr,int blockA = 0,int blockB = 0,
                               HalfBalance balance = {0.0f,0.0f}, int diagonalPlane = 0)
    {
        if constexpr (sizeof(ROT_T) == sizeof(half)) {
            return RunHalf(gram, rotations, flags, job, d, sweeps, tol, crossOnly,
                           requireIdentity, rotationSlot, rotationSlots);
        } else {
            if (!(crossOnly ? crossReady_ : fullReady_)) Prepare(d, crossOnly, false);
            SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
            LoadPairGram(g_,gram,job,d,diagonalPlane,blockA,blockB);
            SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_);
            if (balance.Enabled()) balance.RestoreGram(g_, d);
            bool skip = crossOnly && !CrossActive(d, tol, refinement);
#ifdef __DAV_C220_VEC__
            if (!crossOnly && refinement)
                skip = !refinement->DiagonalActive(job,blockA,blockB,tol,g_,aIdx_,bIdx_);
            if (!skip && crossOnly && refinement && crossCount_<=kGramCandidateLimit &&
                refinement->RunLoaded(job,blockA,blockB,g_,tmp_,r_,rNext_.ReinterpretCast<uint8_t>())) {
                SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
                skip = !CrossActive(d,tol);
            }
#endif
            if (skip && !requireIdentity) return false;
            if (SVD_REUSE_GRAM_DIAGONAL && diagonalPlane && !skip) MirrorPairGram(g_,r_,tmp_,d);
            Duplicate(r_, 1.0f, d * d);
            Select(r_, identityMask_, r_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, d * d);
            bool initialActive = false;
            const int32_t pairs = d / 2;
            for (int32_t sweep = 0; sweep < sweeps && !skip; ++sweep) {
                Duplicate(params_[960], 0.0f, pairs);
#if SVD_SKIP_EMPTY_CROSS_RUNS
                // Only across blocks, where the bottom rows form a cycle.
                bool sparse = crossOnly && sweeps==1 && crossCount_<=4;
#endif
                for (int32_t round = 0; round < (crossOnly ? d / 2 : d - 1); ++round) {
#if SVD_SKIP_EMPTY_CROSS_RUNS
                    if (sparse && pairs-round>=3) {
                        // An active pivot can create new correlations. Never
                        // reuse its incoming mask to decide on later pivots.
                        if (round) CrossActive(d,tol,nullptr,true);
                        sparse=crossCount_<=4;
                        if (sparse) {
                            const int delta=FirstActive(pairs,pairs-round);
                            if (delta) {
                                ShiftRows(r_,d,delta);
                                round+=delta;
                                if (round==pairs) break;
                                ShiftGram(d,delta);
                            }
                        }
                    }
#endif
                    const bool checkActive = CheckRoundActivity(crossOnly, sweep, crossCount_, d / 2);
                    if (Angles(d, tol, checkActive)) {
                        if (crossOnly) {
                            RotateCrossRows(r_, d);
                            if (round + 1 < pairs || sweep + 1 < sweeps) {
                                RotateCrossRows(g_, d);
                                RotateColumns(g_, d, true);
                            }
                            continue;
                        }
                        // G is dead on the last local pivot. Otherwise apply
                        // right rotations directly and permute both axes once.
                        if (round + 1 < d - 1 || sweep + 1 < sweeps) {
                            RotateRows(trans_, g_, d);
                            RotateColumns(trans_, d, false);
                        }
                        RotateRows(rNext_, r_, d);
                        Gather(r_, rNext_, nextRowIdx_, 0, d * d);
                    } else {
                        if (crossOnly) {
                            PermuteCrossRows(r_, d);
                            if (round + 1 == pairs && sweep + 1 == sweeps) continue;
                            PermuteCrossRows(g_, d);
                            Gather(tmp_, g_, crossIdx_, 0, d*d/2);
                            Copy(g_[d/2], tmp_, static_cast<uint64_t>(d/2), d,
                                 {1,1,static_cast<uint8_t>(d/8),static_cast<uint8_t>(d/16)});
                            continue;
                        }
                        if (round + 1 < d - 1 || sweep + 1 < sweeps) {
                            Gather(trans_, g_, permuteIdx_, 0, d*d);
                            CopyRotationBuffer(g_, trans_, d*d);
                        }
                        Gather(rNext_, r_, nextRowIdx_, 0, d * d);
                        CopyRotationBuffer(r_, rNext_, d * d);
                    }
                }
                WholeReduceMax(params_[1024], params_[960], pairs, 1, 1, 1, 8,
                               ReduceOrder::ORDER_ONLY_VALUE);
                VectorToScalar();
                const bool active = params_.GetValue(1024) > 0.0f;
                if (sweep == 0) initialActive = active;
                if (!active) break;
            }
            Mul(trans_, r_, r_, d * d);
            WholeReduceSum(params_, trans_, d, d, 1, 1, d / 8);
            Muls(params_, params_, -0.5f, d);
            Adds(params_, params_, 1.5f, d);
            BroadcastRows(g_, params_, d, d);
            Mul(r_, r_, g_, d * d);
            Duplicate(params_[1024], initialActive ? 1.0f : 0.0f, 8);
            const int64_t rotationOffset = (static_cast<int64_t>(job) * rotationSlots + rotationSlot) * d * d;
            if (balance.Enabled()) balance.Pack(g_, r_, d);
            SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
            DataCopy(rotations[rotationOffset], balance.Enabled() ? g_ : r_, d * d);
            DataCopy(flags[static_cast<int64_t>(job) * 8], params_[1024], 8);
            SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_);
            return initialActive;
        }
    }

private:
    __aicore__ inline bool DisjointCrossRotations(GlobalTensor<float> rotations,
        GlobalTensor<float> flags, int32_t job, int32_t d, float tol,
        int32_t rotationSlot, int32_t rotationSlots, HalfBalance balance)
    {
        const int32_t n = d / 2;
        int8_t rows[16], cols[16];
        uint64_t usedCols = 0;
        int count = 0;
        auto mask32 = rNext_.ReinterpretCast<uint32_t>();
        auto mask16 = rNext_.ReinterpretCast<uint16_t>();
        for (int i = 0; i < n; ++i) {
            const uint64_t bits = n == 32 ? static_cast<uint64_t>(mask32.GetValue(i))
                                          : static_cast<uint64_t>(mask16.GetValue(i));
            if (!bits) continue;
            if ((bits & (bits - 1)) || (usedCols & bits) || count == 16) {
                SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
                return false;
            }
            usedCols |= bits;
            rows[count] = static_cast<int8_t>(i);
            cols[count] = static_cast<int8_t>(63 - ScalarCountLeadingZero(bits));
            ++count;
        }
        if (!count) {
            SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
            return false;
        }
        SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
        Duplicate(r_, 1.0f, d * d);
        Select(r_, identityMask_, r_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, d * d);
        Duplicate(params_[1024], 1.0f, 8);
        VectorToScalar();
        bool anyActive = false;
        for (int k = 0; k < count; ++k) {
            const int i = rows[k], j = n + cols[k];
            const float a = g_.GetValue(i * d + i);
            const float b = g_.GetValue(j * d + j);
            const float c = g_.GetValue(i * d + j);
            const float aa = a < 0.0f ? -a : a;
            const float bb = b < 0.0f ? -b : b;
            const float da = aa < kBlockGramFloor ? kBlockGramFloor : aa;
            const float db = bb < kBlockGramFloor ? kBlockGramFloor : bb;
            const float ac = c < 0.0f ? -c : c;
            if (!(ac > tol * sqrt(da * db) + 1e-30f)) continue;
            const float delta = 0.5f * (b - a);
            const float ad = delta < 0.0f ? -delta : delta;
            float scale = ad > ac ? ad : ac;
            if (scale < 1e-30f) scale = 1e-30f;
            const float ratio = (ad < ac ? ad : ac) / scale;
            const float u = scale * sqrt(1.0f + ratio * ratio);
            const float denom = ad + u > 1e-30f ? ad + u : 1e-30f;
            float t = c / denom;
            if (delta < 0.0f) t = -t;
            float cs = 1.0f / sqrt(1.0f + t * t);
            float sn = cs * t;
            const float fix = 1.5f - 0.5f * (cs * cs + sn * sn);
            cs *= fix; sn *= fix;
            r_.SetValue(i * d + i, cs);
            r_.SetValue(i * d + j, -sn);
            r_.SetValue(j * d + i, sn);
            r_.SetValue(j * d + j, cs);
            anyActive = true;
        }
        if (!anyActive) {
            SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
            return false;
        }
        const int64_t rotationOffset = (static_cast<int64_t>(job) * rotationSlots + rotationSlot) * d * d;
        if (balance.Enabled()) {
            SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
            balance.Pack(g_, r_, d);
            SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
        } else {
            SetFlag<HardEvent::S_MTE3>(s2m3_); WaitFlag<HardEvent::S_MTE3>(s2m3_);
            SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
        }
        DataCopy(rotations[rotationOffset], balance.Enabled() ? g_ : r_, d * d);
        DataCopy(flags[static_cast<int64_t>(job) * 8], params_[1024], 8);
        SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_);
        return true;
    }

    __aicore__ inline bool RunHalf(GlobalTensor<float> gram, GlobalTensor<half> rotations,
                                   GlobalTensor<float> flags, int32_t job, int32_t d,
                                   int32_t sweeps, float tol, bool crossOnly, bool requireIdentity,
                                   int32_t rotationSlot, int32_t rotationSlots)
    {
        if (!identityMaskPrepared_) Prepare(d, false, true);
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        DataCopy(g_, gram[static_cast<int64_t>(job) * d * d], d * d);
        SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_);
        const bool skip = crossOnly && !CrossActive(d, tol, nullptr);
        if (skip && !requireIdentity) return false;

        auto halfBuf  = g_.ReinterpretCast<half>();
        auto gh       = halfBuf[8192];   // [16 KiB, 24 KiB) - disjoint from FP32 g_ [0, 16 KiB)
        auto rh       = halfBuf[12288];  // [24 KiB, 32 KiB)
        auto tmpH     = halfBuf[16384];  // [32 KiB, 40 KiB), contiguous d x d half scratch
        auto cosH     = halfBuf[20480];  // [40 KiB, 42 KiB)
        auto sinH     = halfBuf[21504];  // [42 KiB, 44 KiB)
        auto negSinH  = halfBuf[22528];  // [44 KiB, 46 KiB)
        auto cosNH    = halfBuf[23552];  // 64 halfs
        auto sinNH    = halfBuf[23616];  // 64 halfs
        auto negSinNH = halfBuf[23680];  // 64 halfs
        auto pivH     = halfBuf[23744];  // 192 halfs (ends at 47,872 B < 114,688 B params_)

        const int32_t pairs = d / 2;
        const int32_t dd = d * d;
        const int32_t halfElems = dd / 2;
        if (!skip) {
            Gather(params_, g_, aIdx_, 0, pairs);
            Gather(params_[pairs], g_, bIdx_, 0, pairs);
            Abs(params_[192], params_, d);
            ReduceMax(params_[320], params_[192], tmp_, d, false);
            VectorToScalar();
            const float gScale = params_.GetValue(320);
            if (gScale > 1e-30f) {
                const float invScale = 2048.0f / gScale;
                Muls(g_, g_, invScale, dd);
            }
            Cast(gh, g_, RoundMode::CAST_RINT, dd);
        }
        Duplicate(rh, static_cast<half>(1.0f), dd);
        Select(rh, identityMask_, rh, static_cast<half>(0.0f),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, dd);

        const int32_t permMode = crossOnly ? 1 : 2;
        bool initialActive = false;
        for (int32_t sweep = 0; sweep < sweeps && !skip; ++sweep) {
            Duplicate(params_[960], 0.0f, pairs);
            for (int32_t round = 0; round < (crossOnly ? pairs : d - 1); ++round) {
                const bool checkActive = CheckRoundActivity(crossOnly, sweep, crossCount_, pairs);
                if (AnglesHalf(gh, pivH, cosNH, sinNH, negSinNH, cosH, sinH, negSinH, d, tol, checkActive)) {
                    // Symmetric update G <- P R G R^T P^T = P R (P R G)^T via hardware 16x16 vnchwconv.
                    // No later angle uses G after the final pivot. R is still updated.
                    if (!crossOnly || round + 1 < pairs || sweep + 1 < sweeps) {
                        RotateHalfRowsToDst(tmpH, gh, cosH, sinH, negSinH, d);
                        TransposeHalfMatrix(gh, tmpH, d, permMode);
                        RotateHalfRowsToDst(tmpH, gh, cosH, sinH, negSinH, d);
                        PermuteHalfRowsToDst(gh, tmpH, d, crossOnly);
                    }
                    if (crossOnly) {
                        const int32_t shift = round & (pairs - 1);
                        const int32_t cnt0 = pairs - shift;
                        RotateHalfRowSegmentInPlace(rh, rh[(pairs + shift) * d],
                            cosH, sinH, negSinH, tmpH, tmpH[halfElems], d, cnt0);
                        if (shift > 0)
                            RotateHalfRowSegmentInPlace(rh[cnt0 * d], rh[pairs * d],
                                cosH[cnt0 * 16], sinH[cnt0 * 16], negSinH[cnt0 * 16],
                                tmpH, tmpH[halfElems], d, shift);
                    } else {
                        RotateHalfRowsToDst(tmpH, rh, cosH, sinH, negSinH, d);
                        PermuteHalfRowsToDst(rh, tmpH, d, false);
                    }
                } else {
                    if (crossOnly && round + 1 == pairs && sweep + 1 == sweeps) continue;
                    TransposeHalfMatrix(tmpH, gh, d, permMode);
                    TransposeHalfMatrix(gh, tmpH, d, permMode);
                    if (!crossOnly) {
                        CopyRotationBufferHalf(tmpH, rh, dd);
                        PermuteHalfRowsToDst(rh, tmpH, d, false);
                    }
                }
            }
            WholeReduceMax(params_[1024], params_[960], pairs, 1, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            VectorToScalar();
            const bool active = params_.GetValue(1024) > 0.0f;
            if (sweep == 0) initialActive = active;
            if (!active) break;
        }
        if (!skip) {
            Cast(g_, rh, RoundMode::CAST_NONE, dd);
            Mul(g_, g_, g_, dd);
            WholeReduceSum(params_, g_, d, d, 1, 1, d / 8);
            Muls(params_, params_, -0.5f, d);
            Adds(params_, params_, 1.5f, d);
            Cast(cosNH, params_, RoundMode::CAST_RINT, d);
            Brcb(cosH, cosNH, d / 8, {1, 8});
            Mul(rh, rh, cosH, static_cast<uint64_t>(d), static_cast<uint8_t>(d),
                {1, 1, 0, static_cast<uint8_t>(d / 16), static_cast<uint8_t>(d / 16), 1});
        }
        Duplicate(params_[1024], initialActive ? 1.0f : 0.0f, 8);
        const int64_t rotationOffset = (static_cast<int64_t>(job) * rotationSlots + rotationSlot) * dd;
        SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
        DataCopy(rotations[rotationOffset], rh, dd);
        DataCopy(flags[static_cast<int64_t>(job) * 8], params_[1024], 8);
        SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_);
        return initialActive;
    }

    __aicore__ inline bool AnglesHalf(LocalTensor<half> gh, LocalTensor<half> pivH,
                                      LocalTensor<half> cosNH, LocalTensor<half> sinNH,
                                      LocalTensor<half> negSinNH, LocalTensor<half> cosH,
                                      LocalTensor<half> sinH, LocalTensor<half> negSinH,
                                      int32_t d, float tol, bool checkActive)
    {
        const int32_t n = d / 2;
        Gather(pivH, gh, aIdxH_, 0, n);
        Gather(pivH[64], gh, bIdxH_, 0, n);
        Gather(pivH[128], gh, cIdxH_, 0, n);
        // One contiguous conversion, with only the first n lanes in each 64 used.
        Cast(params_, pivH, RoundMode::CAST_NONE, 192);
        RotationThreshold(params_, activeMask_, n, tol);
        if (checkActive) {
            WholeReduceMax(params_[1024], params_[896], n, 1, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            VectorToScalar();
            if (params_.GetValue(1024) == 0.0f) return false;
        }
        RotationCoefficients(params_, activeMask_, signMask_, n);
        Cast(cosNH, params_[704], RoundMode::CAST_RINT, n);
        Cast(sinNH, params_[768], RoundMode::CAST_RINT, n);
        Muls(negSinNH, sinNH, static_cast<half>(-1.0f), n);
        Brcb(cosH, cosNH, n / 8, {1, 8});
        Brcb(sinH, sinNH, n / 8, {1, 8});
        Brcb(negSinH, negSinNH, n / 8, {1, 8});
        return true;
    }

    __aicore__ inline bool CrossActive(int32_t d, float tol,SparseGramRefinement* refinement = nullptr,
                                      bool preserveRotation = false)
    {
        const int32_t n = d / 2;
        Gather(params_, g_, aIdx_, 0, n);
        Gather(params_[64], g_, bIdx_, 0, n);
        Abs(params_,params_,128);
        Maxs(params_,params_,kBlockGramFloor,128);
        BroadcastRows(cos_, params_, n, d);
        Mul(tmp_, params_[64], cos_, static_cast<uint64_t>(n), n,
            {1, 1, 1, static_cast<uint8_t>(n / 8), 0, static_cast<uint8_t>(d / 8)});
        Abs(tmp_, tmp_, n * n); Sqrt(tmp_, tmp_, n * n);
        Muls(tmp_, tmp_, tol, n * n); Adds(tmp_, tmp_, 1e-30f, n * n);
        auto absolute = preserveRotation ? trans_ : r_;
        Abs(absolute, g_[n], static_cast<uint64_t>(n), n,
            {1, 1, static_cast<uint8_t>(n / 8), static_cast<uint8_t>(d / 8)});
        auto residual = refinement || preserveRotation ? trans_ : r_;
        auto mask = rNext_.ReinterpretCast<uint8_t>();
        if (preserveRotation) {
            Compare(mask,absolute,tmp_,CMPMODE::GT,n*n);
        } else {
            Sub(residual, absolute, tmp_, n * n);
            CompareScalar(mask, residual, 0.0f, CMPMODE::GT, n*n);
        }
        Duplicate(residual, 1.0f, n*n);
        Select(residual, mask, residual, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, n*n);
        ReduceSum(params_[128], residual, tmp2_, n*n);
        VectorToScalar();
        crossCount_ = static_cast<int>(params_.GetValue(128));
        return crossCount_ > 0;
    }

    __aicore__ inline void Prepare(int32_t d, bool crossOnly, bool halfMode)
    {
        SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
        auto sequence = tmp_, next = tmp_[128];
        rotation_prepare::Templates(sequence, next, tmp2_, activeMask_, d, crossOnly);
        if (!identityMaskPrepared_)
            rotation_prepare::Pivots(aIdx_, bIdx_, cIdx_, sequence, tmp2_, d);
        const int32_t pairs = d / 2;
        if (halfMode) {
            Muls(tmp2_, sequence, static_cast<float>((d + 1) * 2), pairs);
            rotation_prepare::Indices(aIdxH_, tmp2_, pairs);
            Adds(tmp2_, tmp2_, static_cast<float>(pairs * (d + 1) * 2), pairs);
            rotation_prepare::Indices(bIdxH_, tmp2_, pairs);
            Adds(tmp2_, tmp2_, static_cast<float>(-pairs * d * 2), pairs);
            rotation_prepare::Indices(cIdxH_, tmp2_, pairs);
        }
        if (NeedsIdentityMaskPreparation(identityMaskPrepared_)) {
            rotation_prepare::Grids(r_, g_, sequence, tmp2_, d);
            Compare(identityMask_, g_, r_, CMPMODE::EQ, d * d);
            identityMaskPrepared_ = true;
        }
        // Half rows are permuted directly by TransposeHalfMatrix.
        if (halfMode) return;
        constexpr float elemBytes = 4.0f;
        if (crossOnly) {
            constexpr float crossStep = 8.0f;
            Muls(g_, next[d/2], elemBytes, d/2);
            for (int32_t count = d/2; count < d*d/2; count *= 2)
                Adds(g_[count], g_, static_cast<float>(count) * crossStep, count);
            rotation_prepare::Indices(crossIdx_, g_, d*d/2);
#if SVD_SKIP_EMPTY_CROSS_RUNS
            {
                // Duplicate each bottom half-row into a temporary row. A
                // single unaligned Gather window effects any cyclic shift.
                Muls(g_, sequence, 4.0f, d/2);
                for (int count=d/2; count<d*d/2; count*=2)
                    Adds(g_[count],g_,static_cast<float>(count)*8.0f,count);
                rotation_prepare::Indices(shiftIdx_,g_,d*d/2);
            }
#endif
            crossReady_ = true;
        } else {
            rotation_prepare::Grids(r_, g_, next, tmp2_, d);
            // permuteIdx[i,j] = (next[i]*d + next[j])*sizeof(element).
            Muls(r_, r_, static_cast<float>(d)*elemBytes, d*d);
            Muls(g_, g_, elemBytes, d*d);
            Add(trans_, g_, r_, d*d);
            rotation_prepare::Indices(permuteIdx_, trans_, d*d);
            rotation_prepare::Columns(g_, sequence, d);
            Muls(g_, g_, elemBytes, d * d);
            Add(trans_, r_, g_, d * d);
            rotation_prepare::Indices(nextRowIdx_, trans_, d * d);
            fullReady_ = true;
        }
    }

    __aicore__ inline bool Angles(int32_t d, float tol, bool checkActive)
    {
        const int32_t n = d / 2;
        Gather(params_, g_, aIdx_, 0, n);
        Gather(params_[64], g_, bIdx_, 0, n);
        Gather(params_[128], g_, cIdx_, 0, n);
        RotationThreshold(params_, activeMask_, n, tol);
        if (checkActive) {
            WholeReduceMax(params_[1024], params_[896], n, 1, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            VectorToScalar();
            if (params_.GetValue(1024) == 0.0f) return false;
        }
        RotationCoefficients(params_, activeMask_, signMask_, n);
        // One replicated block per row. Reuse the same d coefficients
        // for the two disjoint row panels and for right multiplication.
        Brcb(cos_, params_[704], d/16, {1, 8});
        Brcb(sin_, params_[768], d/16, {1, 8});
        CopyRotationBuffer(cos_[d*4], cos_, d*4);
        CopyRotationBuffer(sin_[d*4], sin_, d*4);
        // Fill unused second halves of cs and sn. D <= 64, so source
        // and destination lanes are disjoint in each 64-float record.
        Copy(params_[704+n], params_[704], static_cast<uint64_t>(n), 2, {1,1,8,8});
        return true;
    }
    __aicore__ inline void BroadcastRows(LocalTensor<float> dst, LocalTensor<float> src,
                                        int32_t rows, int32_t d)
    {
        Brcb(tmp_, src, rows / 8, {1, 8});
        if (d == 64) {
            Brcb(dst, tmp_, rows, {1, 8});
            return;
        }
        Brcb(broadcast_, tmp_, rows, {1, 8});
        Copy(dst, broadcast_, static_cast<uint64_t>(d), rows,
             {1, 1, static_cast<uint8_t>(d / 8), 8});
    }
    __aicore__ inline void RotateRows(LocalTensor<float> dst, LocalTensor<float> src, int32_t d)
    {
        const int half = d*d/2;
        const auto stride=static_cast<uint8_t>(d/8);
        const BinaryRepeatParams br{1,1,0,stride,stride,1};
        Mul(tmp_, src, cos_, static_cast<uint64_t>(d), d, br);
        Mul(tmp2_, src, sin_, static_cast<uint64_t>(d), d, br);
        Sub(dst, tmp_, tmp2_[half], uint64_t(64), half/64, {1,1,1,8,8,8});
        Add(dst[half], tmp_[half], tmp2_, uint64_t(64), half/64, {1,1,1,8,8,8});
    }
    __aicore__ inline void VectorToScalar()
    { SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_); }

    __aicore__ inline void RotateCrossRows(LocalTensor<float> matrix, int d)
    {
        const int half=d*d/2;
        const BinaryRepeatParams br{1,1,0,static_cast<uint8_t>(d/8),static_cast<uint8_t>(d/8),1};
        Mul(tmp_, matrix, cos_, static_cast<uint64_t>(d), d, br);
        Mul(tmp2_, matrix, sin_, static_cast<uint64_t>(d), d, br);
        Sub(matrix, tmp_, tmp2_[half], half);
        Add(matrix[half], tmp_[half+d], tmp2_[d], half-d);
        Add(matrix[d*d-d], tmp_[half], tmp2_, d);
    }
    __aicore__ inline void RotateColumns(LocalTensor<float> src, int d, bool crossOnly)
    {
        const auto stride=static_cast<uint8_t>(d/8);
        const uint64_t n=d/2;
        const BinaryRepeatParams col{1,1,1,stride,stride,0};
        const BinaryRepeatParams mat{1,1,1,stride,stride,stride};
        // Multiply both halves in the same repeat, broadcasting cs and sn.
        Mul(tmp_, src, params_[704], static_cast<uint64_t>(d), d, col);
        Mul(tmp2_, src, params_[768], static_cast<uint64_t>(d), d, col);
        Sub(crossOnly ? g_ : tmp_, tmp_, tmp2_[d/2], n, d, mat);
        Add(tmp_[d/2], tmp_[d/2], tmp2_, n, d, mat);
        if (crossOnly) {
            Gather(tmp2_, tmp_, crossIdx_, 0, d*d/2);
            Copy(g_[d/2], tmp2_, n, d, {1,1,stride,static_cast<uint8_t>(d/16)});
        } else {
            Gather(g_, tmp_, permuteIdx_, 0, d*d);
        }
    }
#if SVD_SKIP_EMPTY_CROSS_RUNS
    __aicore__ inline int FirstActive(int n,int remaining) {
        // CrossActive has completed V_S. Its compact comparison bitmap lives
        // in the otherwise idle dense-sweep destination until the next test.
        auto mask=rNext_.ReinterpretCast<uint64_t>();
        int delta=remaining;
        for(int i=0;i<n*n/64 && delta!=0;++i) {
            uint64_t word=mask.GetValue(i);
            while(word) {
                int bit=63-ScalarCountLeadingZero(word);
                word^=uint64_t(1)<<bit;
                int pos=i*64+bit;
                int shift=(pos%n+n-pos/n)&(n-1);
                if(shift<delta) delta=shift;
            }
        }
        SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
        return delta;
    }
    __aicore__ inline void ShiftRows(LocalTensor<float> x,int d,int delta) {
        const int n=d/2;
        if (delta==n) return;
        const uint8_t stride=d/8;
        auto bottom=x[n*d];
        Copy(tmp_,bottom,uint64_t(d),n,{1,1,stride,stride});
        Copy(bottom,tmp_[delta*d],uint64_t(d),n-delta,{1,1,stride,stride});
        Copy(bottom[(n-delta)*d],tmp_,uint64_t(d),delta,{1,1,stride,stride});
    }
    __aicore__ inline void ShiftGram(int d,int delta) {
        const int n=d/2;
        const uint8_t stride=d/8;
        ShiftRows(g_,d,delta);
        Copy(trans_,g_[n],uint64_t(n),d,{1,1,stride,stride});
        Copy(trans_[n],g_[n],uint64_t(n),d,{1,1,stride,stride});
        Gather(tmp2_,trans_,shiftIdx_,delta*4,d*n);
        Copy(g_[n],tmp2_,uint64_t(n),d,{1,1,stride,static_cast<uint8_t>(n/8)});
    }
#endif
    __aicore__ inline void PermuteCrossRows(LocalTensor<float> matrix, int d)
    {
        const int half=d*d/2;
        CopyRotationBuffer(tmp_, matrix[half], half);
        CopyRotationBuffer(matrix[half], tmp_[d], half-d);
        CopyRotationBuffer(matrix[d*d-d], tmp_, d);
    }

    int crossCount_ = 0;
    TBuf<TPosition::VECCALC> buf_;
    LocalTensor<float> g_, r_, trans_, rNext_, tmp_, tmp2_, cos_, sin_, broadcast_, params_;
    LocalTensor<uint32_t> permuteIdx_, nextRowIdx_, crossIdx_, shiftIdx_, aIdx_, bIdx_, cIdx_, aIdxH_, bIdxH_, cIdxH_;
    LocalTensor<uint8_t> identityMask_, activeMask_, signMask_;
    int32_t m2v_, v2m2_, v2s_, s2v_, v2m3_, s2m3_, m3v_;
    bool fullReady_, crossReady_, identityMaskPrepared_;
};

// Only one Init branch allocates UB in this kernel invocation.
class BlockRotation {
public:
    __aicore__ inline void Init(TPipe* pipe, int32_t d)
    {
        large_ = d == 128;
        if (large_) largeSolver_.Init(pipe);
        else smallSolver_.Init(pipe, d);
    }
    __aicore__ inline LocalTensor<float> Scratch()
    { return large_ ? largeSolver_.Scratch() : smallSolver_.Scratch(); }
    template<typename ROT_T>
    __aicore__ inline bool Run(GlobalTensor<float> gram, GlobalTensor<ROT_T> rotations,
                               GlobalTensor<float> flags, int32_t job, int32_t d,
                               int32_t sweeps, float tol, bool crossOnly, bool requireIdentity = true,
                               int32_t rotationSlot = 0, int32_t rotationSlots = 1,
                               SparseGramRefinement* refinement = nullptr,int blockA = 0,int blockB = 0,
                               HalfBalance balance = {0.0f,0.0f}, int diagonalPlane = 0)
    {
        if (large_) return largeSolver_.Run(gram, rotations, flags, job, sweeps, tol, crossOnly,
                                             requireIdentity, rotationSlot, rotationSlots,refinement,blockA,blockB,balance,diagonalPlane);
        return smallSolver_.Run(gram, rotations, flags, job, d, sweeps, tol, crossOnly,
                                 requireIdentity, rotationSlot, rotationSlots,refinement,blockA,blockB,balance,diagonalPlane);
    }
private:
    BlockRotationSmall smallSolver_;
    BlockRotation128 largeSolver_;
    bool large_;
};
}
