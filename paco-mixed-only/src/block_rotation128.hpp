#pragma once
#include "kernel_operator.h"
#include "rotation_prepare.hpp"
#include "rotation_prepare_plan.hpp"
#include "round_activity_policy.hpp"
#include "rotation_angles.hpp"
#include "half_balance.hpp"
#include "sparse_gram_refinement.hpp"
#include "gram_diagonal_vector.hpp"

namespace blocked_jacobi {
using namespace AscendC;
class SparseGramRefinement;

// Two resident matrices; all other storage is bounded tile scratch.
// Full-panel rotation R X is performed exclusively by FusedCube.
class BlockRotation128 {
public:
    __aicore__ inline void Init(TPipe* pipe)
    {
        // C220 reserves the top 8 KiB of its 192 KiB UB for API scratch.
        // Keep user storage below the 184 KiB usable limit.
        pipe->InitBuffer(buf_, 181 * 1024);
        auto m = buf_.Get<float>();
        g_ = m; r_ = m[16384];
        tmp_ = m[32768]; tmp2_ = m[36864];
        // Two identical 8-float coefficient blocks per 128-element row.
        cos_ = m[40960]; sin_ = m[41472]; params_ = m[41984];
        auto idx = m.ReinterpretCast<uint32_t>();
        columnIdx_ = idx[43200];
        aIdx_ = idx[45248]; bIdx_ = idx[45312]; cIdx_ = idx[45376];
        identityMask_ = m[45440].ReinterpretCast<uint8_t>();
        wrapRow_ = m[45952]; // two separate wrapping rows, G then R (FP32 only)
        // FP16 pivot byte offsets (3 * 64 uint32 = 768 B) reuse wrapRow_ safely.
        aIdxH_ = idx[45952]; bIdxH_ = idx[46016]; cIdxH_ = idx[46080];
        activeMask_ = params_[1088].ReinterpretCast<uint8_t>();
        signMask_ = params_[1120].ReinterpretCast<uint8_t>();
        prepared_ = false; preparedCrossOnly_ = false;
        pivotIndicesPrepared_ = false; identityMaskPrepared_ = false;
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
                               GlobalTensor<float> flags, int32_t job,
                               int32_t sweeps, float tol, bool crossOnly, bool requireIdentity = true,
                               int32_t rotationSlot = 0, int32_t rotationSlots = 1,
                               SparseGramRefinement* refinement = nullptr,int blockA = 0,int blockB = 0,
                               HalfBalance balance = {0.0f,0.0f}, int diagonalPlane = 0)
    {
        if constexpr (sizeof(ROT_T) == sizeof(half)) {
            return RunHalf(gram, rotations, flags, job, sweeps, tol, crossOnly,
                           requireIdentity, rotationSlot, rotationSlots);
        } else {
            if (!prepared_ || preparedCrossOnly_ != crossOnly) Prepare(crossOnly, false);
            SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
            LoadPairGram(g_,gram,job,128,diagonalPlane,blockA,blockB);
            SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_);
            if (balance.Enabled()) balance.RestoreGram(g_, 128);
            bool skip = crossOnly && !CrossActive(tol,refinement);
#ifdef __DAV_C220_VEC__
            if (!crossOnly && refinement)
                skip = !refinement->DiagonalActive(job,blockA,blockB,tol,g_,aIdx_,bIdx_);
            if (!skip && crossOnly && refinement && crossCount_<=kGramCandidateLimit &&
                refinement->RunLoaded(job,blockA,blockB,g_,r_,r_[4096],r_[8192].ReinterpretCast<uint8_t>())) {
                SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
                skip = !CrossActive(tol);
            }
#endif
            if (skip && !requireIdentity) return false;
            if (SVD_REUSE_GRAM_DIAGONAL && diagonalPlane && !skip) MirrorPairGram(g_,r_,tmp_,128);
            Duplicate(r_, 1.0f, 16384);
            Select(r_, identityMask_, r_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 16384);
            bool initialActive = false;
            for (int32_t sweep = 0; sweep < sweeps && !skip; ++sweep) {
                Duplicate(params_[960], 0.0f, 64);
                for (int32_t round = 0; round < (crossOnly ? 64 : 127); ++round) {
                    const bool checkActive = CheckRoundActivity(crossOnly, sweep, crossCount_, 64);
                    const bool activeRound = Angles(tol, checkActive);
                    const bool last = crossOnly && round==63 && sweep+1==sweeps;
                    if (activeRound) {
                        RotateBothRows(crossOnly, !last, round & 63);
                        if (!last) RotateColumnsAndPermute();
                    } else if (!last) {
                        PermuteColumns();
                    }
                    if (!crossOnly) {
                        PermuteRows(g_, false);
                        PermuteRows(r_, false);
                    } else if (!activeRound && !last) {
                        // R stays at logical row order across cross rounds;
                        // only G shifts physically when the round is skipped.
                        PermuteRows(g_, true);
                    }
                }
                WholeReduceMax(params_[1024], params_[960], 64, 1, 1, 1, 8,
                               ReduceOrder::ORDER_ONLY_VALUE);
                SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_);
                const bool active = params_.GetValue(1024) > 0.0f;
                if (sweep == 0) initialActive = active;
                if (!active) break;
            }
            for (int32_t row = 0; row < 128; row += 32) {
                Mul(tmp_, r_[row * 128], r_[row * 128], uint64_t(64), 64, {1, 1, 1, 8, 8, 8});
                WholeReduceSum(params_, tmp_, 64, 32, 1, 1, 16);
                WholeReduceSum(params_[128], tmp_[64], 64, 32, 1, 1, 16);
                Add(params_, params_, params_[128], 32);
                Muls(params_, params_, -0.5f, 32);
                Adds(params_, params_, 1.5f, 32);
                BroadcastRows(cos_, params_);
                Mul(r_[row * 128], r_[row * 128], cos_, uint64_t(64), 64,
                    {1, 1, 0, 8, 8, 1});
            }
            Duplicate(params_[1024], initialActive ? 1.0f : 0.0f, 8);
            const int64_t rotationOffset = (static_cast<int64_t>(job) * rotationSlots + rotationSlot) * 16384;
            if (balance.Enabled()) balance.Pack(g_, r_, 128);
            SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
            DataCopy(rotations[rotationOffset], balance.Enabled() ? g_ : r_, 16384);
            DataCopy(flags[static_cast<int64_t>(job) * 8], params_[1024], 8);
            SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_);
            return initialActive;
        }
    }

private:
    // Native FP16 matrix rotation with FP32 CrossActive / angles / row-norm
    // and zero physical row relocation for R in crossOnly rounds.
    __aicore__ inline bool RunHalf(GlobalTensor<float> gram, GlobalTensor<half> rotations,
                                   GlobalTensor<float> flags, int32_t job,
                                   int32_t sweeps, float tol, bool crossOnly, bool requireIdentity,
                                   int32_t rotationSlot, int32_t rotationSlots)
    {
        if (!prepared_ || preparedCrossOnly_ != crossOnly) Prepare(crossOnly, true);
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        DataCopy(g_, gram[static_cast<int64_t>(job) * 16384], 16384);
        SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_);
        const bool skip = crossOnly && !CrossActive(tol, nullptr);
        if (skip && !requireIdentity) return false;

        auto halfBuf  = g_.ReinterpretCast<half>();
        auto tmpH     = halfBuf;           // [0, 32 KiB), contiguous 128x128 half scratch
        auto gh       = halfBuf[32768];    // [64 KiB, 96 KiB), disjoint from FP32 g_
        auto rh       = halfBuf[49152];    // [96 KiB, 128 KiB)
        auto cosH     = halfBuf[65536];    // [128 KiB, 130 KiB), 64 * 16 halfs
        auto sinH     = halfBuf[66560];    // [130 KiB, 132 KiB), 64 * 16 halfs
        auto negSinH  = halfBuf[67584];    // [132 KiB, 134 KiB), 64 * 16 halfs
        auto cos64    = halfBuf[68608];    // 64 halfs
        auto sin64    = halfBuf[68672];    // 64 halfs (must immediately follow cos64)
        auto negSin64 = halfBuf[68736];    // 64 halfs
        auto pivH     = halfBuf[68800];    // 192 halfs (ends at 137,984 B < 141,312 B params_)

        if (!skip) {
            // Uniformly scale G so max|diag(G)| == 2048: 32x below FP16 max
            // while gaining 11 bits of exponent headroom above FP16 subnormals.
            Gather(params_, g_, aIdx_, 0, 64);
            Gather(params_[64], g_, bIdx_, 0, 64);
            Abs(params_[192], params_, 128);
            ReduceMax(params_[320], params_[192], tmp_, 128, false);
            SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_);
            const float gScale = params_.GetValue(320);
            if (gScale > 1e-30f) {
                const float invScale = 2048.0f / gScale;
                Muls(g_, g_, invScale, 16384);
            }
            Cast(gh, g_, RoundMode::CAST_RINT, 16384);
        }
        Duplicate(rh, static_cast<half>(1.0f), 16384);
        Select(rh, identityMask_, rh, static_cast<half>(0.0f),
               SELMODE::VSEL_TENSOR_SCALAR_MODE, 16384);

        const int32_t permMode = crossOnly ? 1 : 2;
        bool initialActive = false;
        for (int32_t sweep = 0; sweep < sweeps && !skip; ++sweep) {
            Duplicate(params_[960], 0.0f, 64);
            for (int32_t round = 0; round < (crossOnly ? 64 : 127); ++round) {
                const bool checkActive = CheckRoundActivity(crossOnly, sweep, crossCount_, 64);
                const bool activeRound = AnglesHalf(gh, pivH, cos64, tol, checkActive);
                if (activeRound) {
                    Muls(negSin64, sin64, static_cast<half>(-1.0f), 64);
                    Brcb(cosH, cos64, 8, {1, 8});
                    Brcb(sinH, sin64, 8, {1, 8});
                    Brcb(negSinH, negSin64, 8, {1, 8});
                    // Symmetric update G <- P R G R^T P^T = P R (P R G)^T via hardware 16x16 vnchwconv:
                    // zero Gather, 100% full 256-byte vector width, FMA MulAddDst.
                    // No later angle uses G after the final pivot. R is still updated.
                    if (!crossOnly || round + 1 < 64 || sweep + 1 < sweeps) {
                        RotateHalfRowsToDst(tmpH, gh, cosH, sinH, negSinH, 128);
                        TransposeHalfMatrix(gh, tmpH, 128, permMode);
                        RotateHalfRowsToDst(tmpH, gh, cosH, sinH, negSinH, 128);
                        PermuteHalfRowsToDst(gh, tmpH, 128, crossOnly);
                    }
                    if (crossOnly) {
                        // Logical round offset on R: zero physical row relocation across 64 rounds.
                        const int32_t shift = round & 63;
                        const int32_t cnt0 = 64 - shift;
                        RotateHalfRowSegmentInPlace(rh, rh[(64 + shift) * 128],
                            cosH, sinH, negSinH, tmpH, tmpH[8192], 128, cnt0);
                        if (shift > 0)
                            RotateHalfRowSegmentInPlace(rh[cnt0 * 128], rh[64 * 128],
                                cosH[cnt0 * 16], sinH[cnt0 * 16], negSinH[cnt0 * 16],
                                tmpH, tmpH[8192], 128, shift);
                    } else {
                        RotateHalfRowsToDst(tmpH, rh, cosH, sinH, negSinH, 128);
                        PermuteHalfRowsToDst(rh, tmpH, 128, false);
                    }
                } else {
                    if (crossOnly && round + 1 == 64 && sweep + 1 == sweeps) continue;
                    TransposeHalfMatrix(tmpH, gh, 128, permMode);
                    TransposeHalfMatrix(gh, tmpH, 128, permMode);
                    if (!crossOnly) {
                        CopyRotationBufferHalf(tmpH, rh, 16384);
                        PermuteHalfRowsToDst(rh, tmpH, 128, false);
                    }
                }
            }
            WholeReduceMax(params_[1024], params_[960], 64, 1, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_);
            const bool active = params_.GetValue(1024) > 0.0f;
            if (sweep == 0) initialActive = active;
            if (!active) break;
        }
        if (!skip) {
            // Normalize R rows in FP32 to prevent multi-round orthogonality drift.
            for (int32_t row = 0; row < 128; row += 32) {
                Cast(g_, rh[row * 128], RoundMode::CAST_NONE, 4096);
                Mul(g_, g_, g_, 4096);
                WholeReduceSum(params_, g_, 64, 32, 1, 1, 16);
                WholeReduceSum(params_[128], g_[64], 64, 32, 1, 1, 16);
                Add(params_, params_, params_[128], 32);
                Muls(params_, params_, -0.5f, 32);
                Adds(params_, params_, 1.5f, 32);
                Cast(cos64, params_, RoundMode::CAST_RINT, 32);
                Brcb(cosH, cos64, 4, {1, 8});
                Mul(rh[row * 128], rh[row * 128], cosH, uint64_t(128), 32, {1, 1, 0, 8, 8, 1});
            }
        }
        Duplicate(params_[1024], initialActive ? 1.0f : 0.0f, 8);
        const int64_t rotationOffset = (static_cast<int64_t>(job) * rotationSlots + rotationSlot) * 16384;
        SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
        DataCopy(rotations[rotationOffset], rh, 16384);
        DataCopy(flags[static_cast<int64_t>(job) * 8], params_[1024], 8);
        SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_);
        return initialActive;
    }

    __aicore__ inline bool AnglesHalf(LocalTensor<half> gh, LocalTensor<half> pivH,
                                      LocalTensor<half> cos64, float tol, bool checkActive)
    {
        Gather(pivH, gh, aIdxH_, 0, 64);
        Gather(pivH[64], gh, bIdxH_, 0, 64);
        Gather(pivH[128], gh, cIdxH_, 0, 64);
        Cast(params_, pivH, RoundMode::CAST_NONE, 192);
        RotationThreshold(params_, activeMask_, 64, tol);
        if (checkActive) {
            WholeReduceMax(params_[1024], params_[896], 64, 1, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_);
            if (params_.GetValue(1024) == 0.0f) return false;
        }
        RotationCoefficients(params_, activeMask_, signMask_, 64);
        // params_[704..768) = cos, params_[768..832) = sin -> contiguous cos64/sin64.
        Cast(cos64, params_[704], RoundMode::CAST_RINT, 128);
        return true;
    }

    __aicore__ inline bool CrossActive(float tol,SparseGramRefinement* refinement = nullptr)
    {
        Gather(params_, g_, aIdx_, 0, 64);
        Gather(params_[64], g_, bIdx_, 0, 64);
        Abs(params_,params_,128);
        Maxs(params_,params_,kBlockGramFloor,128);
        for (int32_t row = 0; row < 64; row += 32) {
            BroadcastRows(cos_, params_[row]);
            auto threshold = refinement ? r_[row * 64] : tmp_;
            auto absolute = refinement ? r_[4096 + row * 64] : r_[row * 64];
            auto residual = refinement ? tmp_[row * 64] : r_[row * 64];
            Mul(threshold, params_[64], cos_, uint64_t(64), 32, {1, 1, 0, 8, 0, 2});
            Abs(threshold, threshold, 2048); Sqrt(threshold, threshold, 2048);
            Muls(threshold, threshold, tol, 2048); Adds(threshold, threshold, 1e-30f, 2048);
            Abs(absolute, g_[row * 128 + 64], uint64_t(64), 32, {1, 1, 8, 16});
            Sub(residual, absolute, threshold, 2048);
        }
        auto residual = refinement ? tmp_ : r_;
        auto mask = r_[8192].ReinterpretCast<uint8_t>();
        CompareScalar(mask, residual, 0.0f, CMPMODE::GT, 4096);
        Duplicate(residual, 1.0f, 4096);
        Select(residual, mask, residual, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 4096);
        ReduceSum(params_[128], residual, tmp2_, 4096);
        SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_);
        crossCount_ = static_cast<int>(params_.GetValue(128));
        return crossCount_ > 0;
    }

    __aicore__ inline void Prepare(bool crossOnly, bool halfMode)
    {
        SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
        auto sequence = tmp_, next = tmp_[128];
        rotation_prepare::Templates(sequence, next, tmp2_, activeMask_, 128, crossOnly);
        if (!pivotIndicesPrepared_) {
            rotation_prepare::Pivots(aIdx_, bIdx_, cIdx_, sequence, tmp2_, 128);
            if (halfMode) {
                Muls(tmp2_, sequence, static_cast<float>(129 * 2), 64);
                rotation_prepare::Indices(aIdxH_, tmp2_, 64);
                Adds(tmp2_, tmp2_, static_cast<float>(64 * 129 * 2), 64);
                rotation_prepare::Indices(bIdxH_, tmp2_, 64);
                Adds(tmp2_, tmp2_, static_cast<float>(-64 * 128 * 2), 64);
                rotation_prepare::Indices(cIdxH_, tmp2_, 64);
            }
            pivotIndicesPrepared_ = true;
        }
        const float elemBytes = halfMode ? 2.0f : 4.0f;
        const float crossStep = halfMode ? 4.0f : 8.0f;
        const float fullStep  = halfMode ? 2.0f : 4.0f;
        if (crossOnly) {
            Muls(g_, next[64], elemBytes, 64);
            for (int32_t count = 64; count < 2048; count *= 2)
                Adds(g_[count], g_, static_cast<float>(count) * crossStep, count);
        } else {
            Muls(g_, next, elemBytes, 128);
            for (int32_t count = 128; count < 2048; count *= 2)
                Adds(g_[count], g_, static_cast<float>(count) * fullStep, count);
        }
        rotation_prepare::Indices(columnIdx_, g_, 2048);
        if (NeedsIdentityMaskPreparation(identityMaskPrepared_)) {
            rotation_prepare::Grids(r_, g_, sequence, tmp2_, 128);
            Compare(identityMask_, g_, r_, CMPMODE::EQ, 16384);
            identityMaskPrepared_ = true;
        }
        prepared_ = true; preparedCrossOnly_ = crossOnly;
    }

    __aicore__ inline bool Angles(float tol, bool checkActive)
    {
        Gather(params_, g_, aIdx_, 0, 64);
        Gather(params_[64], g_, bIdx_, 0, 64);
        Gather(params_[128], g_, cIdx_, 0, 64);
        RotationThreshold(params_, activeMask_, 64, tol);
        if (checkActive) {
            WholeReduceMax(params_[1024], params_[896], 64, 1, 1, 1, 8,
                           ReduceOrder::ORDER_ONLY_VALUE);
            SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_);
            if (params_.GetValue(1024) == 0.0f) return false;
        }
        RotationCoefficients(params_, activeMask_, signMask_, 64);
        return true;
    }
    __aicore__ inline void BroadcastRows(LocalTensor<float> dst, LocalTensor<float> src)
    {
        Brcb(dst, src, 4, {2, 16});
        Copy(dst[8], dst, uint64_t(8), 32, {1, 1, 2, 2});
    }
    __aicore__ inline void RotateTile(LocalTensor<float> matrix, int32_t row, bool crossOnly, LocalTensor<float> wrap)
    {
        auto p = matrix[row * 128], q = matrix[(row + 64) * 128];
        Mul(tmp_, p, cos_, uint64_t(64), 64, {1, 1, 0, 8, 8, 1});
        Mul(tmp2_, p, sin_, uint64_t(64), 64, {1, 1, 0, 8, 8, 1});
        Mul(p, q, sin_, uint64_t(64), 64, {1, 1, 0, 8, 8, 1});
        Sub(p, tmp_, p, uint64_t(64), 64, {1, 1, 1, 8, 8, 8});
        Mul(q, q, cos_, uint64_t(64), 64, {1, 1, 0, 8, 8, 1});
        if (!crossOnly) {
            Add(q, q, tmp2_, uint64_t(64), 64, {1, 1, 1, 8, 8, 8});
        } else {
            Add(tmp_, q, tmp2_, uint64_t(64), 64, {1, 1, 1, 8, 8, 8});
            if (row == 0) {
                CopyRotationBuffer(wrap, tmp_, 128);
                CopyRotationBuffer(q, tmp_[128], 31 * 128);
            } else {
                CopyRotationBuffer(matrix[(row + 63) * 128], tmp_, 4096);
                CopyRotationBuffer(matrix[127 * 128], wrap, 128);
            }
        }
    }
    // Fast path for a sparse cross-block matching: when all active entries
    // occupy distinct rows and distinct columns, their 2x2 Givens rotations
    // pairwise commute and directly form an exact orthogonal R without any of
    // the 64 dense local Jacobi rounds.
    __aicore__ inline bool DisjointCrossRotations(GlobalTensor<float> rotations,
        GlobalTensor<float> flags, int32_t job, float tol,
        int32_t rotationSlot, int32_t rotationSlots, HalfBalance balance)
    {
        auto mask = r_[8192].ReinterpretCast<uint64_t>();
        int8_t rows[32], cols[32];
        uint64_t usedCols = 0;
        int count = 0;
        for (int i = 0; i < 64; ++i) {
            const uint64_t bits = mask.GetValue(i);
            if (!bits) continue;
            if ((bits & (bits - 1)) || (usedCols & bits) || count == 32) {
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
        Duplicate(r_, 1.0f, 16384);
        Select(r_, identityMask_, r_, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, 16384);
        Duplicate(params_[1024], 1.0f, 8);
        SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_);
        bool anyActive = false;
        for (int k = 0; k < count; ++k) {
            const int i = rows[k], j = 64 + cols[k];
            const float a = g_.GetValue(i * 128 + i);
            const float b = g_.GetValue(j * 128 + j);
            const float c = g_.GetValue(i * 128 + j);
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
            r_.SetValue(i * 128 + i, cs);
            r_.SetValue(i * 128 + j, -sn);
            r_.SetValue(j * 128 + i, sn);
            r_.SetValue(j * 128 + j, cs);
            anyActive = true;
        }
        if (!anyActive) {
            SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
            return false;
        }
        const int64_t rotationOffset = (static_cast<int64_t>(job) * rotationSlots + rotationSlot) * 16384;
        if (balance.Enabled()) {
            SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_);
            balance.Pack(g_, r_, 128);
            SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
        } else {
            SetFlag<HardEvent::S_MTE3>(s2m3_); WaitFlag<HardEvent::S_MTE3>(s2m3_);
            SetFlag<HardEvent::V_MTE3>(v2m3_); WaitFlag<HardEvent::V_MTE3>(v2m3_);
        }
        DataCopy(rotations[rotationOffset], balance.Enabled() ? g_ : r_, 16384);
        DataCopy(flags[static_cast<int64_t>(job) * 8], params_[1024], 8);
        SetFlag<HardEvent::MTE3_V>(m3v_); WaitFlag<HardEvent::MTE3_V>(m3v_);
        return true;
    }

    __aicore__ inline void RotateRSegment(int32_t pRow, int32_t qRow, int32_t len, int32_t coeffOff)
    {
        auto p = r_[pRow * 128], q = r_[qRow * 128];
        auto c = cos_[coeffOff * 16], s = sin_[coeffOff * 16];
        const uint8_t rep = static_cast<uint8_t>(2 * len);
        Mul(tmp_, p, c, uint64_t(64), rep, {1, 1, 0, 8, 8, 1});
        Mul(tmp2_, p, s, uint64_t(64), rep, {1, 1, 0, 8, 8, 1});
        Mul(p, q, s, uint64_t(64), rep, {1, 1, 0, 8, 8, 1});
        Sub(p, tmp_, p, uint64_t(64), rep, {1, 1, 1, 8, 8, 8});
        Mul(q, q, c, uint64_t(64), rep, {1, 1, 0, 8, 8, 1});
        Add(q, q, tmp2_, uint64_t(64), rep, {1, 1, 1, 8, 8, 8});
    }

    __aicore__ inline void RotateBothRows(bool crossOnly, bool needGram, int32_t shift)
    {
        const int32_t cut = 64 - shift;
        for (int32_t row = 0; row < 64; row += 32) {
            BroadcastRows(cos_, params_[704 + row]);
            BroadcastRows(sin_, params_[768 + row]);
            if (needGram) RotateTile(g_, row, crossOnly, wrapRow_);
            if (!crossOnly) {
                RotateTile(r_, row, false, wrapRow_[128]);
            } else if (row + 32 <= cut) {
                RotateRSegment(row, 64 + shift + row, 32, 0);
            } else if (row >= cut) {
                RotateRSegment(row, 64 + row - cut, 32, 0);
            } else {
                const int32_t len1 = cut - row;
                RotateRSegment(row, 64 + shift + row, len1, 0);
                RotateRSegment(cut, 64, 32 - len1, len1);
            }
        }
    }
    __aicore__ inline void RotateColumnsAndPermute()
    {
        for (int32_t row = 0; row < 128; row += 32) {
            auto p = g_[row * 128], q = g_[row * 128 + 64];
            Mul(tmp_, p, params_[704], uint64_t(64), 32, {1, 1, 1, 16, 16, 0});
            Mul(tmp2_, q, params_[768], uint64_t(64), 32, {1, 1, 1, 16, 16, 0});
            Sub(tmp_, tmp_, tmp2_, uint64_t(64), 32, {1, 1, 1, 16, 16, 16});
            Mul(tmp2_, p, params_[768], uint64_t(64), 32, {1, 1, 1, 16, 16, 0});
            Mul(tmp_[64], q, params_[704], uint64_t(64), 32, {1, 1, 1, 16, 16, 0});
            Add(tmp_[64], tmp_[64], tmp2_, uint64_t(64), 32, {1, 1, 1, 16, 16, 16});
            if (preparedCrossOnly_) {
                Copy(p, tmp_, uint64_t(64), 32, {1, 1, 16, 16});
                Gather(tmp2_, tmp_, columnIdx_, 0, 2048);
                Copy(q, tmp2_, uint64_t(64), 32, {1, 1, 16, 8});
            } else {
                Gather(g_[row * 128], tmp_, columnIdx_, 0, 2048);
                Gather(g_[(row + 16) * 128], tmp_[2048], columnIdx_, 0, 2048);
            }
        }
    }
    __aicore__ inline void PermuteRows(LocalTensor<float> matrix, bool crossOnly)
    {
        if (crossOnly) {
            CopyRotationBuffer(cos_, matrix[64 * 128], 128);
            for (int32_t start = 65; start < 128;) {
                const int32_t count = 128 - start < 32 ? 128 - start : 32;
                CopyRotationBuffer(tmp_, matrix[start * 128], count * 128);
                CopyRotationBuffer(matrix[(start - 1) * 128], tmp_, count * 128);
                start += count;
            }
            CopyRotationBuffer(matrix[127 * 128], cos_, 128);
            return;
        }
        CopyRotationBuffer(cos_, matrix[64 * 128], 128);
        CopyRotationBuffer(sin_, matrix[63 * 128], 128);
        for (int32_t end = 63; end > 1;) {
            const int32_t count = end - 1 < 32 ? end - 1 : 32;
            const int32_t start = end - count;
            CopyRotationBuffer(tmp_, matrix[start * 128], count * 128);
            CopyRotationBuffer(matrix[(start + 1) * 128], tmp_, count * 128);
            end = start;
        }
        for (int32_t start = 65; start < 128;) {
            const int32_t count = 128 - start < 32 ? 128 - start : 32;
            CopyRotationBuffer(tmp_, matrix[start * 128], count * 128);
            CopyRotationBuffer(matrix[(start - 1) * 128], tmp_, count * 128);
            start += count;
        }
        CopyRotationBuffer(matrix[128], cos_, 128);
        CopyRotationBuffer(matrix[127 * 128], sin_, 128);
    }
    __aicore__ inline void PermuteColumns()
    {
        if (preparedCrossOnly_) {
            for (int32_t row = 0; row < 128; row += 32) {
                Gather(tmp_, g_[row * 128], columnIdx_, 0, 2048);
                Copy(g_[row * 128 + 64], tmp_, uint64_t(64), 32, {1, 1, 16, 8});
            }
        } else {
            for (int32_t row = 0; row < 128; row += 16) {
                Gather(tmp_, g_[row * 128], columnIdx_, 0, 2048);
                CopyRotationBuffer(g_[row * 128], tmp_, 2048);
            }
        }
    }
    int crossCount_ = 0;
    TBuf<TPosition::VECCALC> buf_;
    LocalTensor<float> g_, r_, tmp_, tmp2_, cos_, sin_, params_, wrapRow_;
    LocalTensor<uint32_t> columnIdx_, aIdx_, bIdx_, cIdx_, aIdxH_, bIdxH_, cIdxH_;
    LocalTensor<uint8_t> identityMask_, activeMask_, signMask_;
    int32_t m2v_, v2m2_, v2s_, s2v_, v2m3_, s2m3_, m3v_;
    bool prepared_, preparedCrossOnly_, pivotIndicesPrepared_, identityMaskPrepared_;
};
}
