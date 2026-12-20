#pragma once
#include "mp_runner.hpp"
#include "mp_projection.hpp"
#include "tall_refresh.hpp"
#include "square_stripe_projection.hpp"

#ifndef SVD_PARALLEL_TAIL
#define SVD_PARALLEL_TAIL 0
#endif
#ifndef SVD_REUSE_STAGE_STORAGE
#define SVD_REUSE_STAGE_STORAGE 0
#endif

// V_low seeds an orthogonal iteration confined to the thin triangular factor.
// L*B is invariant up to FP32 rounding. Only Jacobi on B returns singular values.
namespace triangular {
using toms25::Buffer;
using toms25::Event;
using toms25::Mm;
using toms25::JacobiStage;

inline void SaveFinite(const std::string& path, const Buffer& data) {
    std::vector<float> values(data.bytes / sizeof(float));
    data.Download(values.data());
    if (!std::all_of(values.begin(), values.end(), [](float x){ return std::isfinite(x); }))
        throw std::runtime_error("nonfinite values in " + path);
    Write(path, values);
}

struct Step {
    Mm project;
    std::unique_ptr<Mm> back, compose;
    std::unique_ptr<TransposePlan> initial;
    Event projected, factored, completed;
    Step(int m, int n, void* b, void* rightT, void* w, void* q, void* nextB,
         void* left, void* nextLeft, bool refresh, bool inputT)
        // A row-major rightT * B^T stores the mathematical B * rightT^T
        // directly in column-major order for a destructive basis QR.
        : project(inputT?rightT:b, inputT?b:rightT, w, n, n, n, false, false, true, n, true) {
        // A refresh replaces Q^T B by L_next^T A. Do not compute a discarded GEMM.
        if (!refresh) back=std::make_unique<Mm>(q,b,nextB,n,n,n,true,false,true);
        if (left) compose=std::make_unique<Mm>(left, q, nextLeft, m, n, n, false, false, true);
    }
    // Keep the refreshed basis L in place. Jacobi can accumulate from
    // (Z_1 ... Z_i)^T directly, reducing all post-refresh products to n x n.
    void Accumulate(void* q,void* prior,void* dest,int n) {
        if(prior) compose=std::make_unique<Mm>(q,prior,dest,n,n,n,true,false,true);
        else initial=std::make_unique<TransposePlan>(q,dest,n,n);
    }
    size_t Workspace() const {
        return std::max({project.WorkspaceBytes(), back ? back->WorkspaceBytes() : size_t{0},
                         initial ? initial->Workspace() : size_t{0},
                         compose ? compose->WorkspaceBytes() : size_t{0}});
    }
    void Run(aclrtStream stream, void* workspace, TallQr& qr, int index) {
        project.Run(stream, workspace);
        projected.Record(stream);
        qr.Run(stream, workspace, index);
        factored.Record(stream);
        if (back) back->Run(stream, workspace);
        if (initial) initial->Run(stream,workspace);
        if (compose) compose->Run(stream, workspace);
        completed.Record(stream);
    }
};

inline void CheckSorted(const Buffer& completion, int n, bool normalize) {
    std::vector<float> status(completion.bytes / sizeof(float));
    completion.Download(status.data());
    float count=0;
    for (int i=0; i<40; ++i) {
        const float* p=status.data()+8*i;
        if (p[0]!=16384.0f || p[1]!=i || p[4]!=0.0f)
            throw std::runtime_error("invalid Jacobi row permutation or zero row norm");
        count+=p[3];
    }
    if (count!=(normalize?n:0)) throw std::runtime_error("invalid number of normalized rows");
}
// Both operands are 64-by-64 FP32 rows. The caller owns the disjoint
// output and a fresh 40-line completion array for this stream submission.
inline void RightProduct64(aclrtStream stream,void* left,void* right,void* out,void* done) {
    toms25::Check(LaunchMpVlow(stream,11,64,64,64,0,1.f,left,right,nullptr,nullptr,
        nullptr,nullptr,nullptr,nullptr,done,nullptr,out),"short right product");
}

inline void CheckRight64(const Buffer& completion) {
    std::vector<int32_t> records(40*16);
    completion.Download(records.data());
    for(int lane=0;lane<40;++lane) {
        const int32_t* p=records.data()+lane*16;
        if(p[0]!=0x564c5236 || p[1]!=lane || p[2]!=(lane<24?2:1))
            throw std::runtime_error("missing short right product rows");
    }
}

// Eight AIVs can improve the weakest right directions independently.
// Lane 8 restores the scale to a different destination while all nine
// read the unscaled spectrum. Tall products consume W^T
// by row on the same AIV. A wide product must wait for all W^T rows.
inline void ParallelTail64(aclrtStream stream,void* r,void* wt,void* jt,void* state,
                           void* raw,void* sigma,float scale,void* done,
                           void* basis=nullptr,void* product=nullptr,void* rightDone=nullptr) {
    toms25::Check(LaunchMpVlow(stream,12,64,64,64,basis?1:0,scale,wt,basis,jt,state,rightDone,
                  nullptr,nullptr,nullptr,done,r,sigma,raw,product),"parallel tail correction");
}

inline int CheckTail64(const Buffer& completion) {
    int32_t records[9*16];
    completion.Download(records);
    int total=0;
    for(int lane=0;lane<9;++lane) {
        const auto* p=records+16*lane;
        if(p[0]!=0x564c5436 || p[1]!=lane ||
           (lane==8 ? p[2]!=64 : (p[2]!=0 && p[2]!=1)))
            throw std::runtime_error("invalid parallel tail completion");
        if(lane<8) total+=p[2];
    }
    return total;
}
} // namespace triangular

#include "mp_micro.hpp"

static int RunTriangularSvd(const Config& requested) {
    using namespace triangular;
    using toms25::Check;
    // Solve the taller orientation. The user's flags still describe A.
    Config c=requested;
    const bool wide=c.rows<c.cols;
    if(wide) {
        std::swap(c.rows,c.cols);
        std::swap(c.computeU,c.computeVt);
    }
    const int m=c.rows, n=c.cols, steps=c.projectionSteps;
    const bool rightRefresh=c.accurateTail && m>n;
    const bool direct=rightRefresh && c.tallFinal=="direct";
    const bool factor=rightRefresh && (c.tallFinal=="factor" || c.tallFinal=="polish");
    const bool persistV=factor && c.computeVt && c.refreshAfter<steps;
    const bool polish=factor && c.tallFinal=="polish" && c.computeVt;
    const bool parallelTail=polish && SVD_PARALLEL_TAIL;
    const bool packed=rightRefresh && (c.tallProduct=="packed" || c.tallProduct=="packed-columns");
    const bool columns=rightRefresh && (c.tallProduct=="columns" || c.tallProduct=="packed-columns");
    const bool stacked=rightRefresh && (c.tallProduct=="stacked" || c.tallProduct=="columns");
    const bool guarded=rightRefresh && !direct && c.tallQr=="guarded";
    // Refinement uses the 64x64 Jacobi transform in UB, even if the user
    // requested only the short-side vectors. Never form the long Q for it.
    const bool accumulateQ=direct?c.computeVt:(c.computeU || polish);
    const bool qrSeed=rightRefresh && c.refreshAfter==1 && c.tallSeed=="qr";
    const bool sortRows=OrderInputRows(c.rowOrder);
    const bool compact=CompactBasis(c.computeU,c.accurateTail,steps,c.refreshAfter,rightRefresh,
                                    c.leftBasis=="compact",c.leftBasis=="direct");
    const bool wantThin=!direct && (rightRefresh ? c.computeU : c.computeU || c.accurateTail)
        && UseThinQ(m,n,c.qrForm);
    const size_t mn=static_cast<size_t>(m)*n, nn=static_cast<size_t>(n)*n;
    auto input=toms25::Read(c.input+"/A_batch.bin",mn*c.batch);
    std::vector<float> scales(c.batch);
    bool largeInput=false;
    for(int k=0;k<c.batch;++k) {
        auto* a=input.data()+mn*k;
        float& mag=scales[k];
        for(size_t i=0;i<mn;++i) {
            if(!std::isfinite(a[i])) throw std::runtime_error("nonfinite matrix input");
            mag=std::max(mag,std::abs(a[i]));
        }
        if(mag==0.f) {
            if(c.batch==1) return RunVlowMixed(requested,&input);
            continue;  // The batch AIV emits a zero spectrum with orthogonal factors.
        }
        // Power-of-two scaling preserves FP32 tail information. For
        // extremely large inputs reserve one more leading digit bit.
        largeInput=largeInput || mag>0x1p127f;
        if(c.accurateTail) {
            int exponent=0;
            std::frexp(mag,&exponent);
            mag=std::ldexp(1.f,std::min(127,exponent));
        }
        for(size_t i=0;i<mn;++i) a[i]/=mag;
    }
    const float scale=scales.front();
    std::filesystem::create_directories(c.output);
    Runtime runtime(c.device);
    const auto stream=runtime.stream;
    if (Cores(c.device,ACL_DEV_ATTR_AICORE_CORE_NUM)!=20 ||
        Cores(c.device,ACL_DEV_ATTR_VECTOR_CORE_NUM)!=40)
        throw std::runtime_error("mixed requires 20 AIC / 40 AIV");
    if(c.useMicro) return RunMicro(c,input,scales,stream,sortRows);
    Buffer a(mn*4), b0(nn*4), b1(nn*4);
    const bool share=SVD_REUSE_STAGE_STORAGE && c.accurateTail && c.preset=="aspect";
    const bool striped=c.squareStripes!=0;
    SquareRing ring(striped,n,steps,a,b0,b1);
    const auto layout=striped?StageStorageLayout{nn*4,nn*4,nn*4}:
                      share?StageStorageLayout::ForSolve(m,n,packed,stacked,columns,direct)
                           :StageStorageLayout{};
    StageStorage slots(layout,striped?&ring.temporary:nullptr,striped?ring.FinalOutput():nullptr);
    const StageStorage* storage=share?&slots:nullptr;
    // No W or basis Q survives an exact square refresh. During each
    // QR, packed rectangles use the suffix of these same allocations.
    const bool tileStorage=share && c.squareTiles && SquareTilePlan{n,c.squareTiles}.FitsEncodedRows(
                           projection_contract::kDigits*projection_contract::kDigitBytes);
    Buffer w(nn*4,tileStorage?&slots.input:nullptr),q(nn*4,tileStorage?&slots.left:nullptr);
    // Only the unrotate and the compact post-refresh iteration need a
    // separate R slot. The micro kernel writes ordered Q while reading
    // B, so it too keeps a private destination, including a tail polish.
    const bool privateR=!share || compact || c.useMicroFinish || (rightRefresh && !direct && !factor);
    Buffer unusedR(privateR?nn*4:0);
    // V is needed after the final left iteration only for the short-side
    // output. In this case the shared Q slot is free for the final W^T,
    // so retaining V costs no additional n-by-n allocation.
    Buffer savedV(persistV?nn*4:0);
    void* const rightBasis=persistV?savedV.ptr:q.ptr;
    Buffer original(wide?mn*4:0);
    Buffer l0(!direct && (c.computeU || (c.accurateTail && !rightRefresh))?mn*4:0,striped?&b1:nullptr);
    Buffer l1(rightRefresh && (compact || steps==c.refreshAfter)?0:l0.bytes,striped?&b0:nullptr);
    // The refresh consumes its R before Z accumulation. The row reordering
    // reuses this slot only after Jacobi has finished consuming the seed.
    Buffer z0(compact?nn*4:0,&unusedR),z1(compact && steps>c.refreshAfter+1?nn*4:0);
    // The partial sums are dead by the time the final Jacobi copies Q.
    // mp_q_reorder consumes Q before the final GEMM overwrites these
    // bytes with U (or with the long V^T in a transposed solve).
    Buffer u(c.computeU && !(wide && direct)?mn*4:0,share?&slots.partial:nullptr);
    Buffer bout(c.emitB?u.bytes:0);
    // After the last Jacobi launch, neither ping-pong matrix is live.
    Buffer wideU(wide && requested.computeU?nn*4:0,&b0);
    // The final row reorder follows the last basis QR / tall unrotate.
    Buffer ordered(accumulateQ?nn*4:0,striped?&w:privateR?&unusedR:&b1);
    Buffer sortedDone(accumulateQ && !c.useMicroFinish?40*8*4:0),microDone(c.useMicroFinish?32:0);
    Buffer rightDone(polish?40*64:0);
    // Refinement needs normalized singular values. Only its read-only
    // input and the nine status lines survive to the extra AIV work.
    Buffer tailDone(parallelTail?9*64:0),rawSigma(parallelTail?64*4:0);
    Buffer vtDone(c.computeU && c.emitB?40*64:0), scaleDone(c.useMicroFinish?0:40*64);
    (wide?original:a).Upload(input.data());
    TallQr qr1(a.ptr,rightRefresh?nullptr:l0.ptr,b0.ptr,m,n,nullptr,sortRows,c.qrForm,c.tsqrLeafRows,
               false,false,c.squareTiles,striped?ring.InputQr():storage);
    // QR1 has finished before any basis QR. Their completion records and
    // descriptors stay distinct. Only the four large QR matrices are shared.
    const int basisSteps=steps-int(qrSeed);
    const bool basisT=!c.squareTiles && TransposedBasis(c.qrForm);
    void* rightInputT=rightRefresh && basisT ?
        (RightInputIndex(c.refreshAfter,qrSeed)?b1.ptr:b0.ptr) : nullptr;
    TallQr basis(w.ptr,q.ptr,n,basisSteps+int(rightRefresh),qr1.Scratch(),c.qrForm,basisT,
                 rightInputT,savedV.ptr,c.squareTiles,storage,striped?&ring:nullptr);
    // W and Z are dead during either Jacobi launch. The seed's Vt is read
    // by the first GEMM before the first Z write. The final Vt lives in Z
    // until download. W may then be reused for U * diag(sigma) * Vt.
    // For tiled solves B1 is free after seed input, and B0/B1 are
    // both dead after high.Initialize, before FINALIZE_NORMS. Finalize
    // publishes norms into B1 and Vt into B0. The reorder consumes
    // neither B1 nor those norms and can then overwrite B1.
    // In the striped plan the first three matrices change roles. Keep
    // the norm prefix in a separate short vector throughout finalization.
    const Buffer* normStore=striped?nullptr:tileStorage?&b1:&w;
    JacobiStage high(n,direct?m:n,c.mpFp32Block,false,accumulateQ,nullptr,false,c.skipUnchangedPairs,
                     c.sweeps,c.profileStage3,direct?c.computeU:c.computeVt,c.pairSchedule,normStore,
                     (factor && !persistV)?nullptr:(striped?ring.FinalB():tileStorage?&b0:&q),storage,striped);
    const bool halfSeed = c.precision=="mixed";
    const bool seedAnti=blocked_jacobi::UseAntiOrder(c.pairOrder,true);
    const bool finishAnti=blocked_jacobi::UseAntiOrder(c.pairOrder,false);
    std::unique_ptr<JacobiStage> seed;
    if (!c.omitSeed && !qrSeed)
        seed=std::make_unique<JacobiStage>(n,n,c.mpFp16Block,halfSeed,false,&high,false,false,
                                          c.mpFp16MaxSweeps,c.profileStage3,true,c.pairSchedule,normStore,&q,nullptr,striped);
    const bool normalize=accumulateQ && c.mpFinalQNormalize!="off";
    auto interleaves=[](const JacobiStage& stage,bool anti) {
        return blocked_jacobi::InterleaveLongPairs(stage.nb,stage.nb/2,
            stage.pairPlan==blocked_jacobi::PairSchedule::Balanced,anti);
    };
    std::ofstream metrics(c.output+"/metrics.json");
    metrics<<std::setprecision(9)<<"{\"precision\":\""<<c.precision<<"\",\"algorithm\":\"triangular_vlow\""
        <<",\"preset\":\""<<c.preset<<"\""
           <<",\"shared_stage_storage\":"<<(share?"true":"false")
           <<",\"shared_projection_bytes\":"<<(striped?ring.temporary.bytes:layout.Total())
           <<",\"square_stripes\":"<<c.squareStripes
        <<",\"seed_precision\":\""<<(qrSeed?"qr":c.omitSeed?"none":halfSeed?"fp16":"fp32")<<"\""
        <<",\"rows\":"<<requested.rows<<",\"cols\":"<<requested.cols<<",\"batch\":1,\"input_scale\":"<<scale
        <<",\"transpose_input\":"<<(wide?"true":"false")
        <<",\"qr1_precision\":\"fp32\",\"projection_steps\":"<<steps
        <<",\"qr_preprocess\":true,\"qr_row_norm_order\":"<<(sortRows?"true":"false")
        <<",\"stream_wy_enabled\":"<<(SVD_STREAM_WY?"true":"false")
        <<",\"square_tiles\":"<<c.squareTiles<<",\"square_tile_storage\":"<<(tileStorage?"true":"false")
        <<",\"local_qr_per_factor\":"<<(c.squareTiles?SquareTilePlan{n,c.squareTiles}.Steps():0)
               <<",\"tsqr_leaf_rows\":"<<c.tsqrLeafRows
               <<",\"tsqr_leaves\":"<<TallQrPartition{m,n,c.tsqrLeafRows}.Pieces()
               <<",\"input_qr_single_panel\":"<<(qr1.SinglePanel()?"true":"false")
               <<",\"left_qr_single_panel\":"<<(rightRefresh && !direct &&
                    UseSinglePanel(m,n,c.qrForm,false)?"true":"false")
        <<",\"non_dyadic_pair_order\":\""<<(finishAnti?"antidiagonal":"circle")<<"\""
        <<",\"stage1_pair_order\":\""<<(seed?blocked_jacobi::PairOrderName(seed->nb,seedAnti):"none")<<"\""
        <<",\"stage3_pair_order\":\""<<(c.useMicroFinish?"aiv_ring":blocked_jacobi::PairOrderName(high.nb,finishAnti))<<"\""
           <<",\"stage1_interleave_pairs\":"<<(seed && interleaves(*seed,seedAnti)?"true":"false")
           <<",\"stage3_interleave_pairs\":"<<(!c.useMicroFinish && interleaves(high,finishAnti)?"true":"false")
        <<",\"qr_q_form\":\""<<(wantThin?"thin":l0.bytes?"full":"none")<<"\""
        <<",\"basis_q_form\":\""<<(basis.Thin()?"thin":"full")<<"\""
        <<",\"basis_input_transposed\":"<<(basisT?"true":"false")
        <<",\"basis_in_place\":"<<(basisT && n%64==0?"true":"false")
#if SVD_ROTATE_PAIR_SLOTS
        <<",\"rotate_short_pair_slots\":true"
#else
        <<",\"rotate_short_pair_slots\":false"
#endif
        <<",\"tall_final\":\""<<(direct?"direct":factor?c.tallFinal.c_str():rightRefresh?"qr":"none")<<"\""
        <<",\"persistent_right_basis\":"<<(persistV?"true":"false")
        <<",\"parallel_tail64\":"<<(parallelTail?"true":"false")
        <<",\"compensated_right64\":"<<(polish?"true":"false")
        <<",\"tall_qr\":\""<<(guarded?"guarded":rightRefresh && !direct?"householder":"none")<<"\""
           <<",\"tall_product\":\""<<(packed || stacked?c.tallProduct:rightRefresh?"layered":"none")<<"\""
        <<",\"input_qr_aligned_io\":"<<(qr1.AlignedIo()?"true":"false")
        <<",\"basis_qr_aligned_io\":"<<(basis.AlignedIo()?"true":"false")
        <<",\"left_qr_aligned_io\":"<<(rightRefresh && !direct &&
            AlignedQrIo(m,n,n,false,false,UseSinglePanel(m,n,c.qrForm,false))?"true":"false")
        <<",\"compact_left_basis\":"<<(compact?"true":"false")
        <<",\"accurate_tail\":"<<(c.accurateTail?"true":"false")
        <<",\"refresh_side\":\""<<(!c.accurateTail?"none":rightRefresh?"right":"left")<<"\""
        <<",\"refresh_after\":"<<c.refreshAfter<<",\"refresh_digits\":"<<(c.accurateTail?projection_contract::kDigits:0)
        <<",\"refresh_radix\":"<<(c.accurateTail?projection_contract::kRadix:0)
        <<",\"refresh_digit_scale\":"<<(c.accurateTail?projection_contract::DigitScale(largeInput):0)
        <<",\"stage1_block\":"<<c.mpFp16Block<<",\"stage3_block\":"<<c.mpFp32Block
        <<",\"band_sweeps\":"<<c.band.passes<<",\"band_width\":"<<c.band.width
        <<",\"band_layout\":\""<<(c.band.growing?"grow":c.band.compact?"compact":"scan")<<"\""
        <<",\"compact_pair_cache\":"<<(SVD_COMPACT_PAIR_CACHE && c.skipUnchangedPairs && !c.useMicroFinish?"true":"false")
        <<",\"row_generations\":"<<(blocked_jacobi::UseRowGenerations(
            c.skipUnchangedPairs && !c.useMicroFinish,high.nb,c.sweeps)?"true":"false")
        <<",\"trim_refinement\":"<<(SVD_ENABLE_GRAM_REFINEMENT && SVD_TRIM_REFINEMENT && !c.useMicroFinish?"true":"false")
        <<",\"fused_skip\":"<<(SVD_FUSED_SKIP && c.skipUnchangedPairs && !c.useMicroFinish?"true":"false")
        <<",\"stage3_reuse_gram\":"<<(high.reuseGram && !c.useMicroFinish?"true":"false")
        <<",\"fused_output_scale\":"<<(c.useMicroFinish?"true":"false")
        <<",\"seed_reuse_output_norms\":"<<(SVD_REUSE_OUTPUT_NORMS && seed?"true":"false")
        <<",\"stage3_reuse_output_norms\":"<<(SVD_REUSE_OUTPUT_NORMS && !c.emitB && !c.useMicroFinish?"true":"false")
        <<",\"stage1_pair_schedule\":\""<<(seed?blocked_jacobi::PairScheduleName(seed->pairPlan):"none")<<"\""
           <<",\"stage3_pair_schedule\":\""<<(c.useMicroFinish?"aiv_ring":blocked_jacobi::PairScheduleName(high.pairPlan))<<"\""
        <<",\"stage3_joint_q\":"<<(!c.useMicroFinish && blocked_jacobi::JoinShortQ(
            high.nb/2,20,accumulateQ,false)?"true":"false")
        <<",\"seed_tol\":"<<c.mpFp16Tol<<",\"seed_max_sweeps\":"<<(seed?c.mpFp16MaxSweeps:0)
        <<",\"tolerance\":"<<c.tol<<",\"compute_u\":"<<(requested.computeU?"true":"false")
           <<",\"skip_unchanged_pairs\":"<<(c.skipUnchangedPairs && !c.useMicroFinish?"true":"false")
        <<",\"normalize_qj\":"<<(normalize?"true":"false")<<",\"q_layout\":\"thin_u\""
        <<",\"compute_vt\":"<<(requested.computeVt?"true":"false")
        <<",\"b_rows\":"<<(c.emitB?(requested.computeU?requested.rows:n):0)
        <<",\"device_resident\":true,\"cubeMathType\":0"
        <<",\"fixed_sweeps\":"<<(c.fixed?"true":"false")<<",\"runs\":[";
    std::vector<float> times;
    bool converged=true;
    for (int rep=0; rep<c.repeat; ++rep) {
        if(rep) {
            // A dies after the exact projection and its slot is reused.
            // Restore the immutable host input outside all device events.
            if(striped) a.Upload(input.data());
            qr1.Replan();
            basis.Replan();
        }
        // Plan all single-use GEMMs outside the timed region. One ordered ACL
        // stream releases each B/L ping-pong slot before its next writer.
        std::vector<std::unique_ptr<Step>> sequence;
        std::unique_ptr<RefreshProjection> refresh;
        std::unique_ptr<SquareStripeProjection> stripes;
        std::unique_ptr<TallRefresh> tall;
        size_t bytes=0;
        void *b=b0.ptr,*nextB=b1.ptr,*left=l0.ptr,*nextLeft=l1.ptr;
        void *accumulated=nullptr;
        for (int i=0; i<steps; ++i) {
            if(qrSeed && i==0) {
                // QR of R0^T supplies a full right basis. A*V is still
                // recomputed from the original scaled A using the full digit stack.
                tall=std::make_unique<TallRefresh>(a.ptr,left,b,w.ptr,rightBasis,unusedR.ptr,m,n,c.qrForm,
                    qr1.Scratch(),c.traceQr,direct,c.computeVt,original.ptr,packed,factor,rightInputT,
                                                  stacked,guarded,largeInput,columns,c.tsqrLeafRows,storage);
                bytes=tall->Workspace();
                sequence.emplace_back(nullptr);
                continue;
            }
            // A right refresh rebuilds the thin left basis. A left refresh
            // also needs L through the refresh step when U is not requested.
            const bool needLeft=rightRefresh ? c.computeU && i>=c.refreshAfter :
                                               c.computeU || i<c.refreshAfter;
            const bool accumulate=compact && i>=c.refreshAfter;
            void* leftSource=needLeft && !accumulate ? left : nullptr;
            if(striped) ring.CheckStep(i,b,leftSource,nextB,nextLeft);
            sequence.emplace_back(std::make_unique<Step>(m,n,b,(i || !seed)?b:seed->vt.ptr,
                w.ptr,q.ptr,nextB,leftSource,nextLeft,!rightRefresh && i+1==c.refreshAfter,basisT));
            if(accumulate) {
                void* dst=accumulated==z0.ptr?z1.ptr:z0.ptr;
                sequence.back()->Accumulate(q.ptr,accumulated,dst,n);
                accumulated=dst;
            }
            bytes=std::max(bytes,sequence.back()->Workspace());
            std::swap(b,nextB);
            if(leftSource) std::swap(left,nextLeft);
            if(striped) {
                // First B is dead immediately after project. Each following
                // B dies after back and can then receive the new left basis.
                nextB=ring.slots[SquareRing::B(i+2)]->ptr;
                nextLeft=b;
            }
            if (i+1==c.refreshAfter && rightRefresh) {
                tall=std::make_unique<TallRefresh>(a.ptr,left,b,w.ptr,rightBasis,unusedR.ptr,m,n,c.qrForm,
                    qr1.Scratch(),c.traceQr,direct,c.computeVt,original.ptr,packed,factor,rightInputT,
                                                  stacked,guarded,largeInput,columns,c.tsqrLeafRows,storage);
                bytes=std::max(bytes,tall->Workspace());
            } else if (i+1==c.refreshAfter && striped) {
                stripes=std::make_unique<SquareStripeProjection>(ring,a.ptr,left,b,n,largeInput);
                bytes=std::max(bytes,stripes->Workspace());
            } else if (i+1==c.refreshAfter) {
                refresh=std::make_unique<RefreshProjection>(a.ptr,left,b,m,n,0,false,false,largeInput,false,storage);
                bytes=std::max(bytes,refresh->Workspace());
            }
        }
        std::unique_ptr<Mm> finish, reconstruct, rightVectors;
        std::unique_ptr<TransposePlan> inputT,finishT;
        if(factor && c.computeVt && !polish) {
            // Right QR leaves V in rightBasis. With R=J diag(s) W^T,
            // the short-side vectors are W^T V^T (or V W for wide A).
            // W's storage is free after high, because no B_rot is requested.
            if(wide) rightVectors=std::make_unique<Mm>(rightBasis,high.vt.ptr,wideU.ptr,n,n,n,false,false,true,n,true);
            else rightVectors=std::make_unique<Mm>(high.vt.ptr,rightBasis,w.ptr,n,n,n,false,false,true,n,true);
            bytes=std::max(bytes,rightVectors->WorkspaceBytes());
        }
        if (wide) {
            inputT=std::make_unique<TransposePlan>(original.ptr,a.ptr,n,m);
            bytes=std::max(bytes,inputT->Workspace());
            // V^T = ordered * L^T. In the direct solve high.vt already
            // contains these rows. The short-side factor is always U^T.
            if (requested.computeVt && !direct)
                finish=std::make_unique<Mm>(ordered.ptr,left,u.ptr,n,m,n,false,false,true,n,true);
            if (requested.computeU && !factor) {
                finishT=std::make_unique<TransposePlan>(direct?ordered.ptr:high.vt.ptr,wideU.ptr,n,n);
                bytes=std::max(bytes,finishT->Workspace());
                if (c.emitB) reconstruct=std::make_unique<Mm>(wideU.ptr,a.ptr,bout.ptr,n,m,n,false,false,true);
            }
        } else if (direct && c.computeU) {
            finishT=std::make_unique<TransposePlan>(high.vt.ptr,u.ptr,n,m);
            bytes=std::max(bytes,finishT->Workspace());
        } else if (c.computeU) {
            finish=std::make_unique<Mm>(left,ordered.ptr,u.ptr,m,n,n,false,false,true,n,true);
            // W is dead after the last QR. Reuse it for diag(sigma)*Vt.
            if (c.emitB) reconstruct=std::make_unique<Mm>(u.ptr,w.ptr,bout.ptr,m,n,n,false,false,true);
        }
        if (finish) bytes=std::max(bytes,finish->WorkspaceBytes());
        if (reconstruct) bytes=std::max(bytes,reconstruct->WorkspaceBytes());
        Buffer workspace(std::max({bytes,qr1.Workspace(),basis.Workspace()}));
        qr1.Prepare();
        basis.Prepare();
        if (seed) seed->Prepare();
        if(!c.useMicroFinish) high.Prepare();
        for (Buffer* p : {&sortedDone,&vtDone,&scaleDone,&microDone,&rightDone,&tailDone})
            if (p->bytes) Check(aclrtMemset(p->ptr,p->bytes,0xff,p->bytes),"completion sentinel");
        Event begin,qrEnd,seedEnd,refreshEnd,highEnd,end;
        // With a QR seed the next stage starts at qrEnd. An intervening
        // empty event would leave the issue gap out of the stage totals.
        Event& lowEnd=seed?seedEnd:qrEnd;
        const auto start=std::chrono::steady_clock::now();
        begin.Record(stream);
        if (inputT) inputT->Run(stream,workspace.ptr);
        qr1.Run(stream,workspace.ptr);
        qrEnd.Record(stream);
        if (seed) {
            seed->Launch(stream,b0.ptr,nullptr,c.mpFp16MaxSweeps,c.mpFp16Tol,
                         false,nullptr,1,false,halfSeed && c.mpStage1Stop=="plateau",true,{0,0},seedAnti);
            lowEnd.Record(stream);
        }
        for (int i=0; i<steps; ++i) {
            if(sequence[i]) sequence[i]->Run(stream,workspace.ptr,basis,i-int(qrSeed));
            if (i+1==c.refreshAfter) {
                if (tall) tall->Run(stream,workspace.ptr,basis.NativeBasis(),basisSteps);
                else if(stripes) stripes->Run(stream,workspace.ptr);
                else refresh->Run(stream,workspace.ptr);
                refreshEnd.Record(stream);
            }
        }
        if(c.useMicroFinish) {
            // No post-refresh accumulator here. The Jacobi kernel initializes
            // I in UB and emits ordered Q^T directly for the final GEMM.
            Check(aclrtlaunch_mp_micro(1,stream,b,parallelTail?rawSigma.ptr:high.sigma.ptr,
                                       high.vt.ptr,ordered.ptr,microDone.ptr,64,parallelTail?1.f:scale,
                    c.tol,c.sweeps,polish && !parallelTail?2:0,1,nullptr),"AIV Jacobi finish");
        } else {
            high.Launch(stream,direct?tall->ProjectedTranspose():b,direct && accumulateQ?w.ptr:accumulated,
                        c.sweeps,c.tol,c.fixed,nullptr,c.mpDiagLocalSweeps,c.skipUnchangedPairs,false,!c.emitB,
                        c.band,finishAnti);
        }
        highEnd.Record(stream);
        if (sortedDone.bytes) {
            Check(aclrtlaunch_mp_q_reorder(40,stream,high.qout.ptr,ordered.ptr,high.order.ptr,
                                         n,n,n,sortedDone.ptr,normalize?1:0),"order Jacobi basis");
        }
        if (finish) finish->Run(stream,workspace.ptr);
        if (rightVectors) rightVectors->Run(stream,workspace.ptr);
        if(parallelTail) {
            ParallelTail64(stream,b,high.vt.ptr,ordered.ptr,microDone.ptr,
                           rawSigma.ptr,high.sigma.ptr,scale,tailDone.ptr,wide?nullptr:rightBasis,
                           wide?nullptr:w.ptr,wide?nullptr:rightDone.ptr);
        }
        // A wide input needs V*W. Every row depends on all the corrected
        // rows, and wideU can alias the R that supplied the corrections.
        if(polish && (wide || !parallelTail))
            RightProduct64(stream,wide?rightBasis:high.vt.ptr,wide?high.vt.ptr:rightBasis,
                           wide?wideU.ptr:w.ptr,rightDone.ptr);
        if (finishT) finishT->Run(stream,workspace.ptr);
        if (vtDone.bytes) {
            // The wide input transpose is regenerated at each repetition.
            // After projection, it can hold sigma V^T for reconstruction.
            void* scaled=wide?(reconstruct?a.ptr:bout.ptr):w.ptr;
            const int cols=requested.cols;
            Check(LaunchMpVlow(stream,9,n,cols,cols,0,scale,nullptr,nullptr,nullptr,nullptr,nullptr,
                              nullptr,nullptr,nullptr,vtDone.ptr,wide?u.ptr:high.vt.ptr,scaled,high.sigma.ptr),"scale Vt");
            if (reconstruct) reconstruct->Run(stream,workspace.ptr);
        }
        if (scaleDone.bytes) {
            Check(LaunchMpVlow(stream,5,c.emitB?(c.computeU?m:n):0,n,n,0,scale,nullptr,nullptr,nullptr,nullptr,
                               nullptr,nullptr,nullptr,nullptr,scaleDone.ptr,nullptr,nullptr,high.sigma.ptr,
                               c.computeU?bout.ptr:high.bout.ptr),"restore SVD scale");
        }
        end.Record(stream);
        Check(aclrtSynchronizeStream(stream),"triangular Jacobi");
        qr1.CheckCompletion();
        basis.CheckCompletion();
        if (refresh) refresh->CheckCompletion();
        if (stripes) stripes->CheckCompletion();
        const int panel=tall?tall->CheckCompletion():0;
        const auto s1=seed ? seed->Completion() : std::make_pair(0,false);
        int refined=0;
        const auto s3=c.useMicroFinish?MicroCompletion(microDone,c.sweeps,refined):high.Completion();
        if(refined && (!polish || parallelTail)) throw std::runtime_error("unexpected tail refinement");
        if(parallelTail) refined=CheckTail64(tailDone);
        if(polish) CheckRight64(rightDone);
        if(s3.first<=c.band.passes) throw std::runtime_error("missing unrestricted verification sweep");
        if (scaleDone.bytes) CheckMpVlowCompletion(scaleDone,0x564c5343,0,"output scale");
        if (sortedDone.bytes) {
            CheckSorted(sortedDone,n,normalize);
        }
        if (vtDone.bytes) CheckMpVlowCompletion(vtDone,0x564c5356,n,"sigma Vt");
        const auto wall=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        if (seed) seed->Export(c.output+"/stage1_profile.csv",rep,s1.first);
        if(!c.useMicroFinish) high.Export(c.output+"/stage3_profile.csv",rep,s3.first,c.band);
        converged=converged && s3.second;
        times.push_back(end.Since(begin));
        metrics<<(rep?",":"")<<"{\"stage1_qr1_ms\":"<<qrEnd.Since(begin)
            <<",\"stage1_seed_ms\":"<<(seed?lowEnd.Since(qrEnd):0.0f)
            <<",\"stage1_fp16_ms\":"<<(seed && halfSeed?lowEnd.Since(qrEnd):0.0f)
            <<",\"stage1_sweeps\":"<<s1.first
               <<",\"guarded_qr_status\":"<<panel
            <<",\"stage1_converged\":"<<(s1.second?"true":"false")<<",\"projections\":[";
        const Event* prev=&lowEnd;
        for (int i=0; i<steps; ++i) {
            if(!sequence[i]) {
                metrics<<"{\"step\":1,\"w_ms\":0,\"qr_ms\":0,\"update_ms\":0}";
                prev=&refreshEnd;
                continue;
            }
            auto& p=*sequence[i];
            metrics<<(i?",":"")<<"{\"step\":"<<i+1<<",\"w_ms\":"<<p.projected.Since(*prev)
                <<",\"qr_ms\":"<<p.factored.Since(p.projected)
                <<",\"update_ms\":"<<p.completed.Since(p.factored)<<"}";
            prev=i+1==c.refreshAfter ? &refreshEnd : &p.completed;
        }
        const Event& refreshStart=(qrSeed || !c.accurateTail)?lowEnd:sequence[c.refreshAfter-1]->completed;
        metrics<<"],\"refresh_ms\":"<<(c.accurateTail?refreshEnd.Since(refreshStart):0.0f);
        if(tall) tall->Timings(metrics,refreshStart,refreshEnd);
        metrics<<",\"stage2_ms\":"<<prev->Since(lowEnd)<<",\"stage3_fp32_ms\":"<<highEnd.Since(*prev)
            <<",\"stage3_sweeps\":"<<s3.first<<",\"stage3_converged\":"<<(s3.second?"true":"false")
            <<",\"refined_tail_rows\":"<<refined
            <<",\"stage3_finalize_ms\":"<<end.Since(highEnd)<<",\"total_stream_ms\":"<<times.back()
            <<",\"operator_wall_ms\":"<<wall<<"}";
        std::cout<<"run="<<rep<<" seed="<<s1.first<<" projections="<<steps<<" high="<<s3.first
                 <<" converged="<<s3.second<<" stream_ms="<<times.back()<<std::endl;
        if (!s3.second && !c.fixed) break;
    }
    metrics<<"],\"stream_ms\":[";
    for (size_t i=0; i<times.size(); ++i) metrics<<(i?",":"")<<times[i];
    metrics<<"],\"converged\":"<<(converged?"true":"false")<<"}\n";
    if (!metrics) throw std::runtime_error("mixed metrics write failed");
    SaveFinite(c.output+"/sigma.bin",high.sigma);
    if(requested.computeVt) SaveFinite(c.output+"/Vt.bin",wide?(direct?high.vt:u):(direct?ordered:factor?w:high.vt));
    else std::filesystem::remove(c.output+"/Vt.bin");
    if(c.emitB) SaveFinite(c.output+"/B_rot.bin",c.computeU?bout:high.bout);
    else std::filesystem::remove(c.output+"/B_rot.bin");
    if (requested.computeU) SaveFinite(c.output+"/Q.bin",wide?wideU:u);
    else std::filesystem::remove(c.output+"/Q.bin");
    std::vector<int32_t> order(n);
    std::iota(order.begin(),order.end(),0);
    if(c.computeU || c.computeVt) Write(c.output+"/Q_order.bin",order);
    else std::filesystem::remove(c.output+"/Q_order.bin");
    return converged || c.fixed ? 0 : 2;
}
