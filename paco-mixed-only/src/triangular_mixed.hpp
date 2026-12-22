#pragma once
#include "mp_runner.hpp"
#include "mp_projection.hpp"
#include "tall_refresh.hpp"
#include "svd_output.hpp"
#include "mp_basis_product.hpp"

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

struct Step {
    BasisMultiply project;
    std::unique_ptr<Mm> back, compose;
    std::unique_ptr<TransposePlan> initial;
    Event projected, factored, completed;
    Step(int m, int n, void* b, void* rightT, void* w, void* q, void* nextB,
         void* left, void* nextLeft, bool refresh, bool inputT, BasisProduct mode, bool first, const StageStorage* storage)
        // A row-major rightT * B^T stores the mathematical B * rightT^T
        // directly in column-major order for a destructive basis QR.
        : project(b,rightT,w,n,inputT,mode,first,storage) {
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
inline void ParallelTail64(aclrtStream stream,int k,void* r,void* wt,void* jt,void* state,
                           void* raw,void* sigma,float scale,void* done,
                           void* basis=nullptr,void* product=nullptr,void* rightDone=nullptr) {
    toms25::Check(LaunchMpVlow(stream,12,64,64,k,basis?1:0,scale,wt,basis,jt,state,rightDone,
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
    const int m=c.rows, k=c.cols;
    const auto layoutPlan=PlanRectangular(m,k);
    const int n=layoutPlan.width;
    auto input=toms25::Read(c.input+"/A_batch.bin",size_t(m)*k);
    float mag=0;
    for(float v:input){
        if(!std::isfinite(v)) throw std::runtime_error("nonfinite matrix input");
        mag=std::max(mag,std::abs(v));
    }
    if(mag==0) return ZeroInput(requested);
    const bool largeInput=mag>0x1p127f;
    int exponent=0;
    std::frexp(mag,&exponent);
    const float scale=std::ldexp(1.f,std::min(127,exponent));
    for(float& v:input) v/=scale;
    double seedScore=-1,policyMs=0;
    AdaptivePlan decision;
    const bool tune=c.adaptive && k>=512 && !layoutPlan.qrSeed;
    if(tune) {
        const auto start=std::chrono::steady_clock::now();
        decision=SelectAdaptive(input.data(),m,k,wide);
        seedScore=decision.score;
        if(!c.manualSteps) c.projectionSteps=decision.steps;
        if(!c.manualProduct) c.basisProduct=decision.product;
        if(!c.fixedSeed) c.mpFp16MaxSweeps=decision.cap;
        policyMs=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
    }
    const int steps=c.projectionSteps;
    const bool rightRefresh=m>n;
    const bool factor=rightRefresh && (c.tallFinal=="factor" || c.tallFinal=="polish");
    const bool persistV=factor && c.computeVt && c.refreshAfter<steps;
    const bool polish=factor && c.tallFinal=="polish" && c.computeVt;
    const bool parallelTail=polish && SVD_PARALLEL_TAIL;
    // The fused tall product owns rows 56..63 on lanes 32..39. If
    // K<64, the corrected rows have different owners. Publish them all
    // before the separate product, as for a wide solve.
    const bool fuseRight=parallelTail && !wide && k==n;
    const bool packed=rightRefresh && c.tallProduct=="packed";
    constexpr bool columns=false,stacked=false;
    const bool guarded=rightRefresh && c.tallQr=="guarded";
    // Refinement uses the 64x64 Jacobi transform in UB, even if the user
    // requested only the short-side vectors. Never form the long Q for it.
    const bool accumulateQ=(c.computeU || polish);
    const bool qrSeed=rightRefresh && c.refreshAfter==1 && c.tallSeed=="qr";
    const auto product=PlanBasis(c.basisProduct,k,qrSeed);
    const bool sortRows=OrderInputRows(c.rowOrder);
    const bool compact=CompactBasis(c.computeU,true,steps,c.refreshAfter,rightRefresh,
                                    c.leftBasis=="compact",c.leftBasis=="direct");
    const bool wantThin=(!rightRefresh || c.computeU)
        && UseThinQ(m,n,c.qrForm);
    const size_t mn=static_cast<size_t>(m)*n, nn=static_cast<size_t>(n)*n;
    if(!c.adaptive && c.autoSeed && !qrSeed && k>=1024 && k<=4096 &&
       product==BasisProduct::Fp32 && steps==(k<2048?3:4)) {
        const auto start=std::chrono::steady_clock::now();
        c.mpFp16MaxSweeps=SeedSweeps(input.data(),m,k,wide,seedScore);
        c.fixedSeed=true;
        policyMs=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
    }
    if(k<n) {
        // [A 0] for tall input, [A; 0] before the device transpose for
        // wide input. Move back to front so unread rows remain intact.
        input.resize(mn,0.f);
        if(!wide) for(int i=m-1;i>=0;--i) {
            auto row=input.begin()+size_t(i)*n;
            if(i) std::copy_backward(input.begin()+size_t(i)*k,input.begin()+size_t(i+1)*k,row+k);
            std::fill(row+k,row+n,0.f);
        }
    }
    Runtime runtime(c.device);
    const auto stream=runtime.stream;
    if (Cores(c.device,ACL_DEV_ATTR_AICORE_CORE_NUM)!=20 ||
        Cores(c.device,ACL_DEV_ATTR_VECTOR_CORE_NUM)!=40)
        throw std::runtime_error("mixed requires 20 AIC / 40 AIV");
    if(m==n && MicroOrder(n)) return RunSmall(c,input,scale,stream,sortRows);
    Buffer a(mn*4), b0(nn*4), b1(nn*4);
    const bool share=SVD_REUSE_STAGE_STORAGE && c.preset=="aspect";
    const auto layout=
                      share?StageStorageLayout::ForSolve(m,n,packed,stacked,columns,false)
                           :StageStorageLayout{};
    StageStorage slots(layout,nullptr,nullptr);
    const StageStorage* storage=share?&slots:nullptr;
    // No W or basis Q survives an exact square refresh. During each
    // QR, packed rectangles use the suffix of these same allocations.
    Buffer w(nn*4,nullptr),q(nn*4,nullptr);
    const bool privateR=!share || compact || c.useMicroFinish || (rightRefresh && !factor);
    Buffer unusedR(privateR?nn*4:0);
    // V is needed after the final left iteration only for the short-side
    // output. In this case the shared Q slot is free for the final W^T,
    // so retaining V costs no additional n-by-n allocation.
    Buffer savedV(persistV?nn*4:0);
    void* const rightBasis=persistV?savedV.ptr:q.ptr;
    Buffer original(wide?mn*4:0);
    Buffer l0((c.computeU || (!rightRefresh))?mn*4:0,nullptr);
    Buffer l1(rightRefresh && (compact || steps==c.refreshAfter)?0:l0.bytes,nullptr);
    // The refresh consumes its R before Z accumulation. The row reordering
    // reuses this slot only after Jacobi has finished consuming the seed.
    Buffer z0(compact?nn*4:0,&unusedR),z1(compact && steps>c.refreshAfter+1?nn*4:0);
    // The partial sums are dead by the time the final Jacobi copies Q.
    // mp_q_reorder consumes Q before the final GEMM overwrites these
    // bytes with U (or with the long V^T in a transposed solve).
    Buffer u(c.computeU?mn*4:0,share?&slots.partial:nullptr);
    // After the last Jacobi launch, neither ping-pong matrix is live.
    Buffer wideU(wide && requested.computeU?nn*4:0,&b0);
    // The final row reorder follows the last basis QR / tall unrotate.
    Buffer ordered(accumulateQ?nn*4:0,privateR?&unusedR:&b1);
    Buffer sortedDone(accumulateQ && !c.useMicroFinish?40*8*4:0),microDone(c.useMicroFinish?32:0);
    Buffer rightDone(polish?40*64:0);
    // Refinement needs normalized singular values. Only its read-only
    // input and the nine status lines survive to the extra AIV work.
    Buffer tailDone(parallelTail?9*64:0),rawSigma(parallelTail?64*4:0);
    Buffer scaleDone(c.useMicroFinish?0:40*64);
    (wide?original:a).Upload(input.data());
    TallQr qr1(a.ptr,rightRefresh?nullptr:l0.ptr,b0.ptr,m,n,nullptr,sortRows,c.qrForm,0,
               false,false,0,storage);
    // QR1 has finished before any basis QR. Their completion records and
    // descriptors stay distinct. Only the four large QR matrices are shared.
    const int basisSteps=steps-int(qrSeed);
    const bool basisT=TransposedBasis(c.qrForm);
    void* rightInputT=rightRefresh && basisT ?
        (RightInputIndex(c.refreshAfter,qrSeed)?b1.ptr:b0.ptr) : nullptr;
    TallQr basis(w.ptr,q.ptr,n,basisSteps+int(rightRefresh),qr1.Scratch(),c.qrForm,basisT,
                 rightInputT,savedV.ptr,0,storage,nullptr);
    // W and Z are dead during either Jacobi launch. The seed's Vt is read
    // by the first GEMM before the first Z write. The final Vt lives in Z
    // until download. W may then be reused for U * diag(sigma) * Vt.
    const Buffer* normStore=&w;
    JacobiStage high(n,n,c.mpFp32Block,false,accumulateQ,nullptr,false,c.skipUnchangedPairs,
                     c.sweeps,false,c.computeVt,c.pairSchedule,normStore,
                     (factor && !persistV)?nullptr:(&q),storage,false);
    const bool halfSeed = c.precision=="mixed";
    const bool seedAnti=blocked_jacobi::UseAntiOrder(c.pairOrder,true);
    const bool finishAnti=blocked_jacobi::UseAntiOrder(c.pairOrder,false);
    std::unique_ptr<JacobiStage> seed;
    // With no FP16 seed the first projection is R0 * R0^T. Keep all
    // orthogonal iterations, the compensated refresh and the FP32 stop test.
    if (!qrSeed && c.mpFp16MaxSweeps>0)
        seed=std::make_unique<JacobiStage>(n,n,c.mpFp16Block,halfSeed,false,&high,false,false,
                                          c.mpFp16MaxSweeps,false,true,c.pairSchedule,normStore,&q,nullptr,false);
    const bool normalize=accumulateQ && c.mpFinalQNormalize!="off";
    std::ofstream metrics(c.output+"/metrics.json");
    metrics<<std::setprecision(9)<<"{\"precision\":\""<<c.precision<<"\",\"algorithm\":\"triangular_vlow\""
        <<",\"normalize_qj\":"<<(normalize?"true":"false")<<",\"q_layout\":\"thin_u\""
        <<",\"compute_vt\":"<<(requested.computeVt?"true":"false")
        <<",\"compute_u\":"<<(requested.computeU?"true":"false") <<",\"micro_finish\":"<<(c.useMicroFinish?"true":"false")
        <<",\"logical_k\":"<<k<<",\"working_k\":"<<n
        <<",\"plan\":\""<<(c.adaptive?"adaptive":"legacy")<<"\""
        <<",\"plan_reason\":\""<<decision.reason<<"\""
        <<",\"sample_max_cos\":"<<decision.maxCos<<",\"sample_small\":"<<decision.small
        <<",\"fp16_mode\":\""<<(tune && !c.fixedSeed?"adaptive":c.autoSeed?"auto":c.fixedSeed?"fixed":"default")<<"\""
        <<",\"fp16_score\":"<<seedScore<<",\"fp16_policy_ms\":"<<policyMs
        <<",\"fp16_cap\":"<<(seed?c.mpFp16MaxSweeps:0)
        <<",\"basis_steps\":"<<(qrSeed?0:steps)
        <<",\"basis_requested\":\""<<BasisName(c.basisProduct)<<"\""
        <<",\"basis_product\":\""<<(qrSeed?"none":BasisName(product))<<"\""
        <<",\"qr_seed\":"<<(qrSeed?"true":"false")<<",\"direct_factor\":"<<(factor?"true":"false")
        <<",\"packed_projection\":"<<(packed?"true":"false")
        <<",\"band_passes\":"<<c.band.passes<<",\"band_width\":"<<c.band.width
        <<",\"device_resident\":true,\"cubeMathType\":0"
        <<",\"fixed_sweeps\":"<<(c.fixed?"true":"false")<<",\"runs\":[";
    std::vector<float> times;
    bool converged=true;
    int actualSeed=0;
    for (int rep=0; rep<c.repeat; ++rep) {
        if(rep) {
            qr1.Replan();
            basis.Replan();
        }
        // Plan all single-use GEMMs outside the timed region. One ordered ACL
        // stream releases each B/L ping-pong slot before its next writer.
        std::vector<std::unique_ptr<Step>> sequence;
        std::unique_ptr<RefreshProjection> refresh;
        std::unique_ptr<TallRefresh> tall;
        size_t bytes=0;
        void *b=b0.ptr,*nextB=b1.ptr,*left=l0.ptr,*nextLeft=l1.ptr;
        void *accumulated=nullptr;
        for (int i=0; i<steps; ++i) {
            if(qrSeed && i==0) {
                // QR of R0^T supplies a full right basis. A*V is still
                // recomputed from the original scaled A using the full digit stack.
                tall=std::make_unique<TallRefresh>(a.ptr,left,b,w.ptr,rightBasis,unusedR.ptr,m,n,c.qrForm,
                    qr1.Scratch(),c.traceQr,false,c.computeVt,original.ptr,packed,factor,rightInputT,
                                                  stacked,guarded,largeInput,columns,0,storage);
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
            sequence.emplace_back(std::make_unique<Step>(m,n,b,(i || !seed)?b:seed->vt.ptr,
                w.ptr,q.ptr,nextB,leftSource,nextLeft,!rightRefresh && i+1==c.refreshAfter,basisT,
                BasisAt(product,i,steps),i==0,storage));
            if(accumulate) {
                void* dst=accumulated==z0.ptr?z1.ptr:z0.ptr;
                sequence.back()->Accumulate(q.ptr,accumulated,dst,n);
                accumulated=dst;
            }
            bytes=std::max(bytes,sequence.back()->Workspace());
            std::swap(b,nextB);
            if(leftSource) std::swap(left,nextLeft);
            if (i+1==c.refreshAfter && rightRefresh) {
                tall=std::make_unique<TallRefresh>(a.ptr,left,b,w.ptr,rightBasis,unusedR.ptr,m,n,c.qrForm,
                    qr1.Scratch(),c.traceQr,false,c.computeVt,original.ptr,packed,factor,rightInputT,
                                                  stacked,guarded,largeInput,columns,0,storage);
                bytes=std::max(bytes,tall->Workspace());
            } else if (i+1==c.refreshAfter) {
                refresh=std::make_unique<RefreshProjection>(a.ptr,left,b,m,n,0,false,false,largeInput,false,storage);
                bytes=std::max(bytes,refresh->Workspace());
            }
        }
        std::unique_ptr<Mm> finish, rightVectors;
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
            if (requested.computeVt)
                finish=std::make_unique<Mm>(ordered.ptr,left,u.ptr,n,m,n,false,false,true,n,true);
            if (requested.computeU && !factor) {
                finishT=std::make_unique<TransposePlan>(high.vt.ptr,wideU.ptr,n,n);
                bytes=std::max(bytes,finishT->Workspace());
            }
        } else if (c.computeU) {
            finish=std::make_unique<Mm>(left,ordered.ptr,u.ptr,m,n,n,false,false,true,n,true);
        }
        if (finish) bytes=std::max(bytes,finish->WorkspaceBytes());
        Buffer workspace(std::max({bytes,qr1.Workspace(),basis.Workspace()}));
        qr1.Prepare();
        basis.Prepare();
        if (seed) seed->Prepare();
        if(!c.useMicroFinish) high.Prepare();
        for (Buffer* p : {&sortedDone,&scaleDone,&microDone,&rightDone,&tailDone})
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
                         c.fixedSeed,nullptr,1,false,true,true,{0,0},seedAnti);
            lowEnd.Record(stream);
        }
        for (int i=0; i<steps; ++i) {
            if(sequence[i]) sequence[i]->Run(stream,workspace.ptr,basis,i-int(qrSeed));
            if (i+1==c.refreshAfter) {
                if (tall) tall->Run(stream,workspace.ptr,basis.NativeBasis(),basisSteps);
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
            high.Launch(stream,b,accumulated,
                        c.sweeps,c.tol,c.fixed,nullptr,c.mpDiagLocalSweeps,c.skipUnchangedPairs,false,true,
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
            ParallelTail64(stream,k,b,high.vt.ptr,ordered.ptr,microDone.ptr,
                           rawSigma.ptr,high.sigma.ptr,scale,tailDone.ptr,fuseRight?rightBasis:nullptr,
                           fuseRight?w.ptr:nullptr,fuseRight?rightDone.ptr:nullptr);
        }
        // A wide input needs V*W. Every row depends on all the corrected
        // rows, and wideU can alias the R that supplied the corrections.
        if(polish && !fuseRight)
            RightProduct64(stream,wide?rightBasis:high.vt.ptr,wide?high.vt.ptr:rightBasis,
                           wide?wideU.ptr:w.ptr,rightDone.ptr);
        if (finishT) finishT->Run(stream,workspace.ptr);
        if (scaleDone.bytes) {
            Check(LaunchMpVlow(stream,5,0,n,n,0,scale,nullptr,nullptr,nullptr,nullptr,
                               nullptr,nullptr,nullptr,nullptr,scaleDone.ptr,nullptr,nullptr,high.sigma.ptr,
                               nullptr),"restore SVD scale");
        }
        end.Record(stream);
        Check(aclrtSynchronizeStream(stream),"triangular Jacobi");
        qr1.CheckCompletion();
        basis.CheckCompletion();
        if (refresh) refresh->CheckCompletion();
        const int panel=tall?tall->CheckCompletion():0;
        int seedActive=0;
        const auto s1=seed ? seed->Completion(&seedActive) : std::make_pair(0,false);
        actualSeed=s1.first;
        if(seed && c.fixedSeed && s1.first!=c.mpFp16MaxSweeps)
            throw std::runtime_error("FP16 sweep count mismatch");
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
        const auto wall=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        converged=converged && s3.second;
        times.push_back(end.Since(begin));
        metrics<<(rep?",":"")<<"{\"stage1_qr1_ms\":"<<qrEnd.Since(begin)
            <<",\"stage1_seed_ms\":"<<(seed?lowEnd.Since(qrEnd):0.0f)
            <<",\"stage1_fp16_ms\":"<<(seed && halfSeed?lowEnd.Since(qrEnd):0.0f)
            <<",\"stage1_active_pairs\":"<<seedActive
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
            metrics<<(i?",":"")<<"{\"step\":"<<i+1<<",\"product\":\""<<BasisName(BasisAt(product,i,steps))
                       <<"\",\"w_ms\":"<<p.projected.Since(*prev);
            p.project.Timings(metrics,*prev,p.projected);
            metrics<<",\"qr_ms\":"<<p.factored.Since(p.projected)
                <<",\"update_ms\":"<<p.completed.Since(p.factored)<<"}";
            prev=i+1==c.refreshAfter ? &refreshEnd : &p.completed;
        }
        const Event& refreshStart=(qrSeed)?lowEnd:sequence[c.refreshAfter-1]->completed;
        metrics<<"],\"refresh_ms\":"<<(refreshEnd.Since(refreshStart));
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
    metrics<<"],\"converged\":"<<(converged?"true":"false");
    const Buffer* shortSide=c.computeVt?(wide?&wideU:(factor?&w:&high.vt)):nullptr;
    metrics<<",\"fp16_sweeps\":"<<actualSeed;
    SaveOutputs(c.output,high.sigma,shortSide,c.computeU?&u:nullptr,m,k,n,wide,stream,metrics);
    metrics<<"}\n";
    if(!metrics) throw std::runtime_error("mixed metrics write failed");
    return converged || c.fixed ? 0 : 2;
}
