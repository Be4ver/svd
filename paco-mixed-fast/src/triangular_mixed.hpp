#pragma once
#include "mp_runner.hpp"
#include "mp_projection.hpp"
#include "tall_refresh.hpp"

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
    Event projected, factored, completed;
    Step(int m, int n, void* b, void* rightT, void* w, void* q, void* nextB,
         void* left, void* nextLeft, bool refresh)
        : project(b, rightT, w, n, n, n, false, false, true, n, true) {
        // A refresh replaces Q^T B by L_next^T A. Do not compute a discarded GEMM.
        if (!refresh) back=std::make_unique<Mm>(q,b,nextB,n,n,n,true,false,true);
        if (left) compose=std::make_unique<Mm>(left, q, nextLeft, m, n, n, false, false, true);
    }
    size_t Workspace() const {
        return std::max({project.WorkspaceBytes(), back ? back->WorkspaceBytes() : size_t{0},
                         compose ? compose->WorkspaceBytes() : size_t{0}});
    }
    void Run(aclrtStream stream, void* workspace, NativeHouseholderQr& qr, int index) {
        project.Run(stream, workspace);
        projected.Record(stream);
        qr.Run(stream, index);
        factored.Record(stream);
        if (back) back->Run(stream, workspace);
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
} // namespace triangular

static int RunTriangularSvd(const Config& c) {
    using namespace triangular;
    using toms25::Check;
    const int m=c.rows, n=c.cols, steps=c.projectionSteps;
    const bool rightRefresh=c.accurateTail && m>n;
    const size_t mn=static_cast<size_t>(m)*n, nn=static_cast<size_t>(n)*n;
    auto input=toms25::Read(c.input+"/A_batch.bin",mn);
    float scale=0;
    for (float value:input) {
        if (!std::isfinite(value)) throw std::runtime_error("nonfinite matrix input");
        scale=std::max(scale,std::abs(value));
    }
    // The existing device zero-case kernel produces thin orthonormal factors.
    if (scale==0.0f) return RunVlowMixed(c,&input);
    // Arbitrary division would perturb the FP32 input and its smallest
    // singular values before the compensated projection can see them.
    if(c.accurateTail) {
        int exponent=0;
        std::frexp(scale,&exponent);
        scale=std::ldexp(1.0f,std::min(127,exponent));
    }
    for (float& value:input) value/=scale;
    std::filesystem::create_directories(c.output);
    Runtime runtime(c.device);
    const auto stream=runtime.stream;
    if (Cores(c.device,ACL_DEV_ATTR_AICORE_CORE_NUM)!=20 ||
        Cores(c.device,ACL_DEV_ATTR_VECTOR_CORE_NUM)!=40)
        throw std::runtime_error("mixed requires 20 AIC / 40 AIV");
    Buffer a(mn*4), b0(nn*4), b1(nn*4), w(nn*4), q(nn*4), unusedR(nn*4);
    Buffer l0((c.computeU || (c.accurateTail && !rightRefresh))?mn*4:0), l1(l0.bytes);
    Buffer u(c.computeU?mn*4:0), bout(c.emitB?u.bytes:0);
    // The final row reorder follows the last basis QR / tall unrotate.
    Buffer ordered(c.computeU?nn*4:0,&unusedR), sortedDone(c.computeU?40*8*4:0);
    Buffer vtDone(c.computeU && c.emitB?40*64:0), scaleDone(40*64);
    a.Upload(input.data());
    NativeHouseholderQr qr1(a.ptr,rightRefresh?nullptr:l0.ptr,b0.ptr,m,n,n);
    // QR1 has finished before any basis QR. Their completion records and
    // descriptors stay distinct. Only the four large QR matrices are shared.
    NativeHouseholderQr basis(w.ptr,q.ptr,unusedR.ptr,n,n,n,steps+int(rightRefresh),&qr1);
    // W and Z are dead during either Jacobi launch. The seed's Vt is read
    // by the first GEMM before the first Z write. The final Vt lives in Z
    // until download. W may then be reused for U * diag(sigma) * Vt.
    JacobiStage high(n,n,c.mpFp32Block,false,c.computeU,nullptr,false,c.skipUnchangedPairs,
                     c.sweeps,c.profileStage3,c.computeVt,c.pairSchedule,&w,&q);
    const bool halfSeed = c.precision=="mixed";
    std::unique_ptr<JacobiStage> seed;
    if (!c.omitSeed)
        seed=std::make_unique<JacobiStage>(n,n,c.mpFp16Block,halfSeed,false,&high,false,false,
                                          c.mpFp16MaxSweeps,c.profileStage3,true,c.pairSchedule,&w,&q);
    const bool normalize=c.computeU && c.mpFinalQNormalize!="off";
    std::ofstream metrics(c.output+"/metrics.json");
    metrics<<std::setprecision(9)<<"{\"precision\":\""<<c.precision<<"\",\"algorithm\":\"triangular_vlow\""
        <<",\"seed_precision\":\""<<(c.omitSeed?"none":halfSeed?"fp16":"fp32")<<"\""
        <<",\"rows\":"<<m<<",\"cols\":"<<n<<",\"batch\":1,\"input_scale\":"<<scale
        <<",\"qr1_precision\":\"fp32\",\"projection_steps\":"<<steps
        <<",\"accurate_tail\":"<<(c.accurateTail?"true":"false")
        <<",\"refresh_side\":\""<<(!c.accurateTail?"none":rightRefresh?"right":"left")<<"\""
        <<",\"refresh_after\":"<<c.refreshAfter<<",\"refresh_digits\":"<<(c.accurateTail?projection_contract::kDigits:0)
        <<",\"stage1_block\":"<<c.mpFp16Block<<",\"stage3_block\":"<<c.mpFp32Block
        <<",\"stage1_pair_schedule\":\""<<(seed?blocked_jacobi::PairScheduleName(seed->pairPlan):"none")<<"\""
        <<",\"stage3_pair_schedule\":\""<<blocked_jacobi::PairScheduleName(high.pairPlan)<<"\""
        <<",\"seed_tol\":"<<c.mpFp16Tol<<",\"seed_max_sweeps\":"<<(seed?c.mpFp16MaxSweeps:0)
        <<",\"tolerance\":"<<c.tol<<",\"compute_u\":"<<(c.computeU?"true":"false")
        <<",\"skip_unchanged_pairs\":"<<(c.skipUnchangedPairs?"true":"false")
        <<",\"normalize_qj\":"<<(normalize?"true":"false")<<",\"q_layout\":\"thin_u\""
        <<",\"compute_vt\":"<<(c.computeVt?"true":"false")<<",\"b_rows\":"<<(c.emitB?(c.computeU?m:n):0)<<",\"device_resident\":true,\"cubeMathType\":0"
        <<",\"fixed_sweeps\":"<<(c.fixed?"true":"false")<<",\"runs\":[";
    std::vector<float> times;
    bool converged=true;
    for (int rep=0; rep<c.repeat; ++rep) {
        // Plan all single-use GEMMs outside the timed region. One ordered ACL
        // stream releases each B/L ping-pong slot before its next writer.
        std::vector<std::unique_ptr<Step>> sequence;
        std::unique_ptr<RefreshProjection> refresh;
        std::unique_ptr<TallRefresh> tall;
        size_t bytes=0;
        void *b=b0.ptr,*nextB=b1.ptr,*left=l0.ptr,*nextLeft=l1.ptr;
        for (int i=0; i<steps; ++i) {
            // A right refresh rebuilds the thin left basis. A left refresh
            // also needs L through the refresh step when U is not requested.
            const bool needLeft=rightRefresh ? c.computeU && i>=c.refreshAfter :
                                               c.computeU || i<c.refreshAfter;
            void* leftSource=needLeft ? left : nullptr;
            sequence.emplace_back(std::make_unique<Step>(m,n,b,(i || !seed)?b:seed->vt.ptr,
                w.ptr,q.ptr,nextB,leftSource,nextLeft,!rightRefresh && i+1==c.refreshAfter));
            bytes=std::max(bytes,sequence.back()->Workspace());
            std::swap(b,nextB);
            std::swap(left,nextLeft);
            if (i+1==c.refreshAfter && rightRefresh) {
                tall=std::make_unique<TallRefresh>(a.ptr,left,b,w.ptr,q.ptr,unusedR.ptr,m,n);
                bytes=std::max(bytes,tall->Workspace());
            } else if (i+1==c.refreshAfter) {
                refresh=std::make_unique<RefreshProjection>(a.ptr,left,b,m,n);
                bytes=std::max(bytes,refresh->Workspace());
            }
        }
        std::unique_ptr<Mm> finish, reconstruct;
        if (c.computeU) {
            finish=std::make_unique<Mm>(left,ordered.ptr,u.ptr,m,n,n,false,false,true,n,true);
            // W is dead after the last QR. Reuse it for diag(sigma)*Vt.
            if (c.emitB) reconstruct=std::make_unique<Mm>(u.ptr,w.ptr,bout.ptr,m,n,n,false,false,true);
            bytes=std::max({bytes,finish->WorkspaceBytes(),reconstruct?reconstruct->WorkspaceBytes():size_t{0}});
        }
        Buffer workspace(bytes);
        qr1.Prepare();
        basis.Prepare();
        if (seed) seed->Prepare();
        high.Prepare();
        for (Buffer* p : {&sortedDone,&vtDone,&scaleDone})
            if (p->bytes) Check(aclrtMemset(p->ptr,p->bytes,0xff,p->bytes),"completion sentinel");
        Event begin,qrEnd,lowEnd,refreshEnd,highEnd,end;
        const auto start=std::chrono::steady_clock::now();
        begin.Record(stream);
        qr1.Run(stream);
        qrEnd.Record(stream);
        if (seed)
            seed->Launch(stream,b0.ptr,nullptr,c.mpFp16MaxSweeps,c.mpFp16Tol,
                         false,nullptr,1,false,halfSeed && c.mpStage1Stop=="plateau");
        lowEnd.Record(stream);
        for (int i=0; i<steps; ++i) {
            sequence[i]->Run(stream,workspace.ptr,basis,i);
            if (i+1==c.refreshAfter) {
                if (tall) tall->Run(stream,workspace.ptr,basis,steps);
                else refresh->Run(stream,workspace.ptr);
                refreshEnd.Record(stream);
            }
        }
        high.Launch(stream,b,nullptr,c.sweeps,c.tol,c.fixed,nullptr,c.mpDiagLocalSweeps,c.skipUnchangedPairs);
        highEnd.Record(stream);
        if (c.computeU) {
            Check(aclrtlaunch_mp_q_reorder(40,stream,high.qout.ptr,ordered.ptr,high.order.ptr,
                                         n,n,n,sortedDone.ptr,normalize?1:0),"order Jacobi basis");
            finish->Run(stream,workspace.ptr);
        }
        if (reconstruct) {
            Check(LaunchMpVlow(stream,9,n,n,n,0,scale,nullptr,nullptr,nullptr,nullptr,nullptr,
                nullptr,nullptr,nullptr,vtDone.ptr,high.vt.ptr,w.ptr,high.sigma.ptr),"scale Vt");
            reconstruct->Run(stream,workspace.ptr);
        }
        Check(LaunchMpVlow(stream,5,c.emitB?(c.computeU?m:n):0,n,n,0,scale,nullptr,nullptr,nullptr,nullptr,
            nullptr,nullptr,nullptr,nullptr,scaleDone.ptr,nullptr,nullptr,high.sigma.ptr,
            c.computeU?bout.ptr:high.bout.ptr),"restore SVD scale");
        end.Record(stream);
        Check(aclrtSynchronizeStream(stream),"triangular Jacobi");
        qr1.CheckCompletion();
        basis.CheckCompletion();
        if (refresh) refresh->CheckCompletion();
        if (tall) tall->CheckCompletion();
        const auto s1=seed ? seed->Completion() : std::make_pair(0,false);
        const auto s3=high.Completion();
        CheckMpVlowCompletion(scaleDone,0x564c5343,0,"output scale");
        if (c.computeU) {
            CheckSorted(sortedDone,n,normalize);
            if (c.emitB) CheckMpVlowCompletion(vtDone,0x564c5356,n,"sigma Vt");
        }
        const auto wall=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        if (seed) seed->Export(c.output+"/stage1_profile.csv",rep,s1.first);
        high.Export(c.output+"/stage3_profile.csv",rep,s3.first);
        converged=converged && s3.second;
        times.push_back(end.Since(begin));
        metrics<<(rep?",":"")<<"{\"stage1_qr1_ms\":"<<qrEnd.Since(begin)
            <<",\"stage1_seed_ms\":"<<(seed?lowEnd.Since(qrEnd):0.0f)
            <<",\"stage1_fp16_ms\":"<<(halfSeed?lowEnd.Since(qrEnd):0.0f)
            <<",\"stage1_sweeps\":"<<s1.first
            <<",\"stage1_converged\":"<<(s1.second?"true":"false")<<",\"projections\":[";
        const Event* prev=&lowEnd;
        for (int i=0; i<steps; ++i) {
            auto& p=*sequence[i];
            metrics<<(i?",":"")<<"{\"step\":"<<i+1<<",\"w_ms\":"<<p.projected.Since(*prev)
                <<",\"qr_ms\":"<<p.factored.Since(p.projected)
                <<",\"update_ms\":"<<p.completed.Since(p.factored)<<"}";
            prev=i+1==c.refreshAfter ? &refreshEnd : &p.completed;
        }
        metrics<<"],\"refresh_ms\":"<<(c.accurateTail?refreshEnd.Since(sequence[c.refreshAfter-1]->completed):0.0f)
            <<",\"stage2_ms\":"<<prev->Since(lowEnd)<<",\"stage3_fp32_ms\":"<<highEnd.Since(*prev)
            <<",\"stage3_sweeps\":"<<s3.first<<",\"stage3_converged\":"<<(s3.second?"true":"false")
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
    if(c.computeVt) SaveFinite(c.output+"/Vt.bin",high.vt);
    else std::filesystem::remove(c.output+"/Vt.bin");
    if(c.emitB) SaveFinite(c.output+"/B_rot.bin",c.computeU?bout:high.bout);
    else std::filesystem::remove(c.output+"/B_rot.bin");
    if (c.computeU) SaveFinite(c.output+"/Q.bin",u);
    else std::filesystem::remove(c.output+"/Q.bin");
    std::vector<int32_t> order(n);
    std::iota(order.begin(),order.end(),0);
    if(c.computeU || c.computeVt) Write(c.output+"/Q_order.bin",order);
    else std::filesystem::remove(c.output+"/Q_order.bin");
    return converged || c.fixed ? 0 : 2;
}
