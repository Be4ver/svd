#pragma once
#include "mp_mm.hpp"
#include "mp_stage_storage.hpp"
#include "pair_version_cache.hpp"
#include "pair_schedule_policy.hpp"
#include "gram_diagonal_policy.hpp"
#include "rank_output_policy.hpp"
#include "band_start.hpp"
#include "aclrtlaunch_mp_q_reorder.h"
#include "aclrtlaunch_mp_vlow.h"
#include "mp_native_qr.hpp"
#include "mp_half_qr.hpp"

namespace toms25 {
// Stage scratch may be shared across ordered launches. Per-stage outputs,
// status and watchdog signals remain live until host verification.
struct JacobiStage {
    int m,n,block,nb,rp,cp,profileSweeps;
    bool half,computeQ,skipUnchangedPairs,profileStage3;
    blocked_jacobi::PairSchedule pairPlan;
    int scratchCount;
    bool reuseGram;
    std::shared_ptr<Buffer> matrix,gram,rotations,flags,scales,q;
    Buffer status,sync,bout,sigma,vt,qout,order;
    static std::shared_ptr<Buffer> Scratch(size_t bytes,const std::shared_ptr<Buffer>& reuse={},
                                           const Buffer* shared=nullptr) {
        if(reuse && reuse->bytes>=bytes) return reuse;
        return std::make_shared<Buffer>(bytes,shared);
    }
    JacobiStage(int rows,int cols,int b,bool fp16,bool cq,JacobiStage* reuse=nullptr,bool reserveQ=false,
                bool skipPairs=false,int skipStatsSweeps=0,bool profile=false,bool wantVt=true,
                blocked_jacobi::PairSchedule schedule=blocked_jacobi::PairSchedule::Auto,
                const Buffer* reuseB=nullptr,const Buffer* reuseVt=nullptr,
                const triangular::StageStorage* storage=nullptr,bool normOnly=false):
        m(rows),n(cols),block(b),nb(std::max(2,((rows+b-1)/b+1)/2*2)),rp(nb*b),cp((cols+31)/32*32),profileSweeps(skipStatsSweeps),
        half(fp16),computeQ(cq),skipUnchangedPairs(skipPairs),profileStage3(profile),
        pairPlan(blocked_jacobi::ChoosePairSchedule(schedule,nb/2,20,true,fp16)),
        scratchCount(blocked_jacobi::PairScratchCount(nb/2,20,pairPlan==blocked_jacobi::PairSchedule::Balanced)),
        reuseGram(blocked_jacobi::UseGramDiagonal(skipPairs,fp16,b,cp,nb)),
        matrix(Scratch(static_cast<size_t>(rp)*cp*(fp16?2:4),reuse?reuse->matrix:nullptr,
                       storage?&storage->Matrix():nullptr)),
        gram(Scratch(static_cast<size_t>(scratchCount*4+(reuseGram?nb:0))*b*b*4,reuse?reuse->gram:nullptr)),
        rotations(Scratch(static_cast<size_t>(scratchCount)*4*b*b*4*((cq||reserveQ)?2:1),reuse?reuse->rotations:nullptr)),
        flags(Scratch(static_cast<size_t>(scratchCount)*8*4,reuse?reuse->flags:nullptr)),
        scales(Scratch(41*8*4,reuse?reuse->scales:nullptr)),
        q(Scratch((cq||reserveQ)?static_cast<size_t>(rp)*rp*(fp16?2:4):0,reuse?reuse->q:nullptr,
                  storage?&storage->Basis():nullptr)),
        status(41*8*4),sync(blocked_jacobi::Stage3ProfileLayout::WorkspaceLines(
            40,nb,0,skipPairs,skipStatsSweeps,profile)*64),
        bout(static_cast<size_t>(m)*(normOnly?1:n)*4,reuseB),sigma(m*4),
        vt(wantVt?static_cast<size_t>(m)*n*4:0,reuseVt),
        qout(cq?static_cast<size_t>(m)*m*4:0,storage?&storage->partial:nullptr),
        order(cq?m*4:0) {}
    void Prepare() {
        Check(aclrtMemset(status.ptr,status.bytes,0xff,status.bytes),"status sentinel");
        if(skipUnchangedPairs) Check(aclrtMemset(sync.ptr,sync.bytes,0,sync.bytes),"pair-cache reset");
        if(profileStage3) {
            const size_t base=blocked_jacobi::PairCacheWorkspaceLayout::TotalLines(
                40,nb,0,skipUnchangedPairs,profileSweeps)*64;
            Check(aclrtMemset(static_cast<char*>(sync.ptr)+base,sync.bytes-base,0xff,sync.bytes-base),"profile sentinel");
        }
    }
    void Launch(aclrtStream stream,void* input,void* initQ,int sweeps,float tol,bool fixed=false,void* rect=nullptr,
                int diagLocalSweeps=1,bool skipPairs=false,bool stage1Stop=false,bool discardB=false,
                blocked_jacobi::BandStart band={0,0},bool anti=blocked_jacobi::kDefaultAnti) {
        if(bout.bytes<size_t(m)*n*4 && (!SVD_REUSE_OUTPUT_NORMS || !discardB || rect))
            throw std::logic_error("rank-only buffer requires cached output norms");
        if(band.passes && (!band.Valid(nb,sweeps) || !skipPairs || !skipUnchangedPairs ||
                           half || fixed || stage1Stop || rect))
            throw std::runtime_error("invalid banded Jacobi start");
        Check(aclrtlaunch_blocked_jacobi_fused(20,stream,input,matrix->ptr,nullptr,gram->ptr,rotations->ptr,
              flags->ptr,scales->ptr,status.ptr,bout.ptr,sigma.ptr,vt.ptr,sync.ptr,initQ,q->ptr,nullptr,qout.ptr,
              order.ptr,nullptr,m,n,1,block,sweeps,diagLocalSweeps,tol,fixed?1:0,-1,computeQ?1:0,1,0,
              blocked_jacobi::Stage3ProfilePrecision((half?(1|(stage1Stop?16:0)):(2|(skipPairs?4:0))) |
            blocked_jacobi::PairScheduleFlags(pairPlan) | band.Flags() | blocked_jacobi::PairOrderFlags(anti) |
              (SVD_REUSE_OUTPUT_NORMS && discardB && !rect ? blocked_jacobi::kReuseOutputNorms : 0) |
            (reuseGram && skipPairs ? blocked_jacobi::kGramDiagonalStorage : 0),profileStage3),rect,20),"Jacobi launch");
    }
    void Export(const std::string& path,int rep,int finished,blocked_jacobi::BandStart band={0,0}) const {
        if (!profileStage3) return;
        std::vector<int64_t> data(sync.bytes/sizeof(int64_t));
        sync.Download(data.data());
        std::ofstream out(path,rep?std::ios::app:std::ios::trunc);
        blocked_jacobi::ExportStage3Profile(out,rep==0,rep,data,40,nb,nb/2,nb-1,
                                           0,profileSweeps,finished,skipUnchangedPairs,band);
    }
    std::pair<int,bool> Completion(std::vector<int64_t>* skipCounts=nullptr) const {
        std::vector<int32_t> st(status.bytes/4); status.Download(st.data()); const int32_t* p=st.data()+40*8;
        // Only the abort line belongs to completion. Reading the entire
        // per-pair cache here would cause O(nb^2) unnecessary D2H traffic.
        int64_t abortFlag=0;
        auto* line=static_cast<const char*>(sync.ptr)+(4*40+2*nb)*64;
        Check(aclrtMemcpy(&abortFlag,sizeof(abortFlag),line,sizeof(abortFlag),
                          ACL_MEMCPY_DEVICE_TO_HOST),"Jacobi watchdog status");
        if(abortFlag || p[2]!=0x424a5356 || p[0]<1 || p[0]>(profileSweeps ? profileSweeps : 200) || (p[1]!=0&&p[1]!=1))
            throw std::runtime_error("invalid Jacobi completion or dependency watchdog");
        if(skipCounts) {
            if(!skipUnchangedPairs) throw std::runtime_error("skip counts requested when unchanged-pair skipping is disabled");
            skipCounts->assign(p[0],0);
            const int base=blocked_jacobi::PairCacheWorkspaceLayout::SkipStatsBaseLine(40,nb,0);
            std::vector<int64_t> counts(p[0]*40*8);
            const auto bytes=counts.size()*sizeof(int64_t);
            Check(aclrtMemcpy(counts.data(),bytes,static_cast<const char*>(sync.ptr)+base*64,
                              bytes,ACL_MEMCPY_DEVICE_TO_HOST),"Jacobi skip counts");
            for(int sweep=0;sweep<p[0];++sweep)
                for(int worker=0;worker<40;++worker)
                    (*skipCounts)[sweep]+=counts[(sweep*40+worker)*8];
        }
        return {p[0],p[1]!=0};
    }
};
}

static void CheckMpVlowCompletion(const toms25::Buffer& completion,int tag,
                                 int expectedTotal,const char* phase) {
    std::vector<int32_t> records(completion.bytes/sizeof(int32_t));
    completion.Download(records.data());
    int total=0;
    for(int lane=0;lane<40;++lane) {
        const int32_t* record=records.data()+lane*16;
        if(record[0]!=tag || record[1]!=lane || record[2]<0)
            throw std::runtime_error(std::string("missing V_low ")+phase+" completion on AIV "+std::to_string(lane));
        total+=record[2];
    }
    if(total!=expectedTotal)
        throw std::runtime_error(std::string("invalid V_low ")+phase+" work count: "+std::to_string(total));
}

static uint32_t LaunchMpVlow(aclrtStream stream,int mode,int m,int n,int np,
    int64_t count,float scale,void* a1=nullptr,void* a2=nullptr,
    void* a1Sorted=nullptr,void* a2Sorted=nullptr,void* rowNorms=nullptr,
    void* sortWorkspace=nullptr,void* rowOrder=nullptr,void* inverseRowOrder=nullptr,
    void* completion=nullptr,void* input=nullptr,void* output=nullptr,
    void* sigma=nullptr,void* bout=nullptr,void* sortedU=nullptr,
    void* outputU=nullptr,void* inverseNorms=nullptr) {
    return aclrtlaunch_mp_vlow(40,stream,a1,a2,a1Sorted,a2Sorted,rowNorms,
        sortWorkspace,rowOrder,inverseRowOrder,completion,input,output,sigma,
        bout,sortedU,outputU,inverseNorms,mode,m,n,np,count,scale);
}

static int RunVlowMixed(const Config& c,const std::vector<float>* loadedInput=nullptr) {
    using namespace toms25;
    const int m=c.rows,n=c.cols,np=(n+31)/32*32,mp=(m+63)/64*64;
    std::vector<float> inputStorage;
    if(!loadedInput) inputStorage=Read(c.input+"/A_batch.bin",static_cast<size_t>(m)*n);
    const std::vector<float>& original=loadedInput?*loadedInput:inputStorage;
    if(!std::all_of(original.begin(),original.end(),[](float value){return std::isfinite(value);}))
        throw std::runtime_error("nonfinite matrix input");
    float inputScale=0.0f;
    for(float value:original) inputScale=std::max(inputScale,std::abs(value));
    std::filesystem::create_directories(c.output);

    Runtime runtime(c.device);
    if(Cores(c.device,ACL_DEV_ATTR_AICORE_CORE_NUM)!=20 ||
       Cores(c.device,ACL_DEV_ATTR_VECTOR_CORE_NUM)!=40)
        throw std::runtime_error("mixed-toms25 requires 20 AIC / 40 AIV");

    const size_t inputElements=static_cast<size_t>(m)*np;
    // This implementation also handles the zero input for either orientation
    // of the mixed iteration. Its nonzero toms25 caller always has m >= n.
    const int rank=std::min(m,n);
    const size_t rankElements=static_cast<size_t>(rank)*n;
    Buffer sigma(static_cast<size_t>(rank)*sizeof(float));
    Buffer vt(c.computeVt?rankElements*sizeof(float):0);
    Buffer bout(static_cast<size_t>(c.IsIteration() && !c.computeU ? rank : m)*n*sizeof(float));
    Buffer outputU(c.computeU?static_cast<size_t>(m)*rank*sizeof(float):0);
    if(inputScale==0.0f) {
        toms25::Check(aclrtMemset(sigma.ptr,sigma.bytes,0,sigma.bytes),"zero sigma");
        if(c.computeVt) toms25::Check(aclrtMemset(vt.ptr,vt.bytes,0,vt.bytes),"zero Vt");
        toms25::Check(aclrtMemset(bout.ptr,bout.bytes,0,bout.bytes),"zero B_rot");
        if(c.computeU) toms25::Check(aclrtMemset(outputU.ptr,outputU.bytes,0,outputU.bytes),"zero U");
        Buffer zeroCompletion(40*16*sizeof(int32_t));
        toms25::Check(aclrtMemset(zeroCompletion.ptr,zeroCompletion.bytes,0xff,
            zeroCompletion.bytes),"zero factor sentinel");
        toms25::Check(LaunchMpVlow(runtime.stream,10,m,n,np,c.computeU?1:0,0.0f,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,
            zeroCompletion.ptr,vt.ptr,outputU.ptr),"zero identity factors");
        toms25::Check(aclrtSynchronizeStream(runtime.stream),"zero factor synchronization");
        CheckMpVlowCompletion(zeroCompletion,0x564c5a46,rank,"zero factors");
        Save(c.output+"/sigma.bin",sigma);
        if(c.computeVt) Save(c.output+"/Vt.bin",vt);
        else std::filesystem::remove(c.output+"/Vt.bin");
        if(c.emitB) Save(c.output+"/B_rot.bin",bout);
        else std::filesystem::remove(c.output+"/B_rot.bin");
        if(c.computeU) Save(c.output+"/Q.bin",outputU);
        else std::filesystem::remove(c.output+"/Q.bin");
        std::vector<int32_t> order(rank); std::iota(order.begin(),order.end(),0);
        if(c.computeU || c.computeVt) Write(c.output+"/Q_order.bin",order);
        else std::filesystem::remove(c.output+"/Q_order.bin");
        std::ofstream metrics(c.output+"/metrics.json");
        metrics<<std::setprecision(9)<<"{\"precision\":\""<<c.precision<<"\",\"rows\":"<<m
               <<",\"preset\":\""<<c.preset<<"\""
            <<",\"cols\":"<<n<<",\"batch\":1,\"input_scale\":0,\"zero_input\":true"
            <<",\"qr_preprocess\":false,\"qr_row_norm_order\":false,\"qr_q_form\":\"none\""
            <<",\"compute_u\":"<<(c.computeU?"true":"false")<<",\"q_layout\":\"thin_u\""
            <<",\"qr1_precision\":\""<<blocked_jacobi::MpQr1PrecisionName(c.mpQr1Precision)
            <<"\",\"compute_vt\":"<<(c.computeVt?"true":"false")<<",\"b_rows\":"<<(c.emitB?bout.bytes/sizeof(float)/n:0)
            <<",\"device_resident\":true,\"runs\":[{\"stage1_sweeps\":0,\"stage3_sweeps\":0"
            <<",\"stage1_converged\":true,\"stage3_converged\":true}]"
            <<",\"stream_ms\":[],\"converged\":true}\n";
        if(!metrics) throw std::runtime_error("zero-input metrics write failed");
        return 0;
    }

    std::vector<float> hostA2(inputElements,0.0f);
    std::vector<uint16_t> hostA1(inputElements,0);
    for(int row=0;row<m;++row) for(int col=0;col<n;++col) {
        const float scaled=original[static_cast<size_t>(row)*n+col]/inputScale;
        const size_t offset=static_cast<size_t>(row)*np+col;
        hostA2[offset]=scaled;
        hostA1[offset]=blocked_jacobi::FloatToHalfBits(scaled);
    }
    Buffer a1(inputElements*sizeof(uint16_t)),a2(inputElements*sizeof(float));
    a1.Upload(hostA1.data()); a2.Upload(hostA2.data());
    Buffer a1Sorted(a1.bytes),a2Sorted(a2.bytes);
    Buffer rowNorms(static_cast<size_t>(m)*sizeof(float));
    Buffer sortWorkspace(static_cast<size_t>(mp)*np*sizeof(float));
    Buffer rowOrder(static_cast<size_t>(mp)*sizeof(uint32_t));
    Buffer inverseRowOrder(rowOrder.bytes);
    Buffer completion(40*16*sizeof(int32_t));
    Buffer r1Half(rankElements*sizeof(uint16_t));
    Buffer r1Float(rankElements*sizeof(float));
    Buffer qr2Q(static_cast<size_t>(m)*n*sizeof(float));
    Buffer r2(rankElements*sizeof(float));
    Buffer w(static_cast<size_t>(m)*n*sizeof(float));
    Buffer b(rankElements*sizeof(float));
    Buffer vlowHalf(rankElements*sizeof(uint16_t));
    Buffer vlowFp32(rankElements*sizeof(float));
    Buffer qjSorted(c.computeU?rankElements*sizeof(float):0);
    Buffer sortedU(c.computeU?static_cast<size_t>(m)*n*sizeof(float):0);
    Buffer inverseNorms(c.computeU?static_cast<size_t>(n)*sizeof(float):0);
    Buffer qjOrderCompletion(c.computeU?40*8*sizeof(float):0);
    const bool normalizeU=blocked_jacobi::ShouldNormalizeFinalMixedQ(
        true,c.computeU,c.mpFp32Block,c.mpFinalQNormalize);
    JacobiStage stage3(n,n,c.mpFp32Block,false,c.computeU,nullptr,true,true,c.sweeps,false,true,c.pairSchedule);
    JacobiStage stage1(n,n,c.mpFp16Block,true,false,&stage3,false,false,0,false,true,c.pairSchedule);
    std::unique_ptr<HalfHouseholderQr> qr1Half;
    std::unique_ptr<NativeHouseholderQr> qr1Float;
    if(c.mpQr1Precision==blocked_jacobi::MpQr1Precision::Fp16)
        qr1Half=std::make_unique<HalfHouseholderQr>(a1Sorted.ptr,r1Half.ptr,m,n,np);
    else
        qr1Float=std::make_unique<NativeHouseholderQr>(a2Sorted.ptr,nullptr,r1Float.ptr,m,n,np);
    NativeHouseholderQr qr2(w.ptr,qr2Q.ptr,r2.ptr,m,n,n);
    std::vector<float> totals;
    bool finalConverged=false;
    std::ofstream metrics(c.output+"/metrics.json");
    metrics<<std::setprecision(9)<<"{\"precision\":\"mixed-toms25\",\"rows\":"<<m
        <<",\"cols\":"<<n<<",\"batch\":1,\"input_scale\":"<<inputScale
        <<",\"qr1_precision\":\""<<blocked_jacobi::MpQr1PrecisionName(c.mpQr1Precision)
        <<"\",\"stage1_block\":"<<c.mpFp16Block<<",\"stage3_block\":"<<c.mpFp32Block
        <<",\"stage1_pair_schedule\":\""<<blocked_jacobi::PairScheduleName(stage1.pairPlan)<<"\""
        <<",\"stage3_pair_schedule\":\""<<blocked_jacobi::PairScheduleName(stage3.pairPlan)<<"\""
        <<",\"stage1_block_selection\":\""<<(c.mpFp16BlockAuto?"auto":"explicit")<<"\""
        <<",\"stage3_block_selection\":\""<<(c.mpFp32BlockAuto?"auto":"explicit")<<"\""
        <<",\"mp_fp16_tol\":"<<c.mpFp16Tol<<",\"mp_fp16_max_sweeps\":"<<c.mpFp16MaxSweeps
        <<",\"mp_stage1_stop\":\""<<c.mpStage1Stop<<"\",\"skip_unchanged_pairs\":true"
        <<",\"preserve_small_vt\":true,\"b_rows\":"<<n
        <<",\"mp_final_q_normalize_requested\":\""<<c.mpFinalQNormalize<<"\""
        <<",\"final_q_column_normalize\":"<<(normalizeU?"true":"false")
        <<",\"qr1_backend\":\""<<(qr1Half?"aiv_panel64_fp16":"native_blocked_fp32")<<"\""
        <<",\"qr_preprocess\":true,\"qr_row_norm_order\":true"
        <<",\"qr2_backend\":\"native_blocked_fp32\""
        <<",\"device_resident\":true,\"cubeMathType\":0,\"runs\":[";

    for(int rep=0;rep<c.repeat;++rep) {
        stage1.Prepare(); stage3.Prepare();
        if(qr1Half) qr1Half->Prepare(); else qr1Float->Prepare();
        qr2.Prepare();
        std::vector<std::unique_ptr<Mm>> mmPlans;
        Mm mmW(a2Sorted.ptr,vlowFp32.ptr,w.ptr,m,n,n,false,false,true,n,true,np);
        // Direct FP32 projection required by the V_low pipeline.
        Mm mmB(qr2Q.ptr,a2Sorted.ptr,b.ptr,n,n,m,true,false,true,np,false,n);
        std::unique_ptr<Mm> mmU;
        std::unique_ptr<Mm> mmRotated;
        if(c.computeU) mmU=std::make_unique<Mm>(qr2Q.ptr,qjSorted.ptr,sortedU.ptr,
            m,n,n,false,false,true,n,true);
        if(c.computeU) mmRotated=std::make_unique<Mm>(outputU.ptr,vlowFp32.ptr,
            bout.ptr,m,n,n,false,false,true,n,false);
        size_t maxWorkspace=std::max(mmW.WorkspaceBytes(),mmB.WorkspaceBytes());
        if(mmU) maxWorkspace=std::max(maxWorkspace,mmU->WorkspaceBytes());
        if(mmRotated) maxWorkspace=std::max(maxWorkspace,mmRotated->WorkspaceBytes());
        std::unique_ptr<Buffer> mmWorkspace;
        if(maxWorkspace) mmWorkspace=std::make_unique<Buffer>(maxWorkspace);

        toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"row norm sentinel");
        Event begin,sortEnd,qr1End,fp16End,wEnd,qr2End,bEnd,jacobiEnd,end;
        const auto hostBegin=std::chrono::steady_clock::now();
        begin.Record(runtime.stream);
        toms25::Check(LaunchMpVlow(runtime.stream,0,m,n,np,0,inputScale,a1.ptr,nullptr,
            nullptr,nullptr,rowNorms.ptr,nullptr,nullptr,nullptr,completion.ptr),"FP16 row norms");
        toms25::Check(aclrtSynchronizeStream(runtime.stream),"row norm synchronization");
        CheckMpVlowCompletion(completion,0x564c4e52,m,"row norm");
        toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"sort sentinel");
        toms25::Check(LaunchMpVlow(runtime.stream,1,m,n,np,0,inputScale,nullptr,nullptr,
            nullptr,nullptr,rowNorms.ptr,sortWorkspace.ptr,rowOrder.ptr,inverseRowOrder.ptr,
            completion.ptr),"FP16 row sort");
        toms25::Check(aclrtSynchronizeStream(runtime.stream),"row sort synchronization");
        CheckMpVlowCompletion(completion,0x564c534f,m,"row sort");
        toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"permute sentinel");
        toms25::Check(LaunchMpVlow(runtime.stream,2,m,n,np,0,inputScale,a1.ptr,a2.ptr,
            a1Sorted.ptr,a2Sorted.ptr,nullptr,nullptr,rowOrder.ptr,nullptr,completion.ptr),
            "dual input row permutation");
        toms25::Check(aclrtSynchronizeStream(runtime.stream),"input permutation synchronization");
        CheckMpVlowCompletion(completion,0x564c524f,m,"input permutation");
        sortEnd.Record(runtime.stream);

        if(qr1Half) qr1Half->Run(runtime.stream); else qr1Float->Run(runtime.stream);
        // FusedVector<half> accepts compact FP32 input and casts its internal
        // working matrix to FP16. Preserve QR1's FP16 GM output, then expand
        // it on device at this API boundary. The FP32 ablation enters directly.
        if(c.mpQr1Precision==blocked_jacobi::MpQr1Precision::Fp16) {
            toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"R1 cast sentinel");
            toms25::Check(LaunchMpVlow(runtime.stream,4,m,n,np,rankElements,inputScale,
                nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,completion.ptr,
                r1Half.ptr,r1Float.ptr),"FP16 R1 to FP32 input adapter");
            toms25::Check(aclrtSynchronizeStream(runtime.stream),"R1 cast synchronization");
            CheckMpVlowCompletion(completion,0x564c4633,0,"R1 cast");
        }
        qr1End.Record(runtime.stream);
        stage1.Launch(runtime.stream,r1Float.ptr,nullptr,c.mpFp16MaxSweeps,c.mpFp16Tol,
            false,nullptr,1,false,c.mpStage1Stop=="plateau");
        // FinalizeRankOutputs already returns compact, normalized FP32 Vt.
        // Round those rows to the requested FP16 V_low before projection.
        toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"V_low cast sentinel");
        toms25::Check(LaunchMpVlow(runtime.stream,3,m,n,np,rankElements,inputScale,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,completion.ptr,
            stage1.vt.ptr,vlowHalf.ptr),"V_low FP32 to FP16");
        toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"V_low expand sentinel");
        toms25::Check(LaunchMpVlow(runtime.stream,4,m,n,np,rankElements,inputScale,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,completion.ptr,
            vlowHalf.ptr,vlowFp32.ptr),"V_low FP16 to FP32");
        fp16End.Record(runtime.stream);

        mmW.Run(runtime.stream,mmWorkspace?mmWorkspace->ptr:nullptr);
        wEnd.Record(runtime.stream);
        qr2.Run(runtime.stream); qr2End.Record(runtime.stream);
        mmB.Run(runtime.stream,mmWorkspace?mmWorkspace->ptr:nullptr); bEnd.Record(runtime.stream);
        stage3.Launch(runtime.stream,b.ptr,nullptr,c.sweeps,c.tol,c.fixed,nullptr,
            c.mpDiagLocalSweeps,true);
        jacobiEnd.Record(runtime.stream);
        if(c.computeU) {
            toms25::Check(aclrtMemset(qjOrderCompletion.ptr,qjOrderCompletion.bytes,0xff,
                qjOrderCompletion.bytes),"sorted QJ sentinel");
            toms25::Check(aclrtlaunch_mp_q_reorder(40,runtime.stream,stage3.qout.ptr,
                qjSorted.ptr,stage3.order.ptr,n,n,n,qjOrderCompletion.ptr,0),"sort QJ rows");
            toms25::Check(aclrtSynchronizeStream(runtime.stream),"QJ permutation synchronization");
            std::vector<float> qjDone(qjOrderCompletion.bytes/sizeof(float));
            qjOrderCompletion.Download(qjDone.data());
            for(int lane=0;lane<40;++lane)
                if(qjDone[lane*8]!=16384.0f || qjDone[lane*8+1]!=static_cast<float>(lane))
                    throw std::runtime_error("QJ permutation AIV completion missing");
            mmU->Run(runtime.stream,mmWorkspace?mmWorkspace->ptr:nullptr);
            toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"U permutation sentinel");
            toms25::Check(LaunchMpVlow(runtime.stream,6,m,n,np,0,inputScale,nullptr,nullptr,
                nullptr,nullptr,nullptr,nullptr,nullptr,inverseRowOrder.ptr,completion.ptr,
                nullptr,nullptr,nullptr,nullptr,sortedU.ptr,outputU.ptr),"inverse U row permutation");
            toms25::Check(aclrtSynchronizeStream(runtime.stream),"U permutation synchronization");
            CheckMpVlowCompletion(completion,0x564c5550,0,"U permutation");
            if(normalizeU) {
                toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"U norm sentinel");
                toms25::Check(LaunchMpVlow(runtime.stream,7,m,n,np,0,inputScale,nullptr,nullptr,
                    nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,completion.ptr,
                    nullptr,nullptr,nullptr,nullptr,nullptr,outputU.ptr,inverseNorms.ptr),"U column norms");
                toms25::Check(aclrtSynchronizeStream(runtime.stream),"U norms synchronization");
                CheckMpVlowCompletion(completion,0x564c4e55,n,"U norms");
                toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"U normalize sentinel");
                toms25::Check(LaunchMpVlow(runtime.stream,8,m,n,np,0,inputScale,nullptr,nullptr,
                    nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,completion.ptr,
                    nullptr,nullptr,nullptr,nullptr,nullptr,outputU.ptr,inverseNorms.ptr),"U column normalization");
                toms25::Check(aclrtSynchronizeStream(runtime.stream),"U normalize synchronization");
                CheckMpVlowCompletion(completion,0x564c4155,m,"U normalization");
            }
            toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"sigma Vt sentinel");
            toms25::Check(LaunchMpVlow(runtime.stream,9,n,n,np,0,inputScale,nullptr,nullptr,
                nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,completion.ptr,stage3.vt.ptr,
                vlowFp32.ptr,stage3.sigma.ptr),"scale Vt rows by sigma");
            toms25::Check(aclrtSynchronizeStream(runtime.stream),"sigma Vt synchronization");
            CheckMpVlowCompletion(completion,0x564c5356,n,"sigma Vt");
            mmRotated->Run(runtime.stream,mmWorkspace?mmWorkspace->ptr:nullptr);
        }
        toms25::Check(aclrtMemset(completion.ptr,completion.bytes,0xff,completion.bytes),"output scale sentinel");
        toms25::Check(LaunchMpVlow(runtime.stream,5,c.computeU?m:n,n,np,0,inputScale,nullptr,nullptr,
            nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,completion.ptr,nullptr,nullptr,
            stage3.sigma.ptr,c.computeU?bout.ptr:stage3.bout.ptr),"restore output scale");
        end.Record(runtime.stream);
        toms25::Check(aclrtSynchronizeStream(runtime.stream),"V_low mixed stream synchronize");


        CheckMpVlowCompletion(completion,0x564c5343,0,"output scaling");
        if(qr1Half) qr1Half->CheckCompletion(); else qr1Float->CheckCompletion();
        qr2.CheckCompletion();
        const auto s1=stage1.Completion();
        const auto s3=stage3.Completion();
        if(c.computeU) {
            CheckMpVlowCompletion(completion,0x564c5343,0,"output scaling");
        }
        finalConverged=s3.second;
        const double wallMs=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-hostBegin).count();
        const double stageSortMs=sortEnd.Since(begin);
        const double stageQr1Ms=qr1End.Since(sortEnd);
        const double stageFp16Ms=fp16End.Since(qr1End);
        const double stageWMs=wEnd.Since(fp16End);
        const double stageQr2Ms=qr2End.Since(wEnd);
        const double stageBMs=bEnd.Since(qr2End);
        const double stageFp32Ms=jacobiEnd.Since(bEnd);
        const double total=end.Since(begin);
        totals.push_back(static_cast<float>(total));
        metrics<<(rep?",":"")<<"{\"stage1_sort_ms\":"<<stageSortMs
            <<",\"stage1_qr1_ms\":"<<stageQr1Ms<<",\"stage1_fp16_ms\":"<<stageFp16Ms
            <<",\"stage1_sweeps\":"<<s1.first<<",\"stage1_converged\":"<<(s1.second?"true":"false")
            <<",\"stage2_w_ms\":"<<stageWMs<<",\"stage2_qr2_ms\":"<<stageQr2Ms
            <<",\"stage2_b_ms\":"<<stageBMs<<",\"stage2_sweeps\":0,\"stage3_fp32_ms\":"<<stageFp32Ms
            <<",\"stage3_sweeps\":"<<s3.first<<",\"stage3_converged\":"<<(s3.second?"true":"false")
            <<",\"stage3_finalize_ms\":"<<end.Since(jacobiEnd)
            <<",\"total_stream_ms\":"<<total<<",\"operator_wall_ms\":"<<wallMs<<"}";
        std::cout<<"run="<<rep<<" qr1_precision="<<blocked_jacobi::MpQr1PrecisionName(c.mpQr1Precision)
            <<" stage1_sweeps="<<s1.first<<" stage3_sweeps="<<s3.first
            <<" total_stream_ms="<<total<<" converged="<<s3.second<<std::endl;
        if(!s3.second && !c.fixed) break; // close JSON and retain failed outputs below
    }
    metrics<<"],\"stream_ms\":[";
    for(size_t i=0;i<totals.size();++i) metrics<<(i?",":"")<<totals[i];
    metrics<<"],\"converged\":"<<(finalConverged?"true":"false")<<"}\n";
    if(!metrics) throw std::runtime_error("V_low metrics write failed");
    Save(c.output+"/sigma.bin",stage3.sigma);
    Save(c.output+"/Vt.bin",stage3.vt);
    if(c.computeU) {
        Save(c.output+"/B_rot.bin",bout);
        Save(c.output+"/Q.bin",outputU);
    } else {
        Save(c.output+"/B_rot.bin",stage3.bout);
        std::filesystem::remove(c.output+"/Q.bin");
    }
    std::vector<int32_t> order(n); std::iota(order.begin(),order.end(),0);
    Write(c.output+"/Q_order.bin",order);
    if(!finalConverged && !c.fixed)
        throw std::runtime_error("FP32 V_low refinement did not converge; inspect metrics.json");
    return 0;
}
