#pragma once
#include "mp_runner.hpp"
#include "mp_fast_qr_layout.hpp"
#include "svd_output.hpp"
#include "mp_micro.hpp"
#include "mp_prepare.hpp"

namespace triangular {
using toms25::Buffer;
using toms25::Event;
using toms25::JacobiStage;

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
inline void CheckRight64(const Buffer& completion,int k) {
    std::vector<int32_t> records(40*16);
    completion.Download(records.data());
    for(int lane=0;lane<40;++lane) {
        const int32_t* p=records.data()+lane*16;
        const int first=lane+std::min(24,lane);
        if(p[0]!=0x564c5236 || p[1]!=lane || p[2]!=std::clamp(k-first,0,lane<24?2:1))
            throw std::runtime_error("missing short right product rows");
    }
}

inline int CheckTail64(const Buffer& completion,int& weak) {
    int32_t records[9*16];
    completion.Download(records);
    int total=0;
    for(int lane=0;lane<9;++lane) {
        const auto* p=records+16*lane;
        if(p[0]!=0x564c5436 || p[1]!=lane ||
           (lane==8 ? p[2]!=64 : (p[2]!=0 && p[2]!=1)))
            throw std::runtime_error("invalid parallel tail completion");
        if(lane<8) total+=p[2];
        else weak=p[3];
    }
    return total;
}

inline void CheckProjection(const Buffer& status,int mn,int nn,bool packed) {
    using namespace projection_contract;
    std::vector<int32_t> records(status.bytes/4);
    status.Download(records.data());
    for(int phase=0;phase<(packed?3:kDigits+2);++phase) {
        const int tile=phase==2 && packed?kMergeTile:kTile;
        for(int lane=0;lane<40;++lane) {
            auto p=records.data()+(phase*40+lane)*16;
            if(p[0]!=kComplete+(phase==1?0:phase) || p[1]!=lane ||
               p[2]!=ExpectedElements(phase==1?nn:mn,lane,tile))
                throw std::runtime_error("missing projection tile");
        }
    }
}
} // namespace triangular

static int RunTriangularSvd(const Config& requested,svd_cli::Session<Runtime>& session) {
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
    const auto input=toms25::Read(c.input+"/A_batch.bin",size_t(m)*k);
    Runtime& runtime=session.Get(c.device);
    const auto stream=runtime.stream;
    if (Cores(c.device,ACL_DEV_ATTR_AICORE_CORE_NUM)!=20 ||
        Cores(c.device,ACL_DEV_ATTR_VECTOR_CORE_NUM)!=40)
        throw std::runtime_error("mixed requires 20 AIC / 40 AIV");
    const bool sortRows=OrderInputRows(c.rowOrder);
    if(k==1 || (c.adaptive && bcj::Narrow(m,k,false))) return RunSmall(requested,input,k,stream,false);
    if(const int order=MicroOrder(m,k)) return RunSmall(requested,input,order,stream,sortRows);

    const size_t mn=static_cast<size_t>(m)*n, nn=static_cast<size_t>(n)*n;
    const bool tune=c.adaptive && k>=512 && !layoutPlan.qrSeed;
    const bool legacy=!c.adaptive && c.autoSeed && !layoutPlan.qrSeed && k>=1024 && k<=4096 &&
        PlanBasis(c.basisProduct,k,false)==BasisProduct::Fp32 && c.projectionSteps==(k<2048?3:4);
    if(tune && !c.manualProduct)
        c.basisProduct=k>=1024?BasisProduct::StructuredFp32:BasisProduct::Fp32;
    const bool tall=m>n,qrSeed=layoutPlan.qrSeed,packed=layoutPlan.packed;
    const bool polish=c.useMicroFinish && c.computeVt;
    const auto product=PlanBasis(c.basisProduct,k,qrSeed,tune && !c.manualProduct);
    const int maxSteps=tune && !c.manualSteps?
        (k>5120 || (m==k && k==4096)?3:2):c.projectionSteps;
    const int maxCap=qrSeed?0:((tune && !c.fixedSeed) || legacy?4:c.mpFp16MaxSweeps);
    const bool mayProjectR=input_plan::ProjectR(m,k,tune?input_plan::Adaptive:input_plan::None);
    const bool squareCompact=!tall && !c.computeU && tune && k>=512;
    const bool squareGradedRight=!tall && c.computeU && tune && k>=1024 && !sortRows;
    const bool needRightRefresh=tall || squareCompact || squareGradedRight;
    const int accumulated=tall && c.computeU?maxSteps-int(!mayProjectR):0;
    const size_t mp=paco::ProductExtent(m,n),np=paco::ProductExtent(n,n),pm=mp*np,pn=np*np;
    // Keep the input intact for device repetitions. Reuse projection digit
    // storage for Jacobi scratch and the partials for Qout, then the long side.
    StageStorage slots(StageStorageLayout::ForProjection(pm,pn,pm,false,packed));
    Buffer raw(input.size()*4),a(mn*4),parts(input_plan::workspace*4),report(64);
    Buffer times(size_t(c.repeat)*paco::stride),descriptor(sizeof(paco::Solve));
    Buffer b0(nn*4),b1(qrSeed?0:nn*4),w(nn*4),q(nn*4);
    Buffer l0(((!tall && !squareCompact) || c.computeU)?mn*4:0),l1((!tall && !squareCompact)?nn*4:0);
    Buffer z0(accumulated>0?nn*4:0),z1(accumulated>1?nn*4:0);
    // For A V, all digits have been packed and synchronized before the
    // first merge. Reuse A for the result and the expired basis W for R.
    Buffer projected(needRightRefresh?mn*4:0,&a),triangle(needRightRefresh && !qrSeed?nn*4:0,&w);
    Buffer x(pm*4),y((wide && c.computeU?pm:pn)*4),z((m!=mp || k!=np)?pm*4:0);
    Buffer ordered(c.computeU || polish?nn*4:0,&w);
    Buffer u(c.computeU?mn*4:0,&slots.partial);
    Buffer shortResult((qrSeed || wide) && c.computeVt?nn*4:0,&b0);
    Buffer nullQ(c.computeVt?size_t(k)*k*4:0,&y);
    Buffer mergeDone((packed?3:projection_contract::kDigits+2)*40*64),scaleDone(9*64),rightDone(polish?40*64:0);
    Buffer sortedDone(c.computeU && !c.useMicroFinish?40*32:0);
    Buffer microDone(c.useMicroFinish?32:0),rawSigma(c.useMicroFinish?64*4:0);
    const bool fastQrSquare=fast_qr::CanUseFastQr(n,n,false,false);
    const bool fastQrInitial=fast_qr::CanUseFastQr(m,n,sortRows,false);
    const bool fastQrRefresh=fast_qr::CanUseFastQr(m,n,false,c.tallQr=="guarded");
    const bool fastQrNull=fast_qr::CanUseFastQr(k,k,false,false);
    const bool useFastQrAny=fastQrSquare || fastQrInitial || fastQrRefresh || fastQrNull;
    const int fastLd=(m+63)/64*64, fastWidth=(n+63)/64*64;
    const size_t fastABytes=useFastQrAny?fast_qr::MatrixBytes(fastLd,fastWidth):0;
    const size_t fastWsBytes=useFastQrAny?fast_qr::WorkspaceBytes(fastLd,fastWidth):0;
    const bool fastWsInInput=useFastQrAny && fastABytes+fastWsBytes<=slots.input.bytes;
    const Buffer* fastQReuse=!useFastQrAny?nullptr:
                             fastABytes<=slots.left.bytes?&slots.left:
                             fastABytes<=x.bytes?&x:nullptr;
    Buffer fastQrA(fastABytes,useFastQrAny?&slots.input:nullptr,0);
    Buffer fastQrWs(fastWsBytes,fastWsInInput?&slots.input:nullptr,fastWsInInput?fastABytes:0);
    Buffer fastQrQ(fastABytes,fastQReuse,0);
    NativeHouseholderQr initial(a.ptr,((tall && !mayProjectR) || squareCompact)?nullptr:l0.ptr,b0.ptr,m,n,x,slots,
                                false,false,sortRows,c.qrForm,fastQrInitial);
    using QR=NativeHouseholderQr;
    auto transposeQr=[&](void* in,void* out,int size,bool fast) {
        return std::make_unique<QR>(in,out,nullptr,size,size,x,slots,true,false,false,
                                    triangular::QForm::Auto,fast);
    };
    std::unique_ptr<QR> basis,right,refresh,completion;
    if(!qrSeed) basis=transposeQr(w.ptr,q.ptr,n,fastQrSquare);
    if(needRightRefresh) {
        right=transposeQr(qrSeed?b0.ptr:b1.ptr,q.ptr,n,fastQrSquare);
        refresh=std::make_unique<QR>(projected.ptr,l0.ptr,qrSeed?b0.ptr:triangle.ptr,m,n,
                                     x,slots,false,c.tallQr=="guarded",false,
                                     triangular::QForm::Auto,fastQrRefresh);
    }
    if(c.computeVt) completion=transposeQr(a.ptr,nullQ.ptr,k,fastQrNull);
    JacobiStage high(n,n,c.mpFp32Block,false,c.computeU && !c.useMicroFinish,nullptr,false,true,
                     c.sweeps,false,c.computeVt,c.pairSchedule,&w,qrSeed?nullptr:&q,&slots,true);
    std::unique_ptr<JacobiStage> seed;
    if(maxCap) seed=std::make_unique<JacobiStage>(n,n,c.mpFp16Block,true,false,&high,false,false,
                                                 maxCap,false,true,c.pairSchedule,&w,&q,nullptr,true);
    const Buffer* shortSide=c.computeVt?(qrSeed || wide?&shortResult:&high.vt):nullptr;
    paco::Solve p{};
    p.abi=paco::version; p.m=m; p.k=k; p.n=n; p.wide=wide;
    p.wantLong=c.computeU; p.wantShort=c.computeVt; p.repeat=c.repeat;
    p.probe=tune?input_plan::Adaptive:legacy?input_plan::Legacy:input_plan::None;
    p.cap=((tune && !c.fixedSeed) || legacy)?-1:maxCap;
    p.steps=tune && !c.manualSteps?-1:maxSteps;
    p.qrSeed=qrSeed; p.panel=initial.SinglePanel(); p.micro=c.useMicroFinish;
    p.packed=packed; p.group=BasisDigits(n);
    for(int& mode:p.products) mode=int(product);
    p.raw=raw.ptr; p.a=a.ptr; p.parts=parts.ptr; p.plan=report.ptr; p.times=times.ptr;
    p.qrInitial=initial.DescriptorPtr();
    if(basis) p.qrBasis=basis->DescriptorPtr();
    if(right) p.qrRight=right->DescriptorPtr();
    if(refresh) p.qrRefresh=refresh->DescriptorPtr();
    if(completion) p.qrNull=completion->DescriptorPtr();
    p.fastQrA=fastQrA.ptr; p.fastQrQ=fastQrQ.ptr; p.fastQrWs=fastQrWs.ptr;
    p.b0=b0.ptr; p.b1=b1.ptr; p.w=w.ptr; p.q=q.ptr; p.l0=l0.ptr; p.l1=l1.ptr;
    p.z0=z0.ptr; p.z1=z1.ptr; p.projected=projected.ptr; p.triangle=triangle.ptr;
    p.x=x.ptr; p.y=y.ptr; p.z=z.ptr;
    p.digitsX=slots.input.ptr; p.digitsY=slots.left.ptr; p.partial=slots.partial.ptr;
    p.ordered=ordered.ptr; p.longSide=u.ptr; p.shortSide=shortSide?shortSide->ptr:nullptr;
    p.nullQ=nullQ.ptr; p.rawSigma=rawSigma.ptr;
    p.mergeDone=mergeDone.ptr; p.sortedDone=sortedDone.ptr; p.microDone=microDone.ptr;
    p.scaleDone=scaleDone.ptr; p.rightDone=rightDone.ptr;
    if(seed) p.low=seed->Descriptor(c.mpFp16Tol,c.fixedSeed || legacy,
                                   blocked_jacobi::UseAntiOrder(c.pairOrder,true));
    p.high=high.Descriptor(c.tol,c.fixed,blocked_jacobi::UseAntiOrder(c.pairOrder,false),c.band);
    raw.Upload(input.data());
    descriptor.Upload(&p);
    for(auto* phase:{&initial,basis.get(),right.get(),refresh.get(),completion.get()})
        if(phase) phase->Prepare();
    if(seed) seed->Prepare();
    if(!p.micro) high.Prepare();
    for(Buffer* done:{&mergeDone,&scaleDone,&rightDone,&sortedDone,&microDone})
        if(done->bytes) Check(aclrtMemset(done->ptr,done->bytes,0xff,done->bytes),"phase sentinel");
    Check(aclrtMemset(times.ptr,times.bytes,0,times.bytes),"reset timeline");
    Event begin,end;
    const auto start=std::chrono::steady_clock::now();
    begin.Record(stream);
    Check(aclrtlaunch_blocked_jacobi_fused(20,stream,descriptor.ptr),"single-launch mixed SVD");
    end.Record(stream);
    Check(aclrtSynchronizeStream(stream),"mixed SVD completion");
    const double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    const float launchMs=end.Since(begin);
    Preparation prep{};
    report.Download(prep.fields);
    if(prep.fields[input_plan::Version]!=input_plan::version) throw std::runtime_error("invalid preparation status");
    if(prep.fields[input_plan::Magnitude]>=0x7f800000) throw std::runtime_error("nonfinite matrix input");
    std::vector<int64_t> ticks(times.bytes/8);
    times.Download(ticks.data());
    prep.ms=(ticks[paco::Prepared]-ticks[paco::Begin])/50000.f;
    if(!prep.fields[input_plan::Magnitude]) {
        WriteZero(c,requested,prep,launchMs,parts,raw,a);
        return 0;
    }
    if(ticks[paco::OuterProduct]) {
        std::ofstream out(c.output+"/metrics.json");
        out<<std::setprecision(9)
           <<R"({"algorithm":"rank_one","plan":"adaptive","plan_reason":"rank-one","kernel_launches":1)"
           <<R"(,"stream_includes_prepare":true,"device_resident":true,"converged":true,"basis_steps":0)"
           <<R"(,"basis_product":"none","fp16_cap":0,"logical_k":)"<<k<<",\"working_k\":"<<k
           <<",\"launch_ms\":"<<launchMs<<",\"compute_u\":"<<(requested.computeU?"true":"false")
           <<",\"compute_vt\":"<<(requested.computeVt?"true":"false");
        prep.Timings(out);
        out<<",\"runs\":[";
        std::vector<float> samples;
        for(int rep=0;rep<c.repeat;++rep) {
            const auto* t=ticks.data()+size_t(rep)*paco::Slots;
            if(t[paco::Completed]!=paco::version || !t[paco::OuterProduct] || t[paco::End]<=t[paco::Begin])
                throw std::runtime_error("invalid rank-one completion");
            const float ms=c.repeat==1?launchMs:(t[paco::End]-t[paco::Begin])/50000.f;
            samples.push_back(ms);
            out<<(rep?",":"")<<R"({"stage1_sweeps":0,"stage3_sweeps":0,"stage3_converged":true)"
               <<",\"total_stream_ms\":"<<ms<<"}";
        }
        out<<"],\"stream_ms\":[";
        for(int i=0;i<c.repeat;++i) out<<(i?",":"")<<samples[i];
        out<<"]";
        const auto* last=ticks.data()+size_t(c.repeat-1)*paco::Slots;
        SaveOutputs(c.output,high.sigma,shortSide,c.computeU?&u:nullptr,m,k,wide,out,
                    shortSide?k-1:0,shortSide?(last[paco::End]-last[paco::Restored])/50000.f:0.f);
        out<<"}\n";
        if(!out) throw std::runtime_error("rank-one metrics write failed");
        return 0;
    }
    int cap=p.cap<0?prep.fields[input_plan::Cap]:p.cap;
    int steps=p.steps<0?prep.fields[input_plan::Steps]:p.steps;
    if(cap<0 || cap>maxCap || steps<1 || steps>maxSteps)
        throw std::runtime_error("invalid device adaptive schedule");
    if(!cap && steps==1 && input_plan::DirectAfterQr(
           m,k,p.steps,p.cap,prep.fields[input_plan::ReasonId]))
        steps=0;
    initial.CheckCompletion();
    if(basis && steps) basis->CheckCompletion();
    const bool projectR=input_plan::ProjectR(m,k,p.probe,prep.fields[input_plan::ReasonId]);
    const bool compactRefresh=projectR || (squareCompact && prep.fields[input_plan::ReasonId]!=input_plan::Graded);
    const bool usedRight=steps>0 && ((tall && !projectR) ||
        ((squareCompact || squareGradedRight) && prep.fields[input_plan::ReasonId]==input_plan::Graded));
    if(right && usedRight) right->CheckCompletion();
    const int panel=refresh && usedRight?refresh->CheckCompletion():0;
    if(steps) CheckProjection(mergeDone,compactRefresh?pn:pm,pn,packed);
    const int actualSeed=cap?seed->Completion().first:0;
    int refined=0,weak=ticks[ticks.size()-paco::Slots+paco::Weak];
    if(p.micro) MicroCompletion(microDone,c.sweeps,refined);
    else high.Completion();
    if(polish) {
        CheckTail64(scaleDone,weak);
        CheckRight64(rightDone,k);
    }
    if(sortedDone.bytes) CheckSorted(sortedDone,n,true);
    if(weak<0 || weak>k) throw std::runtime_error("invalid weak spectrum count");
    if(completion && weak) completion->CheckCompletion();
    const bool normalize=c.computeU || polish;
    std::ofstream metrics(c.output+"/metrics.json");
    metrics<<std::setprecision(9)<<"{\"precision\":\""<<c.precision<<"\",\"algorithm\":\"triangular_vlow\"";
    prep.Timings(metrics);
    metrics<<",\"kernel_launches\":1,\"stream_includes_prepare\":true,\"launch_ms\":"<<launchMs;
    metrics
        <<",\"normalize_qj\":"<<(normalize?"true":"false")<<",\"q_layout\":\"thin_u\""
        <<",\"compute_vt\":"<<(requested.computeVt?"true":"false")
        <<",\"compute_u\":"<<(requested.computeU?"true":"false") <<",\"micro_finish\":"<<(c.useMicroFinish?"true":"false")
        <<",\"logical_k\":"<<k<<",\"working_k\":"<<n
        <<",\"plan\":\""<<(c.adaptive?"adaptive":"legacy")<<"\""
        <<",\"plan_reason\":\""<<input_plan::Name(prep.fields[input_plan::ReasonId])<<"\""
        <<",\"weak_pivots\":"<<prep.fields[input_plan::WeakPivots]
        <<",\"sample_max_cos\":"<<prep.Value(input_plan::MaxCos)<<",\"sample_small\":"<<prep.fields[input_plan::Small]
        <<",\"fp16_mode\":\""<<(tune && !c.fixedSeed?"adaptive":c.autoSeed?"auto":c.fixedSeed?"fixed":"default")<<"\""
        <<",\"fp16_score\":"<<prep.Value(input_plan::Score)<<",\"fp16_policy_ms\":0"
        <<",\"fp16_cap\":"<<cap<<",\"fp32_block\":"<<c.mpFp32Block
        <<",\"product_rows\":"<<mp<<",\"product_cols\":"<<np
        <<",\"basis_steps\":"<<(qrSeed?0:steps)
        <<",\"basis_requested\":\""<<BasisName(c.basisProduct)<<"\""
        <<",\"basis_product\":\""<<(qrSeed || !steps?"none":BasisName(product))<<"\""
        <<",\"direct_after_qr\":"<<(!steps?"true":"false")
        <<",\"project_r\":"<<(compactRefresh && steps?"true":"false")
        <<",\"qr_seed\":"<<(qrSeed?"true":"false")<<",\"direct_factor\":"<<(qrSeed?"true":"false")
        <<",\"packed_projection\":"<<(packed?"true":"false")
        <<",\"band_passes\":"<<c.band.passes<<",\"band_width\":"<<c.band.width
        <<",\"device_resident\":true,\"cubeMathType\":0"
        <<",\"fixed_sweeps\":"<<(c.fixed?"true":"false")<<",\"runs\":[";
    bool converged=true;
    std::vector<float> samples;
    float completionMs=0;
    for(int rep=0;rep<c.repeat;++rep) {
        using namespace paco;
        const auto* t=ticks.data()+size_t(rep)*Slots;
        auto ms=[&](int a,int b){return (t[b]-t[a])/50000.f;};
        if(t[Completed]!=paco::version || t[Sweeps]<=c.band.passes || t[Sweeps]>c.sweeps ||
           t[SeedSweeps]>cap || (cap && !t[SeedSweeps]) || (p.low.fixed && t[SeedSweeps]!=cap) ||
           t[Converged]<0 || t[Converged]>1 || t[Weak]<0 || t[Weak]>k)
            throw std::runtime_error("invalid device solve timeline at repeat "+std::to_string(rep)+
                ", version="+std::to_string(t[Completed])+", sweeps="+std::to_string(t[Sweeps])+
                ", band="+std::to_string(c.band.passes)+", seed="+std::to_string(t[SeedSweeps])+
                ", cap="+std::to_string(cap)+", convergence="+std::to_string(t[Converged])+
                ", weak="+std::to_string(t[Weak]));
        converged=converged && t[Converged];
        const float total=c.repeat==1?launchMs:ms(Begin,End);
        samples.push_back(total);
        const float seedMs=cap?ms(Initial,Seed):0;
        metrics<<(rep?",":"")<<"{\"stage1_qr1_ms\":"<<ms(Prepared,Initial)
            <<",\"prepare_ms\":"<<ms(Begin,Prepared)
            <<",\"stage1_seed_ms\":"<<seedMs<<",\"stage1_fp16_ms\":"<<seedMs
            <<",\"stage1_active_pairs\":"<<t[ActivePairs]
            <<",\"stage1_sweeps\":"<<t[SeedSweeps]<<",\"guarded_qr_status\":"<<panel
            <<",\"stage1_converged\":"<<(t[SeedStopped]?"true":"false")<<",\"projections\":[";
        int prev=Seed;
        for(int i=0;i<steps;++i) {
            if(qrSeed) metrics<<"{\"step\":1,\"w_ms\":0,\"qr_ms\":0,\"update_ms\":0}";
            else {
                const int at=Step0+i*5;
                const auto kind=BasisAt(product,i,steps);
                metrics<<(i?",":"")<<"{\"step\":"<<i+1<<",\"product\":\""<<BasisName(kind)
                       <<"\",\"w_ms\":"<<ms(prev,at+2);
                if(kind!=BasisProduct::Fp32) {
                    bool gram=i || !cap;
                    const bool padded=kind==BasisProduct::StructuredFp32 && k%128;
                    float pack=kind==BasisProduct::Rot128 || padded?ms(prev,at):0;
                    float mirror=gram || padded?ms(at+1,at+2):0;
                    metrics<<",\"reuse_pack\":"<<(kind==BasisProduct::Rot128?"true":"false")<<",\"pack_ms\":"<<pack
                           <<",\"cube_ms\":"<<ms(prev,at+2)-pack-mirror<<",\"mirror_ms\":"<<mirror;
                }
                metrics<<",\"qr_ms\":"<<ms(at+2,at+3)<<",\"update_ms\":"<<ms(at+3,at+4)<<"}";
            }
            prev=i?Step0+i*5+4:Refreshed;
        }
        completionMs=weak && shortSide?ms(Restored,End):0;
        metrics<<"],\"refresh_ms\":"<<(steps?ms(qrSeed?Seed:Step0+4,Refreshed):0.f)
            <<",\"stage2_ms\":"<<ms(Seed,prev)<<",\"stage3_fp32_ms\":"<<ms(prev,High)
            <<",\"stage3_sweeps\":"<<t[Sweeps]<<",\"stage3_converged\":"<<(t[Converged]?"true":"false")
            <<",\"refined_tail_rows\":"<<t[Refined]
            <<",\"stage3_finalize_ms\":"<<ms(High,End)<<",\"device_body_ms\":"<<ms(Begin,End)
            <<",\"total_stream_ms\":"<<total<<",\"operator_wall_ms\":"<<wall/c.repeat<<"}";
        std::cout<<"run="<<rep<<" seed="<<t[SeedSweeps]<<" projections="<<steps<<" high="<<t[Sweeps]
                 <<" converged="<<t[Converged]<<" stream_ms="<<total<<std::endl;
    }
    metrics<<"],\"stream_ms\":[";
    for(size_t i=0;i<samples.size();++i) metrics<<(i?",":"")<<samples[i];
    metrics<<"],\"converged\":"<<(converged?"true":"false")<<",\"fp16_sweeps\":"<<actualSeed;
    SaveOutputs(c.output,high.sigma,shortSide,c.computeU?&u:nullptr,m,k,wide,metrics,
                shortSide?weak:0,completionMs);
    metrics<<"}\n";
    if(!metrics) throw std::runtime_error("mixed metrics write failed");
    return converged || c.fixed ? 0 : 2;
}
