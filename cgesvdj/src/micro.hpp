#pragma once

#include "aclrtlaunch_cgesvdj_micro.h"
#include "micro/panel.hpp"

// The width-one BatchedCgesvdj panel runs on one AIV, with no MIX launch.
// The standalone copy in micro/ also keeps cgesvdj's separate final check
// and weak-vector completion threshold. Only the last result is unpacked.
static int RunMicro(const Config& c,const std::vector<Complex>& raw,Runtime& runtime) {
    const bcj::Plan p(c.m,c.n,c.wantU,c.wantVh);
    bcj::Chunk chunk(p,raw);
    const int flags=int(p.vectors) | (int(p.normalize)<<1) | (int(p.narrow)<<2) | (p.k<<8);
    Buffer input(chunk.packed.size()*sizeof(float),Buffer::Overwrite),
           output(p.vectors?input.bytes:64,Buffer::Overwrite),
           norms(p.normSize*sizeof(float),Buffer::Overwrite),
           status(c.repeat*bcj::TraceWords*sizeof(uint64_t)+64,Buffer::Overwrite);
    input.Upload(chunk.packed.data());
    Event begin,end;
    struct Run { float ms; int sweeps; bool converged; };
    std::vector<Run> runs;
    bool allConverged=true;
    ACL(aclrtMemset(status.ptr,status.bytes,0xff,status.bytes));
    ACL(aclrtRecordEvent(begin.value,runtime.stream));
    ACL(aclrtlaunch_cgesvdj_micro(1,runtime.stream,input.ptr,norms.ptr,
        p.vectors?output.ptr:nullptr,status.ptr,p.order,p.cols,p.length,
        c.sweeps,c.tolerance,flags,c.repeat));
    ACL(aclrtRecordEvent(end.value,runtime.stream));
    ACL(aclrtSynchronizeStream(runtime.stream));
    float launchMs=0;
    ACL(aclrtEventElapsedTime(&launchMs,begin.value,end.value));
    const auto records=status.Download<uint64_t>();
    int exponent=0;
    std::memcpy(&exponent,records.data()+c.repeat*bcj::TraceWords,sizeof(exponent));
    if(exponent < -188 || exponent > 127) throw std::runtime_error("nonfinite input");
    chunk.scale=std::ldexp(1.,exponent);
    for(int rep=0;rep<c.repeat;++rep) {
        const auto* t=records.data()+rep*bcj::TraceWords;
        const float ms=c.repeat==1?launchMs:
            (t[bcj::LoadCycles]+t[bcj::SolveCycles]+t[bcj::NormalizeCycles]+t[bcj::StoreCycles])/50000.f;
        if(t[bcj::PanelId] || t[bcj::WorkerId] || t[bcj::Sweeps]>uint64_t(c.sweeps))
            throw std::runtime_error("invalid micro AIV completion");
        runs.push_back({ms,int(t[bcj::Sweeps]),t[bcj::LastRotations]==0});
        allConverged=allConverged && runs.back().converged;
    }
    chunk.rawNorms=norms.Download<float>();
    if(p.vectors && (p.k!=1 || p.normalize)) chunk.packed=output.Download<float>();
    chunk.Unpack(c.weak);
    const auto* s=chunk.rawNorms.data();
    const float cutoff=std::max(p.narrow?1.e-7f:bcj::kMinPivotNorm,*std::max_element(s,s+p.k)*c.weak);
    const auto weak=p.normalize?std::count_if(s,s+p.k,[cutoff](float x){return x<=cutoff;}):0;
    fs::create_directories(c.output);
    Write(c.output/"sigma.bin",chunk.sigma);
    if(c.wantU) Write(c.output/"U.bin",chunk.u); else fs::remove(c.output/"U.bin");
    if(c.wantVh) Write(c.output/"Vh.bin",chunk.vh); else fs::remove(c.output/"Vh.bin");
    const auto* t=records.data()+(c.repeat-1)*bcj::TraceWords;
    const auto& last=runs.back();
    const int tasks=(last.sweeps+1)*p.k*(p.k-1)/2;
    std::ofstream trace(c.output/"trace.csv");
    trace<<"engine,core,lane,pipeline_ticks,wait_ticks,pair_tasks,cube_ticks,finalize_ticks,"
           "pair_mte_ticks,arithmetic_and_normalization_ticks,skipped_pairs\n"
         <<"AIV,0,0,"<<t[bcj::LoadCycles]+t[bcj::SolveCycles]+t[bcj::StoreCycles]
         <<",0,"<<tasks<<",0,"<<t[bcj::NormalizeCycles]<<','
         <<t[bcj::LoadCycles]+t[bcj::StoreCycles]<<','<<t[bcj::SolveCycles]<<",0\n";
    std::ofstream metrics(c.output/"metrics.json");
    metrics<<std::setprecision(9)<<std::boolalpha
           <<"{\n  \"algorithm\": \"complex_one_sided_jacobi\", \"cann\": \"8.2.RC1\", \"abi\": "<<cgesvdj::kAbi
           <<",\n  \"plan\": \"adaptive-v2\", \"route\": \"micro-aiv\", \"adaptive_active\": false,"
             "\n  \"plan_reason\": \"micro-aiv\", \"sample_max_cos\": -1, \"sample_small\": 0,"
             "\n  \"block\": 0, \"basis_requested\": \"fp32\", \"basis_product\": \"none\","
             " \"structured_gram_steps\": 0, \"basis_steps\": 0, \"band_passes\": 0,"
             "\n  \"fp16_mode\": \"fixed\", \"fp16_cap\": 0, \"fp16_score\": -1, \"fp16_reason\": \"disabled\","
             "\n  \"skip_unchanged\": false, \"pipeline_mode\": 0, \"initial_sweeps\": 0, \"local_sweeps\": 1,"
             "\n  \"coarse_sweeps\": 0, \"coarse_hf32\": false, \"band_cycle\": false, \"coarse_tolerance\": "
           <<c.coarseTolerance<<",\n  \"rows\": "<<c.m<<", \"cols\": "<<c.n
           <<", \"cores\": 1, \"aiv_count\": 1, \"aic_count\": 0, \"wide_conjugate_transpose\": "<<(c.m>c.n)
           <<",\n  \"cube_refresh\": false, \"kernel_launches\": 1, \"launch_ms\": "<<launchMs
           <<", \"tolerance\": "<<c.tolerance<<", \"weak_relative\": "<<c.weak
           <<",\n  \"scale_exponent\": "<<std::ilogb(chunk.scale)<<", \"timer_hz\": 50000000,"
           <<" \"sweeps\": "<<last.sweeps<<", \"converged\": "<<last.converged
           <<", \"completed_weak_columns\": "<<weak<<", \"completion_qr\": false,\n  \"runs\": [";
    for(size_t i=0;i<runs.size();++i) {
        if(i) metrics<<',';
        metrics<<"{\"kernel_ms\":"<<runs[i].ms<<",\"sweeps\":"<<runs[i].sweeps
               <<",\"probe_ms\":0,\"fp16_sweeps\":0,\"fp16_ms\":0,\"converged\":"<<runs[i].converged<<'}';
    }
    metrics<<"]\n}\n";
    if(!metrics || !trace) throw std::runtime_error("cannot write micro metrics or trace");
    std::cout<<"cgesvdj "<<c.m<<'x'<<c.n<<" sweeps="<<last.sweeps
             <<" converged="<<last.converged<<" kernel_ms="<<last.ms<<'\n';
    return allConverged?0:2;
}
