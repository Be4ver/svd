#pragma once

#include "aclrtlaunch_batched_cgesvdj.h"
#include "micro/panel.hpp"

// The width-one BatchedCgesvdj panel runs on one AIV, with no MIX launch.
// The standalone copy in micro/ also keeps cgesvdj's separate final check
// and weak-vector completion threshold. Only the last result is unpacked.
static int RunMicro(const Config& c,const std::vector<Complex>& raw) {
    const bcj::Plan p(c.m,c.n,1,!c.wantU && !c.wantVh,c.wantU,1);
    bcj::Chunk chunk(p);
    chunk.input=raw;
    chunk.Pack(1,1);
    const int flags=int(p.vectors) | (int(p.normalize)<<1);
    Runtime runtime(c.device);
    Buffer input(chunk.packed.size()*sizeof(float)),output(p.vectors?input.bytes:64),
           norms(p.normSize*sizeof(float)),status(bcj::TraceWords*sizeof(uint64_t));
    input.Upload(chunk.packed.data());
    Event begin,end;
    struct Run { float ms; int sweeps; bool converged; };
    std::vector<Run> runs;
    bool allConverged=true;
    for(int rep=0;rep<c.repeat;++rep) {
        ACL(aclrtMemset(status.ptr,status.bytes,0xff,status.bytes));
        ACL(aclrtRecordEvent(begin.value,runtime.stream));
        ACL(aclrtlaunch_batched_cgesvdj(1,runtime.stream,input.ptr,norms.ptr,
            p.vectors?output.ptr:nullptr,status.ptr,1,1,p.order,p.cols,p.length,1,
            c.sweeps,c.tolerance,flags));
        ACL(aclrtRecordEvent(end.value,runtime.stream));
        ACL(aclrtSynchronizeStream(runtime.stream));
        float ms=0;
        ACL(aclrtEventElapsedTime(&ms,begin.value,end.value));
        chunk.trace=status.Download<uint64_t>();
        const auto& t=chunk.trace;
        if(t[bcj::PanelId] || t[bcj::WorkerId] || t[bcj::Sweeps]>uint64_t(c.sweeps))
            throw std::runtime_error("invalid micro AIV completion");
        runs.push_back({ms,int(t[bcj::Sweeps]),t[bcj::LastRotations]==0});
        allConverged=allConverged && runs.back().converged;
    }
    chunk.rawNorms=norms.Download<float>();
    if(p.vectors) chunk.packed=output.Download<float>();
    chunk.Unpack(1,true,c.weak);
    const auto* s=chunk.rawNorms.data();
    const float cutoff=*std::max_element(s,s+p.k)*c.weak;
    const auto weak=p.normalize?std::count_if(s,s+p.k,[cutoff](float x){return x<=cutoff;}):0;
    fs::create_directories(c.output);
    Write(c.output/"sigma.bin",chunk.sigma);
    if(c.wantU) Write(c.output/"U.bin",chunk.u); else fs::remove(c.output/"U.bin");
    if(c.wantVh) Write(c.output/"Vh.bin",chunk.vh); else fs::remove(c.output/"Vh.bin");
    const auto& t=chunk.trace;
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
           <<",\n  \"cube_refresh\": false, \"kernel_launches\": "<<c.repeat
           <<", \"tolerance\": "<<c.tolerance<<", \"weak_relative\": "<<c.weak
           <<",\n  \"scale_exponent\": "<<std::ilogb(chunk.scales[0])<<", \"timer_hz\": 50000000,"
           <<" \"sweeps\": "<<last.sweeps<<", \"converged\": "<<last.converged
           <<", \"completed_weak_columns\": "<<weak<<",\n  \"runs\": [";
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
