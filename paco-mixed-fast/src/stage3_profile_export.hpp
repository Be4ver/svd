#pragma once
#include "stage3_profile_layout.hpp"
#include "band_start.hpp"
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace blocked_jacobi {
inline void ExportStage3Profile(std::ostream& out,bool header,int repetition,
    const std::vector<int64_t>& data,int workers,int blocks,int jobs,int rounds,int qAccumJobs,
                                int maxSweeps,int completedSweeps,bool skipEnabled,BandStart band={0,0}) {
    if(workers<2 || workers%2 || completedSweeps<1 || completedSweeps>maxSweeps ||
       data.size()<static_cast<size_t>(Stage3ProfileLayout::WorkspaceLines(
           workers,blocks,qAccumJobs,skipEnabled,maxSweeps,true))*8)
        throw std::runtime_error("invalid Stage 3 profile workspace or sweep count");
    const char* aivNames[16]={"total_cycles","wait_version_cycles","wait_gram_ack_cycles",
        "wait_apply_ack_cycles","wait_q_release_cycles","pair_decision_cycles","parameters_job_cycles",
        "pair_result_cycles","mailbox_publish_cycles","scheduler_cycles","pairs_skipped","pairs_computed",
        "parameters_calls","wait_calls","pair_result_calls","mailbox_publish_calls"};
    const char* aicNames[16]={"total_cycles","gram_job_cycles","apply_b_job_cycles","q_update_cycles",
        "scheduler_cycles","poll_iterations","gram_job_calls","apply_b_job_calls","q_update_calls",
        "q_service_attempts","q_service_progress","q_version_advances","positive_apply_requests",
        "negative_apply_requests",
#if SVD_REUSE_GRAM_DIAGONAL
        "cross_gram_calls","diagonal_store_pairs"};
#else
        "reserved_0","reserved_1"};
#endif
    // A single CSV header names each role-specific slot. Empty cells mean the
    // counter belongs to the other actor type, never an unmeasured zero.
    if(header) {
        out<<"format_version,rep,sweep,actor,index";
        for(const char* name:aivNames) out<<",aiv_"<<name;
        for(const char* name:aicNames) out<<",aic_"<<name;
        out<<'\n';
    }
    const int base=PairCacheWorkspaceLayout::TotalLines(workers,blocks,qAccumJobs,skipEnabled,maxSweeps);
    const int actors=Stage3ProfileLayout::ActorCount(workers);
    for(int sweep=0;sweep<completedSweeps;++sweep) {
        int64_t decisions=0,computed=0,gramCalls=0,applyCalls=0,requests=0;
        for(int actor=0;actor<actors;++actor) {
            const auto* values=data.data()+Stage3ProfileLayout::CounterOffset(base,sweep,actor,workers,0);
            for(int slot=0;slot<16;++slot) if(values[slot]<0)
                throw std::runtime_error("missing or negative Stage 3 profile field");
            const bool aiv=actor<workers;
            int64_t accounted=0;
            if(aiv) {
                for(int slot=1;slot<=9;++slot) accounted+=values[slot];
                decisions+=values[10]+values[11]; computed+=values[11];
                if(values[12]!=values[11] || values[14]!=values[11] ||
                   values[15]!=2*values[11]+(SVD_FUSED_SKIP ? 1 : 2)*values[10])
                    throw std::runtime_error("Stage 3 AIV call/decision mismatch");
            } else {
                for(int slot=1;slot<=4;++slot) accounted+=values[slot];
                gramCalls+=values[6]; applyCalls+=values[7]; requests+=values[12]+values[13];
                if(values[7]!=values[12] || values[14]+values[15]>values[6] ||
                   (!sweep && values[14]) ||
                   ((!skipEnabled || sweep<band.passes) && (values[14] || values[15])))
                    throw std::runtime_error("Stage 3 AIC call count mismatch");
#if !SVD_REUSE_GRAM_DIAGONAL
                if(values[14] || values[15]) throw std::runtime_error("unexpected diagonal cache counters");
#endif
            }
            if(accounted!=values[0]) throw std::runtime_error("Stage 3 cycle accounting mismatch");
            out<<1<<','<<repetition<<','<<sweep<<','<<(aiv?"aiv":"aic")<<','<<(aiv?actor:actor-workers);
            for(int role=0;role<2;++role) for(int slot=0;slot<16;++slot) {
                out<<',';
                if((role==0)==aiv) out<<values[slot];
            }
            out<<'\n';
        }
        const int64_t expected=static_cast<int64_t>(jobs)*(band.Compact(sweep)?2*band.Radius(sweep):rounds);
        if(decisions!=expected || gramCalls!=computed || requests!=expected || applyCalls>computed)
            throw std::runtime_error("Stage 3 aggregate request/job count mismatch");
    }
    if(!out) throw std::runtime_error("Stage 3 profile CSV write failed");
}
}
