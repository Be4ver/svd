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
    // Only the mixed seed publishes the last sweep's active pair count.
    std::pair<int,bool> Completion(int* seedActivePairs=nullptr) const {
        std::vector<int32_t> st(status.bytes/4); status.Download(st.data()); const int32_t* p=st.data()+40*8;
        // Only the abort line belongs to completion. Reading the entire
        // per-pair cache here would cause O(nb^2) unnecessary D2H traffic.
        int64_t abortFlag=0;
        auto* line=static_cast<const char*>(sync.ptr)+(4*40+2*nb)*64;
        Check(aclrtMemcpy(&abortFlag,sizeof(abortFlag),line,sizeof(abortFlag),
                          ACL_MEMCPY_DEVICE_TO_HOST),"Jacobi watchdog status");
        if(abortFlag || p[2]!=0x424a5356 || p[0]<1 || p[0]>(profileSweeps ? profileSweeps : 200) || (p[1]!=0&&p[1]!=1))
            throw std::runtime_error("invalid Jacobi completion or dependency watchdog");
        if(seedActivePairs) *seedActivePairs=p[3];
        return {p[0],p[1]!=0};
    }
};
}

static int CheckMpVlowCompletion(const toms25::Buffer& completion,int tag,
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
    return records[3];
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
