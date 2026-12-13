#pragma once
#include "kernel_operator.h"
#include "rotation_copy.hpp"
#include "gram_refinement_options.hpp"

namespace blocked_jacobi {
#ifdef __DAV_C220_VEC__
using namespace AscendC;

struct GramRefinementEvents {
    int m2s,m2v,v2s,s2v,s2m3,m3s,m3m2,v2m2,s2m2;
};

// AIV-only refinement of sparse near-threshold cross pivots. The legacy entry
// reuses UB after R reaches GM; RunLoaded reuses the same R/scratch ranges
// before identity-R initialization. No additional event or GM slot is needed.
// Matching block versions keep both source rows immutable throughout.
class SparseGramRefinement {
public:
    __aicore__ inline void Init(GlobalTensor<float> matrix,GlobalTensor<float> gram,
        LocalTensor<float> scratch,int cp,int rp,int nb,const GramRefinementEvents& e,
        int gramSlotsPerMatrix=0,int block=64)
    {
        b_=matrix; g_=gram; row_=scratch; cp_=cp; rp_=rp;
        gramSlotsPerMatrix_=gramSlotsPerMatrix ? gramSlotsPerMatrix : nb*(nb-1)/2;
        block_=block; d_=2*block;
        m2s_=e.m2s; m2v_=e.m2v; v2s_=e.v2s; s2v_=e.s2v;
        s2m3_=e.s2m3; m3s_=e.m3s; m3m2_=e.m3m2; v2m2_=e.v2m2; s2m2_=e.s2m2;
#if SVD_PROFILE_GRAM_REFINEMENT
        calls_=dots_=totalTicks_=dotTicks_=0;
#endif
    }
    __aicore__ inline bool Run(int taskSlot,int blockA,int blockB,float tol)
    {
#if SVD_PROFILE_GRAM_REFINEMENT
        ++calls_; const uint64_t start=GetSystemCycle();
#endif
        const bool changed=RefineSparseGram(taskSlot,blockA,blockB,tol);
#if SVD_PROFILE_GRAM_REFINEMENT
        totalTicks_+=GetSystemCycle()-start;
#endif
        return changed;
    }
    // A full-pair round also tests pivots inside each diagonal block. A
    // spurious near-threshold Gram entry there cannot be repaired by the
    // cross-only path in later rounds. Only inspect a sparse active tail:
    // dense blocks leave on the first large pivot or at the candidate cap.
    __aicore__ inline bool DiagonalActive(int job, int a, int b, float tol,
                                         LocalTensor<float> g)
    {
        int first[kGramCandidateLimit], second[kGramCandidateLimit], count=0;
        bool borderline=false;
        M2S(); // the owner's MTE2 load of the entire Gram precedes UB scalar reads
        for (int i=0; i<d_; ++i) {
            const float x=g.GetValue(i*d_+i);
            for (int j=i+1; j<d_; ++j) {
                const float v=g.GetValue(i*d_+j);
                const float mag=v<0 ? -v : v;
                const float prod=x*g.GetValue(j*d_+j);
                const float limit=tol*sqrt(prod<0 ? -prod : prod)+1e-30f;
                if (mag<=limit) {
                    // Leave borderline cases to the original vector predicate.
                    if (mag>0.99999f*limit) borderline=true;
                    continue;
                }
                if (mag>kGramRecheckRatio*limit || count==kGramCandidateLimit) return true;
                first[count]=i;
                second[count++]=j;
            }
        }
        if (!count) return borderline;
        // AccurateRowDot uses the still-dead R and temporary UB ranges,
        // never G. The producer holds both block versions until Apply.
        for (int t=0; t<count; ++t) {
            const int i=first[t], j=second[t];
            const int x=(i<block_ ? a : b)*block_ + i%block_;
            const int y=(j<block_ ? a : b)*block_ + j%block_;
            const float dot=AccurateRowDot(job/gramSlotsPerMatrix_,x,y);
            g.SetValue(i*d_+j,dot);
            g.SetValue(j*d_+i,dot);
        }
        S2V(); // first Jacobi gather consumes these UB scalar corrections
        return true;
    }
    // Solver entry: G, thresholds and |cross| are already resident.
    // Their versions are held by the unchanged core-local ParametersJob.
    __aicore__ inline bool RunLoaded(int taskSlot,int blockA,int blockB,
        LocalTensor<float> gram,LocalTensor<float> threshold,LocalTensor<float> absCross)
    {
#if SVD_PROFILE_GRAM_REFINEMENT
        ++calls_; const uint64_t start=GetSystemCycle();
#endif
        auto scratch=row_[24576];
        Div(absCross,absCross,threshold,block_*block_);
        ReduceMax(scratch,absCross,scratch[64],block_*block_,false); V2S();
        const float maximum=scratch.GetValue(0);
        bool changed=false;
        if(maximum>1.0f && maximum<=kGramRecheckRatio)
            changed=RefineEntries(taskSlot,blockA,blockB,gram,threshold);
#if SVD_PROFILE_GRAM_REFINEMENT
        totalTicks_+=GetSystemCycle()-start;
#endif
        return changed;
    }
#if SVD_PROFILE_GRAM_REFINEMENT
    __aicore__ inline uint64_t Calls() const { return calls_; }
    __aicore__ inline uint64_t Dots() const { return dots_; }
    __aicore__ inline uint64_t TotalTicks() const { return totalTicks_; }
    __aicore__ inline uint64_t DotTicks() const { return dotTicks_; }
#endif
private:

    __aicore__ inline float AccurateRowDot(int matrix, int rowA, int rowB)
    {
        // G occupies [0,16384). Dot scratch ends at 28672; all refinement
        // scratch ends below block16's immutable activeMask at 29760.
        auto x=row_[16384], y=row_[17408], p=row_[18432], error=row_[19456];
        auto ah=row_[20480], al=row_[21504], bh=row_[22528], bl=row_[23552];
        auto tmp=row_[24576], sum=row_[25600], v=row_[26624], residual=row_[27648];
        float high=0.0f, low=0.0f;
        const int64_t base=static_cast<int64_t>(matrix)*rp_*cp_;
        for(int col=0;col<cp_;col+=1024) {
            const int count=cp_-col<1024 ? cp_-col : 1024;
            AcquireInputs();
            if(count<1024) { Duplicate(x,0.0f,1024); Duplicate(y,0.0f,1024); }
            SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
            DataCopy(x,b_[base+static_cast<int64_t>(rowA)*cp_+col],count);
            DataCopy(y,b_[base+static_cast<int64_t>(rowB)*cp_+col],count); M2V();
            // Dekker split and error-free product (finite normalized inputs).
            Muls(ah,x,4097.0f,1024); Sub(tmp,ah,x,1024); Sub(ah,ah,tmp,1024); Sub(al,x,ah,1024);
            Muls(bh,y,4097.0f,1024); Sub(tmp,bh,y,1024); Sub(bh,bh,tmp,1024); Sub(bl,y,bh,1024);
            Mul(p,x,y,1024); Mul(error,ah,bh,1024); Sub(error,error,p,1024);
            Mul(tmp,ah,bl,1024); Add(error,error,tmp,1024);
            Mul(tmp,al,bh,1024); Add(error,error,tmp,1024);
            Mul(tmp,al,bl,1024); Add(error,error,tmp,1024);
            // TwoSum tree, then scalar TwoSum for the eight aligned lanes.
            int lanes=1024;
            while(lanes>8) {
                const int half=lanes/2;
                Add(sum,p,p[half],half); Sub(v,sum,p,half);
                Sub(tmp,sum,v,half); Sub(residual,p,tmp,half);
                Sub(tmp,p[half],v,half); Add(residual,residual,tmp,half);
                Add(error,error,error[half],half); Add(error,error,residual,half);
                CopyRotationBuffer(p,sum,half);
                lanes=half;
            }
            V2S();
            for(int i=0;i<lanes;++i) {
                const float value=p.GetValue(i), remainder=error.GetValue(i);
                const float next=high+value, z=next-high;
                low += ((high-(next-z))+(value-z))+remainder;
                high=next;
            }
        }
        return high+low;
    }

    __aicore__ inline bool RefineSparseGram(int taskSlot,int blockA,int blockB,float tol)
    {
        // Preserve the measured block64 eligibility; smaller blocks also
        // cover short rows using AccurateRowDot's existing zero-padded tile.
        if(block_==64 && cp_<1024) return false;
        M3S(); // Scalar reuse of R scratch also waits for the original R DMA.
        auto gg=row_, threshold=row_[16384], ratio=row_[20480], scratch=row_[24576];
        auto diagonal=row_[28672], broadcast=row_[28800];
        AcquireInputs();
        SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
        DataCopy(gg,g_[static_cast<int64_t>(taskSlot)*d_*d_],d_*d_); M2S();
        for(int i=0;i<d_;++i) diagonal.SetValue(i,gg.GetValue(i*d_+i));
        S2V();
        if(block_==64) for(int row=0;row<64;row+=32) {
            Brcb(broadcast,diagonal[row],4,{2,16});
            Copy(broadcast[8],broadcast,uint64_t(8),32,{1,1,2,2});
            Mul(threshold[row*64],diagonal[64],broadcast,uint64_t(64),32,{1,1,0,8,0,2});
            Abs(threshold[row*64],threshold[row*64],2048);
            Sqrt(threshold[row*64],threshold[row*64],2048);
            Muls(threshold[row*64],threshold[row*64],tol,2048);
            Adds(threshold[row*64],threshold[row*64],1e-30f,2048);
            Abs(ratio[row*64],gg[row*128+64],uint64_t(64),32,{1,1,8,16});
        }
        else {
            // Same Brcb stride contract as the small solver's BroadcastRows.
            // Each row scalar occupies eight lanes; src1BlkStride=0 reuses
            // those lanes across this compact block16/block32 cross row.
            Brcb(broadcast,diagonal,block_/8,{1,8});
            Mul(threshold,diagonal[block_],broadcast,static_cast<uint64_t>(block_),block_,
                {1,1,0,static_cast<uint8_t>(block_/8),0,1});
            Abs(threshold,threshold,block_*block_);
            Sqrt(threshold,threshold,block_*block_);
            Muls(threshold,threshold,tol,block_*block_);
            Adds(threshold,threshold,1e-30f,block_*block_);
            Abs(ratio,gg[block_],static_cast<uint64_t>(block_),block_,
                {1,1,static_cast<uint8_t>(block_/8),static_cast<uint8_t>(d_/8)});
        }
        Div(ratio,ratio,threshold,block_*block_);
        ReduceMax(scratch,ratio,scratch[64],block_*block_,false); V2S();
        const float maximum=scratch.GetValue(0);
        if(!(maximum>1.0f && maximum<=kGramRecheckRatio)) return false;
        return RefineEntries(taskSlot,blockA,blockB,gg,threshold);
    }
    __aicore__ inline bool RefineEntries(int taskSlot,int blockA,int blockB,
        LocalTensor<float> gg,LocalTensor<float> threshold)
    {
        int rows[kGramCandidateLimit],columns[kGramCandidateLimit],count=0;
        for(int i=0;i<block_;++i) for(int j=0;j<block_;++j) {
            const float value=gg.GetValue(i*d_+j+block_),limit=threshold.GetValue(i*block_+j);
            if((value<0 ? -value : value)<=limit) continue;
            if(count==kGramCandidateLimit) return false;
            rows[count]=i; columns[count]=j; ++count;
        }
        if(count==0) return false;
        const int matrix=taskSlot/gramSlotsPerMatrix_;
#if SVD_PROFILE_GRAM_REFINEMENT
        dots_+=count; const uint64_t start=GetSystemCycle();
#endif
        for(int k=0;k<count;++k) {
            const float dot=AccurateRowDot(matrix,blockA*block_+rows[k],blockB*block_+columns[k]);
            gg.SetValue(rows[k]*d_+columns[k]+block_,dot);
            gg.SetValue((columns[k]+block_)*d_+rows[k],dot);
        }
#if SVD_PROFILE_GRAM_REFINEMENT
        dotTicks_+=GetSystemCycle()-start;
#endif
        // Corrected G is consumed only by this AIV before ApplyRequest. The
        // AIC cannot consume either old/new R until that unchanged publication.
        S2M3(); DataCopy(g_[static_cast<int64_t>(taskSlot)*d_*d_],gg,d_*d_); M3S(); M3M2();
        return true;
    }


    __aicore__ inline void AcquireInputs()
    { SetFlag<HardEvent::S_MTE2>(s2m2_); WaitFlag<HardEvent::S_MTE2>(s2m2_); }
    __aicore__ inline void M2S()
    { SetFlag<HardEvent::MTE2_S>(m2s_); WaitFlag<HardEvent::MTE2_S>(m2s_); }
    __aicore__ inline void M2V()
    { SetFlag<HardEvent::MTE2_V>(m2v_); WaitFlag<HardEvent::MTE2_V>(m2v_); }
    __aicore__ inline void V2S()
    { SetFlag<HardEvent::V_S>(v2s_); WaitFlag<HardEvent::V_S>(v2s_); }
    __aicore__ inline void S2V()
    { SetFlag<HardEvent::S_V>(s2v_); WaitFlag<HardEvent::S_V>(s2v_); }
    __aicore__ inline void S2M3()
    { SetFlag<HardEvent::S_MTE3>(s2m3_); WaitFlag<HardEvent::S_MTE3>(s2m3_); }
    __aicore__ inline void M3S()
    { SetFlag<HardEvent::MTE3_S>(m3s_); WaitFlag<HardEvent::MTE3_S>(m3s_); }
    __aicore__ inline void M3M2()
    { SetFlag<HardEvent::MTE3_MTE2>(m3m2_); WaitFlag<HardEvent::MTE3_MTE2>(m3m2_); }
    GlobalTensor<float> b_,g_;
    LocalTensor<float> row_;
    int cp_,rp_,gramSlotsPerMatrix_,block_,d_,m2s_,m2v_,v2s_,s2v_,s2m3_,m3s_,m3m2_,v2m2_,s2m2_;
#if SVD_PROFILE_GRAM_REFINEMENT
    uint64_t calls_,dots_,totalTicks_,dotTicks_;
#endif
};
#endif
} // namespace blocked_jacobi
