#pragma once
#include "kernel_operator.h"
#include "rotation_copy.hpp"
#include "gram_refinement_options.hpp"
#include "jacobi_floor.hpp"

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
    __aicore__ inline float Denominator(float x) {
        const float a=x<0?-x:x;
        return a<kBlockGramFloor?kBlockGramFloor:a;
    }
public:
    __aicore__ inline void Init(GlobalTensor<float> matrix,GlobalTensor<float> gram,
        LocalTensor<float> scratch,int cp,int rp,const GramRefinementEvents& e,int block)
    {
        b_=matrix; g_=gram; row_=scratch; cp_=cp; rp_=rp;
        matrix_=0;
        block_=block; d_=2*block;
        m2s_=e.m2s; m2v_=e.m2v; v2s_=e.v2s; s2v_=e.s2v;
        s2m3_=e.s2m3; m3s_=e.m3s; m3m2_=e.m3m2; v2m2_=e.v2m2; s2m2_=e.s2m2;
#if SVD_PROFILE_GRAM_REFINEMENT
        calls_=dots_=totalTicks_=dotTicks_=0;
#endif
    }
    // The queue's scratch index no longer identifies the matrix in a batch.
    __aicore__ inline void SelectMatrix(int matrix) { matrix_ = matrix; }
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
    __aicore__ inline bool DiagonalActive(int /*taskSlot*/, int a, int b, float tol,
                                         LocalTensor<float> g,LocalTensor<uint32_t> ai,
                                         LocalTensor<uint32_t> bi)
    {
        int first[kGramCandidateLimit], second[kGramCandidateLimit], count=0;
        bool borderline=false;
        M2S(); // the owner's MTE2 load of the entire Gram precedes UB scalar reads
#if SVD_MASKED_REFINEMENT
        // Most dense first rounds have a large first pivot. Avoid forming a
        // bitmap in that case. The test below is also in the scalar scan.
        const float firstMag=g.GetValue(1), prod0=Denominator(g.GetValue(0))*Denominator(g.GetValue(d_+1));
        if ((firstMag<0?-firstMag:firstMag)>kGramRecheckRatio*
                (tol*sqrt(prod0<0?-prod0:prod0)+1e-30f)) return true;
        // G occupies [0,16384). Until R is initialized, tile the
        // upper triangle into at most three 64 x 64 bitmaps (00,01,11).
        // All workspace, including the 3 * 512-byte masks, ends at 26240.
        auto diag=row_[16384], broadcast=row_[16512];
        auto limit=row_[17664], magnitude=row_[21760];
        auto mask=row_[25856].ReinterpretCast<uint8_t>();
        Gather(diag,g,ai,0,block_);
        Gather(diag[block_],g,bi,0,block_);
        Abs(diag,diag,d_); Maxs(diag,diag,kBlockGramFloor,d_);
        Brcb(broadcast,diag,d_/8,{1,8});
        const int side=d_==128?64:d_,entries=side*side;
        for(int tile=0;tile<(d_==128?3:1);++tile) {
            const int row=tile==2?64:0,col=tile==0?0:64;
            Mul(limit,diag[col],broadcast[8*row],static_cast<uint64_t>(side),side,
                {1,1,0,static_cast<uint8_t>(side/8),0,1});
            Abs(limit,limit,entries);
            Sqrt(limit,limit,entries);
            // A conservative prefilter only. All selected entries, including
            // the borderline region, still use the original scalar test.
            Muls(limit,limit,0.9f*tol,entries);
            Adds(limit,limit,0.9e-30f,entries);
            Abs(magnitude,g[d_*row+col],static_cast<uint64_t>(side),side,
                {1,1,static_cast<uint8_t>(side/8),static_cast<uint8_t>(d_/8)});
            Compare(mask[512*tile],magnitude,limit,CMPMODE::GT,entries);
        }
        V2S();
#endif
        for (int i=0; i<d_-1; ++i) {
            const float x=g.GetValue(i*d_+i);
#if SVD_MASKED_REFINEMENT
            uint64_t bits=0,upper=0;
            if (i<63) {
                bits=d_==32?mask.ReinterpretCast<uint32_t>().GetValue(i):
                             mask.ReinterpretCast<uint64_t>().GetValue(i);
                bits&=(~uint64_t(0))<<(i+1);
            }
            if(d_==128) {
                upper=mask.ReinterpretCast<uint64_t>().GetValue(64+i);
                if(i>=64) upper&=(~uint64_t(0))<<(i-63);
            }
#endif
            for (int k=i+1; k<d_; ++k) {
                int j=k;
#if SVD_MASKED_REFINEMENT
                if (bits) {
                    j=FirstBit(bits);
                    bits&=bits-1;
                } else if (upper) {
                    j=64+FirstBit(upper);
                    upper&=upper-1;
                } else break;
#endif
                const float v=g.GetValue(i*d_+j);
                const float mag=v<0 ? -v : v;
                const float prod=Denominator(x)*Denominator(g.GetValue(j*d_+j));
                const float limit=tol*sqrt(prod<0 ? -prod : prod)+1e-30f;
                if (mag<=limit) {
                    // Leave borderline cases to the original vector predicate.
                    if (mag>0.99999f*limit) borderline=true;
                    continue;
                }
                if (mag>kGramRecheckRatio*limit || count==kGramCandidateLimit) {
#if SVD_MASKED_REFINEMENT
                    S2V();
#endif
                    return true;
                }
                first[count]=i;
                second[count++]=j;
            }
        }
#if SVD_MASKED_REFINEMENT
        S2V(); // finished reading the mask before vector workspace reuse
#endif
        if (!count) return borderline;
        // AccurateRowDot uses the still-dead R and temporary UB ranges,
        // never G. The producer holds both block versions until Apply.
        for (int t=0; t<count; ++t) {
            const int i=first[t], j=second[t];
            const int x=(i<block_ ? a : b)*block_ + i%block_;
            const int y=(j<block_ ? a : b)*block_ + j%block_;
            const float dot=AccurateRowDot(matrix_,x,y);
            g.SetValue(i*d_+j,dot);
            g.SetValue(j*d_+i,dot);
#if SVD_MASKED_REFINEMENT
            // Do not circulate a complete identity rotation when every
            // candidate was a false positive. Ambiguous entries still run
            // the original vector test, including the borderline flag above.
            const float prod=Denominator(g.GetValue(i*d_+i))*Denominator(g.GetValue(j*d_+j));
            const float bound=tol*sqrt(prod<0?-prod:prod)+1e-30f;
            if ((dot<0?-dot:dot)>=0.9f*bound) borderline=true;
#endif
        }
        S2V(); // first Jacobi gather consumes these UB scalar corrections
#if SVD_MASKED_REFINEMENT
        return borderline;
#else
        return true;
#endif
    }
    // Solver entry: G, thresholds and |cross| are already resident.
    // Their versions are held by the unchanged core-local ParametersJob.
    __aicore__ inline bool RunLoaded(int taskSlot,int blockA,int blockB,
        LocalTensor<float> gram,LocalTensor<float> threshold,LocalTensor<float> absCross,
        LocalTensor<uint8_t> mask)
    {
#if SVD_PROFILE_GRAM_REFINEMENT
        ++calls_; const uint64_t start=GetSystemCycle();
#endif
        // d=128 stores the 4096-bit comparison mask at [24576,24704).
        auto scratch=row_[25088];
        Div(absCross,absCross,threshold,block_*block_);
        ReduceMax(scratch,absCross,scratch[64],block_*block_,false); V2S();
        const float maximum=scratch.GetValue(0);
        bool changed=false;
        if(maximum>1.0f && maximum<=kGramRecheckRatio)
            changed=RefineEntries(taskSlot,blockA,blockB,gram,threshold,&mask);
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
#if SVD_MASKED_REFINEMENT
    __aicore__ inline int FirstBit(uint64_t bits) {
        return 63-ScalarCountLeadingZero(bits & (uint64_t(0)-bits));
    }
#endif

    __aicore__ inline float AccurateRowDot(int matrix, int rowA, int rowB)
    {
        // G occupies [0,16384). Dot scratch ends at 28672; all refinement
        // scratch ends below block16's immutable activeMask at 29760.
        auto x=row_[16384], error=row_[19456], ah=row_[20480];
        auto tmp=row_[24576], v=row_[26624], residual=row_[27648];
        float high=0.0f, low=0.0f;
        const int64_t base=static_cast<int64_t>(matrix)*rp_*cp_;
        for(int col=0;col<cp_;col+=1024) {
            const int count=cp_-col<1024 ? cp_-col : 1024;
            auto p=row_[18432], sum=row_[25600];
#if SVD_TRIM_REFINEMENT
            // Only remove leading TwoSum levels whose second operand is
            // identically zero. Keep the eight final lanes in the same order.
            const int span=count>512 ? 1024 : count>256 ? 512 : count>128 ? 256 :
                           count>64 ? 128 : count>32 ? 64 : 32;
            auto y=x[span], bh=ah[span], al=row_[22528], bl=al[span];
            AcquireInputs();
            if(count<span) Duplicate(x,0.0f,2*span);
#else
            constexpr int span=1024;
            auto y=row_[17408], al=row_[21504], bh=row_[22528], bl=row_[23552];
            AcquireInputs();
            if(count<1024) { Duplicate(x,0.0f,1024); Duplicate(y,0.0f,1024); }
#endif
            SetFlag<HardEvent::V_MTE2>(v2m2_); WaitFlag<HardEvent::V_MTE2>(v2m2_);
            DataCopy(x,b_[base+static_cast<int64_t>(rowA)*cp_+col],count);
            DataCopy(y,b_[base+static_cast<int64_t>(rowB)*cp_+col],count); M2V();
            // Dekker split and error-free product (finite normalized inputs).
#if SVD_TRIM_REFINEMENT
            // Contiguous [x,y], [ah,bh] and [al,bl]. The split scratch
            // temporarily includes sum, which is dead until the reduction.
            Muls(ah,x,4097.0f,2*span); Sub(tmp,ah,x,2*span);
            Sub(ah,ah,tmp,2*span); Sub(al,x,ah,2*span);
#else
            Muls(ah,x,4097.0f,1024); Sub(tmp,ah,x,1024); Sub(ah,ah,tmp,1024); Sub(al,x,ah,1024);
            Muls(bh,y,4097.0f,1024); Sub(tmp,bh,y,1024); Sub(bh,bh,tmp,1024); Sub(bl,y,bh,1024);
#endif
            Mul(p,x,y,span); Mul(error,ah,bh,span); Sub(error,error,p,span);
            Mul(tmp,ah,bl,span); Add(error,error,tmp,span);
            Mul(tmp,al,bh,span); Add(error,error,tmp,span);
            Mul(tmp,al,bl,span); Add(error,error,tmp,span);
            // TwoSum tree, then scalar TwoSum for the eight aligned lanes.
            int lanes=span;
            while(lanes>8) {
                const int half=lanes/2;
                Add(sum,p,p[half],half); Sub(v,sum,p,half);
                Sub(tmp,sum,v,half); Sub(residual,p,tmp,half);
                Sub(tmp,p[half],v,half); Add(residual,residual,tmp,half);
                Add(error,error,error[half],half); Add(error,error,residual,half);
#if SVD_TRIM_REFINEMENT
                auto previous=p;
                p=sum;
                sum=previous;
#else
                CopyRotationBuffer(p,sum,half);
#endif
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
        for(int i=0;i<d_;++i) diagonal.SetValue(i,Denominator(gg.GetValue(i*d_+i)));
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
        LocalTensor<float> gg,LocalTensor<float> threshold,LocalTensor<uint8_t>* selection=nullptr)
    {
        int rows[kGramCandidateLimit],columns[kGramCandidateLimit],count=0;
#if SVD_MASKED_REFINEMENT
        if (selection) {
            // CrossActive published this exact predicate with V_S. A second
            // V_S in RunLoaded covers the ratio test. Read all bit positions
            // before AccurateRowDot reuses the d=128 mask's UB range.
            auto words=selection->ReinterpretCast<uint64_t>();
            for(int i=0;i<block_*block_/64;++i) {
                uint64_t bits=words.GetValue(i);
                while(bits) {
                    if (count==kGramCandidateLimit) { S2V(); return false; }
                    const int pos=64*i+FirstBit(bits);
                    bits&=bits-1;
                    rows[count]=pos/block_;
                    columns[count++]=pos%block_;
                }
            }
            S2V();
        } else
#endif
        for(int i=0;i<block_;++i) for(int j=0;j<block_;++j) {
            const float value=gg.GetValue(i*d_+j+block_),limit=threshold.GetValue(i*block_+j);
            if((value<0 ? -value : value)<=limit) continue;
            if(count==kGramCandidateLimit) return false;
            rows[count]=i; columns[count]=j; ++count;
        }
        if(count==0) return false;
#if SVD_PROFILE_GRAM_REFINEMENT
        dots_+=count; const uint64_t start=GetSystemCycle();
#endif
        for(int k=0;k<count;++k) {
            const float dot=AccurateRowDot(matrix_,blockA*block_+rows[k],blockB*block_+columns[k]);
            gg.SetValue(rows[k]*d_+columns[k]+block_,dot);
            gg.SetValue((columns[k]+block_)*d_+rows[k],dot);
        }
#if SVD_PROFILE_GRAM_REFINEMENT
        dotTicks_+=GetSystemCycle()-start;
#endif
        // The fused caller immediately publishes the scalar corrections to
        // the local vector pipe. Only the separate second solve reloads G.
#if SVD_MASKED_REFINEMENT
        if (selection) return true;
#endif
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
    int cp_,rp_,matrix_,block_,d_,m2s_,m2v_,v2s_,s2v_,s2m3_,m3s_,m3m2_,v2m2_,s2m2_;
#if SVD_PROFILE_GRAM_REFINEMENT
    uint64_t calls_,dots_,totalTicks_,dotTicks_;
#endif
};
#endif
} // namespace blocked_jacobi
