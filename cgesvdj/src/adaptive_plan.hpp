#pragma once
#include <cstdint>

namespace cgesvdj {
namespace adaptive {
// PACO's input_contract.hpp field numbers and policy, kept local so this
// operator builds on its own. Score and MaxCos are float, other words int32.
constexpr int lanes=40, line=16, samples=16, gram=samples*samples;
constexpr int version=0x53564402;
enum Reason { Standard, Graded, Orthogonal, Concentrated, General, SmallSeed, WeakSeed };
enum Field { Version=0, Pairs, OuterProduct, Score=3, MaxCos, Small, Cap, Steps, ReasonId,
             SampleTicks=12, GramWaitTicks, DecisionTicks, Product };
static_assert(Product+1==line, "one plan cache line");
#if !defined(__DAV_C220_VEC__) && !defined(__DAV_C220_CUBE__)
constexpr const char* Name(int reason) {
    return reason==SmallSeed?"small":reason==WeakSeed?"weak-correlation":reason==Graded?"graded-or-dependent":reason==Orthogonal?"nearly-orthogonal":
           reason==Concentrated?"concentrated":reason==General?"general":"standard";
}
#endif

struct Choice {
    int cap, steps, reason;
};

#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr Choice Choose(int k,int small,float cosine,float score) {
    const int extra=k<=5120?2:3;
    if(small>=samples/4 || cosine>=0.999f) return {0,extra,Graded};
    if(cosine<=1e-5f) return {0,1,Orthogonal};
    if(score>1.8f) return {0,extra,Concentrated};
    return {k==8192?4:(k<1024?1:2),k<=3072?1:extra,General};
}

// A near rank-one panel loses accuracy in repeated Gram/QR projections.
// A direct FP32 solve still checks every column pair. Require at least
// four nonzero sampled columns before making a collinearity decision.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool Direct(int reason,int k,int pairs,float score) {
    return reason==Orthogonal || (reason==Graded && pairs>=6 && score>0.975f*k);
}
} // namespace adaptive

#ifdef __DAV_C220_VEC__
// All 40 AIVs enter for k>=512. The caller releases the plan and recycles
// product at the subsequent MIX barrier. No previous probe state is read.
__aicore__ inline void ProbePlan(Plan p) {
    using namespace adaptive;
    constexpr int span=256,area=samples*span,part=2*gram;
    static_assert((kMaxDimension+lanes-1)/lanes<=span && lanes*part<=6*area);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,7*area*sizeof(float));
    auto u=buffer.Get<float>();
    auto real=u,imag=u[area];
    auto rr=u[2*area],ii=u[3*area],ri=u[4*area],ir=u[5*area];
    auto dots=u[6*area],halves=dots[4*part],sums=halves[2*part];
    auto a=Global<float>(p->a),parts=Global<float>(p->product);
    const int lane=GetBlockIdx(),h=p->h,k=p->k,hp=p->hp,plane=hp*p->kp;
    const int start=h*lane/lanes,count=h*(lane+1)/lanes-start;
    const int64_t begin=GetSystemCycle();

    // Input already contains scaled columns of A or A^H. Sample the 16 bin
    // centers before any Jacobi updates, sorting or work-buffer aliasing.
    Duplicate(u,0.f,2*area);
    PipeBarrier<PIPE_ALL>(); // UB zeros must precede the partial MTE2 loads.
    DataCopyExtParams cp{1,uint32_t(count*4),0,0,0};
    DataCopyPadExtParams<float> pad{true,0,uint8_t((8-count%8)%8),0.f};
    for(int j=0;j<samples;++j) {
        const int col=(2*j+1)*k/(2*samples),offset=col*hp+start;
        DataCopyPad(real[j*span],a[offset],cp,pad);
        DataCopyPad(imag[j*span],a[plane+offset],cp,pad);
    }
    PipeBarrier<PIPE_ALL>(); // All 32 MTE2 slices are ready for vector reads.

    // As in PACO mp_prepare_device.hpp, reduce each 256-wide sample in four
    // groups of 64, then two pairwise stages. Keep both planes of X^H X.
    const BinaryRepeatParams br{1,1,1,32,32,0};
    for(int i=0;i<samples;++i) {
        for(int off=0;off<span;off+=64) {
            const int pivot=i*span+off;
            Mul(rr[off],real[off],real[pivot],uint64_t(64),samples,br);
            Mul(ii[off],imag[off],imag[pivot],uint64_t(64),samples,br);
            Mul(ri[off],imag[off],real[pivot],uint64_t(64),samples,br);
            Mul(ir[off],real[off],imag[pivot],uint64_t(64),samples,br);
        }
        PipeBarrier<PIPE_V>();
        Add(rr,rr,ii,area);
        Sub(ri,ri,ir,area);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(dots[i*64],rr,64,64,1,1,8);
        WholeReduceSum(dots[4*gram+i*64],ri,64,64,1,1,8);
        PipeBarrier<PIPE_V>();
    }
    PairReduceSum(halves,dots,32,64,1,1,8);
    PipeBarrier<PIPE_V>();
    PairReduceSum(sums,halves,16,64,1,1,8);
    PipeBarrier<PIPE_ALL>(); // Publish only completed vector sums through MTE3.
    DataCopy(parts[lane*part],sums,part);
    const int64_t sampled=GetSystemCycle();
    VectorBarrier(); // PROBE_GRAM releases 40 disjoint 512-float GM slices.
    if(lane!=0) return;

    const int64_t gathered=GetSystemCycle();
    DataCopy(u,parts,lanes*part);
    PipeBarrier<PIPE_ALL>(); // Lane 0 reduces all 40 complete slices in UB.
    for(int stride=1;stride<lanes;stride*=2) {
        for(int i=0;i+stride<lanes;i+=2*stride)
            Add(u[i*part],u[i*part],u[(i+stride)*part],part);
        PipeBarrier<PIPE_V>();
    }
    auto meta=u[6*area];
    auto fields=meta.ReinterpretCast<int32_t>();
    Duplicate(meta,0.f,line);
    PipeBarrier<PIPE_ALL>(); // Scalar reads of Gram and scalar plan stores follow V.
    float largest=0.f,sum=0.f,peak=0.f;
    int small=0,pairs=0;
    for(int j=0;j<samples;++j) largest=max(largest,u.GetValue(j*(samples+1)));
    for(int j=0;j<samples;++j) {
        const float x=u.GetValue(j*(samples+1));
        if(x<=largest*0x1p-20f) ++small;
        for(int l=j+1;l<samples;++l) {
            const float y=u.GetValue(l*(samples+1));
            if(x>0 && y>0) {
                const int index=j*samples+l;
                const float re=u.GetValue(index),im=u.GetValue(gram+index);
                const float rho=(re/x)*(re/y)+(im/x)*(im/y);
                sum+=rho;
                peak=max(peak,rho);
                ++pairs;
            }
        }
    }
    const float score=pairs?k*sum/pairs:0.f,cosine=sqrt(peak);
    auto choice=Choose(k,small,cosine,score);
    // Large-grid adaptive-v2 preconditioning policy (kLargePipeline only).
    if(p->reserved2&kLargePipeline) {
        if(choice.reason==Concentrated) {
            if(score>=48.f) {
                // Very low-rank / sharp-spike panels isolate their dominant
                // subspace in a single QR basis step without FP16 seeding.
                choice.steps=1;
                choice.cap=0;
            } else {
                // FP16 seeding rapidly aligns the dominant singular subspace
                // at ~4x lower cost while two FP32 QR steps purify small
                // singular directions and preserve full FP32 orthogonality.
                choice.steps=2;
                choice.cap=4;
            }
        } else if(choice.reason==Graded && p->kp>=7168) {
            choice.steps=2;
        } else if(choice.reason==General && !small && score<=1.45f && cosine<0.075f) {
            // For well-spread panels one basis step is both faster and less
            // susceptible to loss of orthogonality in repeated QR products.
            // Always refresh against the original matrix and verify in FP32.
            choice.steps=1;
            choice.cap=p->kp>5120?4:3;
        }
    }
    // The sample can bypass preconditioning, never the full FP32 sweep.
    if((p->reserved2&kAutoV2) && p->seedCap<=0 && Direct(choice.reason,k,pairs,score))
        choice.steps=0;
    // Explicit legacy --fp16-sweeps auto uses the same 16-column Gram.
    // Only the cap is dynamic. Never override the requested basis steps.
    if(p->reserved2&kSeedProbe) {
        choice.steps=p->basisSteps;
        choice.cap=0;
        if(choice.reason==General) {
            if(k<4096) choice.reason=SmallSeed;
            else if(score<0.5f) choice.reason=WeakSeed;
            else choice.cap=k==8192?4:1;
        }
    }
    fields.SetValue(Version,version);
    fields.SetValue(Pairs,pairs);
    meta.SetValue(Score,score);
    meta.SetValue(MaxCos,cosine);
    fields.SetValue(Small,small);
    fields.SetValue(Cap,choice.cap);
    fields.SetValue(Steps,choice.steps);
    fields.SetValue(ReasonId,choice.reason);
    fields.SetValue(Product,int((p->reserved2>>24)&1u));
    fields.SetValue(SampleTicks,int(sampled-begin));
    fields.SetValue(GramWaitTicks,int(gathered-sampled));
    fields.SetValue(DecisionTicks,int(GetSystemCycle()-gathered));
    PipeBarrier<PIPE_ALL>(); // Plan metadata must reach UB before MTE3 reads.
    DataCopy(Global<float>(p->plan),meta,line);
    PipeBarrier<PIPE_ALL>(); // Release the report before this TPipe is destroyed.
}
#endif
} // namespace cgesvdj
