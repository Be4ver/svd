#include "input_vector.hpp"
#include "input_contract.hpp"

using namespace AscendC;
#ifdef __DAV_C220_VEC__
namespace {
using namespace input_plan;
class Prepare {
    static constexpr int tile=64, area=tile*tile, chunk=8192, span=256;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    LocalTensor<float> u;
    GlobalTensor<float> raw,a,at,parts,report;
    int lane,h,k,n;
    bool wide,needTranspose;

    // UB is reused for several typed views. Make each cross-pipe
    // dependency explicit, including those beyond a helper call.
    template<HardEvent E>
    __aicore__ inline void Ready() {
        const int event=pipe.FetchEventID(E);
        SetFlag<E>(event);
        WaitFlag<E>(event);
    }

    __aicore__ inline int Scan() {
        auto tmp=u[chunk].ReinterpretCast<uint32_t>();
        auto peak=u[2*chunk].ReinterpretCast<int32_t>();
        Duplicate(peak,0,chunk);
        for(int off=lane*chunk;off<h*k;off+=lanes*chunk) {
            input_vector::Load(u,raw[off],1,min(chunk,h*k-off),chunk,1,chunk);
            Ready<HardEvent::MTE2_V>();
            ShiftLeft(tmp,u.ReinterpretCast<uint32_t>(),1u,chunk);
            PipeBarrier<PIPE_V>();
            ShiftRight(tmp,tmp,1u,chunk);
            PipeBarrier<PIPE_V>();
            Max(peak,peak,tmp.ReinterpretCast<int32_t>(),chunk);
            Ready<HardEvent::V_MTE2>();
        }
        PipeBarrier<PIPE_V>();
        return input_vector::Magnitude<chunk>(u[2*chunk],u);
    }

    // The padded H x N matrix and (for an unpacked right refresh) its
    // transpose have disjoint tile owners. No raw input is modified.
    __aicore__ inline void Pack(int exponent) {
        const int blocks=(n+tile-1)/tile, total=blocks*((h+tile-1)/tile);
        auto offsets=u[2*area].ReinterpretCast<uint32_t>();
        auto transposed=u[area];
        if(lane<total && (wide || needTranspose)) {
            for(int i=0;i<tile;++i) offsets.SetValue(i,i*tile*4);
            Ready<HardEvent::S_V>();
            auto indices=offsets.ReinterpretCast<int32_t>();
            for(int i=1;i<tile;++i) Adds(indices[i*tile],indices,4*i,tile);
        }
        for(int id=lane;id<total;id+=lanes) {
            const int r=id/blocks*tile,c=id%blocks*tile;
            const int rows=min(tile,h-r),cols=min(tile,k-c),width=min(tile,n-c);
            if(wide) input_vector::Load(u,raw[c*h+r],cols,rows,h,tile,tile);
            else input_vector::Load(u,raw[r*k+c],rows,cols,k,tile,tile);
            Ready<HardEvent::MTE2_V>();
            input_vector::Normalize(u,transposed,area,exponent);
            if(wide || needTranspose) Gather(transposed,u,offsets,0,area);
            Ready<HardEvent::V_MTE3>();
            input_vector::Store(a[r*n+c],wide?transposed:u,rows,width,n,tile);
            if(needTranspose)
                input_vector::Store(at[c*h+r],wide?u:transposed,width,rows,h,tile);
            PipeBarrier<PIPE_ALL>(); // both stores release this UB tile
        }
    }

    // Each lane handles <=205 coordinates from each sampled vector.
    // Adaptive reads tall-orientation columns, legacy reads raw rows.
    __aicore__ inline void PartialGram(int mode,int exponent) {
        const bool strided=mode==Adaptive && !wide;
        const int length=mode==Adaptive || wide?h:k;
        const int vectors=mode==Adaptive || wide?k:h;
        const int start=length*lane/lanes, count=length*(lane+1)/lanes-start;
        auto tmp=u[area],dots=u[2*area],halfDots=dots[1024],sums=halfDots[512];
        auto idx=u[3*area].ReinterpretCast<uint32_t>();
        Duplicate(u,0.f,area);
        if(strided) for(int i=0;i<count;++i) idx.SetValue(i,i*32);
        Ready<HardEvent::S_V>();
        Ready<HardEvent::V_MTE2>();
        for(int j=0;j<samples;++j) {
            const int id=(2*j+1)*vectors/(2*samples);
            if(strided) {
                DataCopyExtParams cp{uint16_t(count),4,uint32_t((k-1)*4),0,0};
                DataCopyPad(tmp,raw[start*k+id],cp,DataCopyPadExtParams<float>{false,0,0,0.f});
                Ready<HardEvent::MTE2_V>();
                Gather(u[j*span],tmp,idx,0,count);
                Ready<HardEvent::V_MTE2>();
            } else {
                input_vector::Load(u[j*span],raw[id*length+start],1,count,count,1,span);
            }
        }
        Ready<HardEvent::MTE2_V>();
        input_vector::Normalize(u,tmp,area,exponent);
        for(int i=0;i<samples;++i) {
            for(int block=0;block<span;block+=64)
                Mul(tmp[block],u[block],u[i*span+block],uint64_t(64),samples,{1,1,1,32,32,0});
            PipeBarrier<PIPE_V>();
            WholeReduceSum(dots[i*64],tmp,64,64,1,1,8);
            PipeBarrier<PIPE_V>();
        }
        PairReduceSum(halfDots,dots,16,64,1,1,8);
        PipeBarrier<PIPE_V>();
        PairReduceSum(sums,halfDots,8,64,1,1,8);
        Ready<HardEvent::V_MTE3>();
        DataCopy(parts[lanes*line+lane*gram],sums,gram);
    }

    __aicore__ inline void Decide(int mode,LocalTensor<float> meta) {
        DataCopy(u,parts[lanes*line],lanes*gram);
        Ready<HardEvent::MTE2_V>();
        for(int stride=1;stride<lanes;stride*=2) {
            for(int i=0;i+stride<lanes;i+=2*stride)
                Add(u[i*gram],u[i*gram],u[(i+stride)*gram],gram);
            PipeBarrier<PIPE_V>();
        }
        Ready<HardEvent::V_S>();
        float largest=0.f,sum=0.f,peak=0.f;
        int small=0,pairs=0;
        for(int j=0;j<samples;++j) largest=max(largest,u.GetValue(j*(samples+1)));
        for(int j=0;j<samples;++j) {
            const float x=u.GetValue(j*(samples+1));
            if(x<=largest*0x1p-20f) ++small;
            for(int l=j+1;l<samples;++l) {
                const float y=u.GetValue(l*(samples+1));
                if(x>0 && y>0) {
                    const float dot=u.GetValue(j*samples+l);
                    const float rho=(dot/x)*(dot/y);
                    sum+=rho;
                    peak=max(peak,rho);
                    ++pairs;
                }
            }
        }
        const float score=pairs?k*sum/pairs:0.f;
        meta.SetValue(Score,score);
        auto fields=meta.ReinterpretCast<int32_t>();
        if(mode==Adaptive) {
            const float cosine=sqrt(peak);
            const auto choice=Choose(k,small,cosine,score);
            meta.SetValue(MaxCos,cosine);
            fields.SetValue(Small,small);
            fields.SetValue(Cap,choice.cap);
            fields.SetValue(Steps,choice.steps);
            fields.SetValue(ReasonId,choice.reason);
        } else fields.SetValue(Cap,LegacyCap(h,k,wide,score));
    }

    __aicore__ inline void Identity(GlobalTensor<float> dst,int rows,int cols) {
        const int blocks=(cols+tile-1)/tile;
        for(int id=lane;id<blocks*((rows+tile-1)/tile);id+=lanes) {
            const int r=id/blocks*tile,c=id%blocks*tile;
            Duplicate(u,0.f,area);
            Ready<HardEvent::V_S>();
            if(r==c) for(int j=0;j<tile;++j) u.SetValue(j*(tile+1),1.f);
            Ready<HardEvent::S_MTE3>();
            input_vector::Store(dst[r*cols+c],u,min(tile,rows-r),min(tile,cols-c),cols,tile);
            Ready<HardEvent::MTE3_V>();
        }
    }
public:
    __aicore__ inline void Run(GM_ADDR input,GM_ADDR normalized,GM_ADDR transpose,
        GM_ADDR workspace,GM_ADDR result,int rows,int cols,int width,int mode,int outputs) {
        lane=GetBlockIdx();
        h=max(rows,cols); k=min(rows,cols); n=width; wide=rows<cols;
        needTranspose=transpose!=nullptr;
        raw.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
        a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(normalized));
        if(needTranspose) at.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(transpose));
        parts.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace));
        report.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(result));
        pipe.InitBuffer(buffer,128*1024);
        u=buffer.Get<float>();
        auto meta=u[3*chunk];
        auto fields=meta.ReinterpretCast<int32_t>();
        const int64_t begin=GetSystemCycle();
        const int local=Scan();
        Duplicate(meta,0.f,line);
        Ready<HardEvent::V_S>();
        fields.SetValue(Magnitude,local);
        Ready<HardEvent::S_MTE3>();
        DataCopy(parts[lane*line],meta,line);
        const int64_t scanned=GetSystemCycle();
        SyncAll(); // all 40 AIVs publish their own GM maximum, including idle lanes
        const int64_t ready=GetSystemCycle();
        DataCopy(u,parts,lanes*line);
        Ready<HardEvent::MTE2_S>();
        int magnitude=0;
        for(int i=0;i<lanes;++i)
            magnitude=max(magnitude,u.ReinterpretCast<int32_t>().GetValue(i*line+Magnitude));
        Ready<HardEvent::S_MTE2>();
        const int exponent=input_vector::Exponent(magnitude);
        fields.SetValue(Version,version);
        fields.SetValue(Magnitude,magnitude);
        fields.SetValue(ScanTicks,scanned-begin);
        fields.SetValue(MaxWaitTicks,ready-scanned);
        meta.SetValue(Scale,input_vector::Power(exponent));
        meta.SetValue(Score,-1.f);
        meta.SetValue(MaxCos,-1.f);
        if(magnitude==0) {
            // The max barrier released all raw reads. Reuse raw for the
            // short side, normalized for the long side, and parts for sigma.
            if(outputs&1) Identity(a,wide?k:h,wide?h:k);
            if(outputs&2) Identity(raw,k,k);
            if(lane==0) {
                Duplicate(u,0.f,k);
                Ready<HardEvent::V_MTE3>();
                input_vector::Store(parts[lanes*line],u,1,k,k,(k+7)/8*8);
            }
        } else if(magnitude<0x7f800000) {
            Pack(exponent);
            const int64_t packed=GetSystemCycle();
            fields.SetValue(PackTicks,packed-ready);
            if(mode==Legacy && (k<2048 || h>2*k)) fields.SetValue(Cap,0);
            else if(mode!=None) {
                PartialGram(mode,exponent);
                const int64_t sampled=GetSystemCycle();
                SyncAll(); // same predicate on all lanes, lane 0 consumes 40 complete Gram rows
                if(lane==0) {
                    const int64_t gathered=GetSystemCycle();
                    Decide(mode,meta);
                    fields.SetValue(SampleTicks,sampled-packed);
                    fields.SetValue(GramWaitTicks,gathered-sampled);
                    fields.SetValue(DecisionTicks,GetSystemCycle()-gathered);
                }
            }
        }
        Ready<HardEvent::S_MTE3>();
        if(lane==0) DataCopy(report,meta,line);
    }
};
}
#endif

extern "C" __global__ __aicore__ void mp_prepare(GM_ADDR input,GM_ADDR normalized,GM_ADDR transpose,
    GM_ADDR workspace,GM_ADDR result,int32_t rows,int32_t cols,int32_t width,int32_t mode,int32_t outputs) {
    // 8.2's generated stub installs the FFTS address for SyncAll only
    // with a MIX task type. 1:0 still launches only Vector endpoints.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);
#ifdef __DAV_C220_VEC__
    Prepare().Run(input,normalized,transpose,workspace,result,rows,cols,width,mode,outputs);
#endif
}
