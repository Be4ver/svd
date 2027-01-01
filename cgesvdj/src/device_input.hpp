#pragma once
// Included after Global/Clean and the two kernel barriers in kernel.cpp.
namespace cgesvdj {
#ifdef __DAV_C220_VEC__
// Sample the scaled input, not R. Only AIV 0 reads these positions after
// INPUT_ENERGIES. A nonzero short-only request may still need AV refinement.
__aicore__ inline bool RefreshShort(Plan p,GlobalTensor<float> a,LocalTensor<float> tmp,
                                    float low,float high) {
    if(!high) return false;
    if(low<=high*0x1p-20f) return true;
    const int plane=p->hp*p->kp;
    auto im=tmp[256],norm=tmp[512];
    int empty=0;
    for(int j=0;j<16;++j) {
        const int base=(2*j+1)*p->k/32*p->hp;
        float sum=0.f;
        for(int r=0;r<16;++r) {
            int idx=base+(2*r+1)*p->h/32;
            Clean(a,idx); Clean(a,plane+idx);
            float x=a.GetValue(idx),y=a.GetValue(plane+idx);
            tmp.SetValue(16*j+r,x); im.SetValue(16*j+r,y);
            sum+=x*x+y*y;
        }
        norm.SetValue(j,sum);
        if(!sum) {
            if(++empty>=4) return true;
            continue;
        }
        for(int i=0;i<j;++i) {
            const float ni=norm.GetValue(i);
            if(!ni) continue;
            float re=0.f,ii=0.f;
            for(int r=0;r<16;++r) {
                float u=tmp.GetValue(16*j+r),v=im.GetValue(16*j+r);
                float x=tmp.GetValue(16*i+r),y=im.GetValue(16*i+r);
                re+=u*x+v*y; ii+=u*y-v*x;
            }
            if(re*re+ii*ii>=0.98f*ni*sum) return true;
        }
    }
    return false;
}

// The first cache line is the final decision. Each AIV owns one additional
// line, reused after INPUT_SCALE for its min/max column energy. Input and
// decision survive all replays. Only the private rectangular copy is reset.
__aicore__ inline void PrepareInput(Plan p,int repeat,GM_ADDR metadata) {
    const int64_t start=GetSystemCycle();
    constexpr int tile=8192;
    TPipe pipe;
    TBuf<TPosition::VECCALC> buffer;
    pipe.InitBuffer(buffer,4*tile*sizeof(float));
    auto x=buffer.Get<float>(),y=x[tile],tmp=x[2*tile],sums=x[3*tile];
    const int lane=GetBlockIdx(),workers=2*p->cores,slot=(lane+1)*16;
    const int hp=p->hp,plane=hp*p->kp;
    const bool rect=p->reserved2&kRectQr;
    auto a=Global<float>(rect?p->acube:p->a);
    GlobalTensor<int32_t> info;
    info.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(metadata));
    GlobalTensor<float> stats; stats.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(metadata));
    int peak=0;
    // Gather integer magnitudes without floating-point comparisons. Each
    // 8192-word piece is a multiple of a DMA block, including the last one.
    auto bits=tmp.ReinterpretCast<uint32_t>();
    auto acc=y.ReinterpretCast<int32_t>();
    Duplicate(acc,0,tile);
    PipeBarrier<PIPE_V>();
    for(int off=lane*tile;off<2*plane;off+=workers*tile) {
        int count=min(tile,2*plane-off);
        DataCopy(x,a[off],count);
        PipeBarrier<PIPE_ALL>();
        ShiftLeft(bits,x.ReinterpretCast<uint32_t>(),1u,count);
        PipeBarrier<PIPE_V>();
        ShiftRight(bits,bits,1u,count);
        PipeBarrier<PIPE_V>();
        Max(acc,acc,tmp.ReinterpretCast<int32_t>(),count);
        PipeBarrier<PIPE_ALL>();
    }
    peak=svd_pre::Peak(y,x,tile);
    info.SetValue(slot,peak);
    Clean(info,slot);
    VectorBarrier(); // INPUT_PEAK: all 2*cores private records are visible.
    if(!lane) {
        for(int i=1;i<workers;++i) {
            Clean(info,(i+1)*16);
            peak=max(peak,info.GetValue((i+1)*16));
        }
        info.SetValue(0,svd_pre::ScaleExponent(peak,-1));
        info.SetValue(3,kAbi);
        Clean(info);
    }
    VectorBarrier(); // INPUT_SCALE: only lane zero publishes the exponent.
    Clean(info);
    const int e=info.GetValue(0);
    if(e==svd_pre::invalid) return; // all AIVs leave together, then join MIX.
    float low=0x1p30f,high=0.f;
    const int first=p->k*lane/workers,end=p->k*(lane+1)/workers;
    const int group=tile/hp,parts=hp/64;
    for(int col=first;col<end;col+=group) {
        const int cols=min(group,end-col),n=cols*hp,off=col*hp;
        DataCopy(x,a[off],n);
        DataCopy(y,a[plane+off],n);
        PipeBarrier<PIPE_ALL>();
        svd_pre::Scale(x,n,e);
        svd_pre::Scale(y,n,e);
        PipeBarrier<PIPE_ALL>();
        if(e) {
            DataCopy(a[off],x,n);
            DataCopy(a[plane+off],y,n);
            PipeBarrier<PIPE_ALL>(); // MTE3 releases source rows before squaring.
        }
        Mul(tmp,x,x,n);
        PipeBarrier<PIPE_V>();
        MulAddDst(tmp,y,y,n);
        PipeBarrier<PIPE_V>();
        WholeReduceSum(sums,tmp,64,n/64,1,1,8);
        PipeBarrier<PIPE_ALL>();
        for(int i=0;i<cols;++i) {
            float value=0.f;
            for(int j=0;j<parts;++j) value+=sums.GetValue(i*parts+j);
            low=min(low,value); high=max(high,value);
        }
    }
    stats.SetValue(slot,low); stats.SetValue(slot+1,high);
    Clean(stats,slot);
    VectorBarrier(); // INPUT_ENERGIES: scaled planes and all energy bounds committed.
    if(lane) return;
    for(int i=1;i<workers;++i) {
        Clean(stats,(i+1)*16);
        low=min(low,stats.GetValue((i+1)*16));
        high=max(high,stats.GetValue((i+1)*16+1));
    }
    const bool refine=rect && (p->reserved2&kNoLong) && RefreshShort(p,a,tmp,low,high);
    info.SetValue(1,int(refine));
    stats.SetValue(2,high);
    // The last 64-byte line is AIV0-owned until INPUT_READY. Do not
    // publish an updated descriptor while a lane still uses the old line.
    auto plans=const_cast<__gm__ Args*>(p);
    const float floorRatio=(p->block==32 && p->refresh && p->kp>=512)
        ? max(1.e-14f,p->weakRelative*p->weakRelative) : 1.e-14f;
    for(int i=0;i<repeat*(rect?2:1);++i) {
        plans[i].floorSquared=high*floorRatio;
        if(refine) plans[i].reserved2|=kRefineShort;
        Clean(Global<int32_t>(reinterpret_cast<uint64_t>(plans+i)),48);
    }
    info.SetValue(4,int(GetSystemCycle()-start));
    Clean(info);
}
#endif
} // namespace cgesvdj
