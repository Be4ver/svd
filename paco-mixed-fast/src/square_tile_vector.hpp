#pragma once
// A single AIV owns each output row. Sizes and pitches are multiples of
// 32 floats. The tile is never wider than 8192 floats. The caller supplies
// a distinct completion range per invocation and orders consumers by stream.
__aicore__ inline void MpSquareTile(GM_ADDR input,GM_ADDR output,GM_ADDR completion,
                                  int mode,int rows,int width,int pitch) {
#ifdef __DAV_C220_VEC__
    const int lane=GetBlockIdx(),lanes=GetBlockNum();
    GlobalTensor<float> src,dst;
    if(mode!=15) src.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(input));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
    TPipe pipe;
    TBuf<TPosition::VECCALC> storage;
    pipe.InitBuffer(storage,2*8192*sizeof(float));
    auto ub=storage.Get<float>();
    int owned=0;
    if(mode==15) {
        // Initialize a full identity in two or more aligned stripes.
        // MTE3_S prevents reuse of the line containing the diagonal one.
        const int v2s=pipe.FetchEventID(HardEvent::V_S);
        const int s2m3=pipe.FetchEventID(HardEvent::S_MTE3);
        const int m3s=pipe.FetchEventID(HardEvent::MTE3_S);
        Duplicate(ub,0.f,width);
        SetFlag<HardEvent::V_S>(v2s); WaitFlag<HardEvent::V_S>(v2s);
        for(int r=lane;r<rows;r+=lanes) {
            for(int c=0;c<rows;c+=width) {
                const bool diagonal=r>=c && r<c+width;
                if(diagonal) ub.SetValue(r-c,1.f);
                SetFlag<HardEvent::S_MTE3>(s2m3); WaitFlag<HardEvent::S_MTE3>(s2m3);
                DataCopy(dst[static_cast<int64_t>(r)*rows+c],ub,width);
                SetFlag<HardEvent::MTE3_S>(m3s); WaitFlag<HardEvent::MTE3_S>(m3s);
                if(diagonal) ub.SetValue(r-c,0.f);
            }
            ++owned;
        }
    } else {
        // Pack (13) or scatter (14) with disjoint input and output. Each
        // slot is ready after MTE2_MTE3 and free after MTE3_MTE2.
        const int ldIn=mode==13?pitch:width,ldOut=mode==14?pitch:width;
        int ready[2],free[2];
        for(int s=0;s<2;++s) {
            ready[s]=pipe.FetchEventID(HardEvent::MTE2_MTE3);
            free[s]=pipe.FetchEventID(HardEvent::MTE3_MTE2);
            SetFlag<HardEvent::MTE3_MTE2>(free[s]);
        }
        for(int r=lane;r<rows;r+=lanes) {
            const int s=owned&1;
            auto buf=ub[s*8192];
            WaitFlag<HardEvent::MTE3_MTE2>(free[s]);
            DataCopy(buf,src[static_cast<int64_t>(r)*ldIn],width);
            SetFlag<HardEvent::MTE2_MTE3>(ready[s]);
            WaitFlag<HardEvent::MTE2_MTE3>(ready[s]);
            DataCopy(dst[static_cast<int64_t>(r)*ldOut],buf,width);
            SetFlag<HardEvent::MTE3_MTE2>(free[s]);
            ++owned;
        }
        for(int s=0;s<2;++s) WaitFlag<HardEvent::MTE3_MTE2>(free[s]);
    }
    DataSyncBarrier<MemDsbT::DDR>();
    PublishMpVlowLane(completion,lane,0x53515400+mode,owned);
#endif
}
