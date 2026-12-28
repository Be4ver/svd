#pragma once

#include "input_contract.hpp"
#include "input_vector.hpp"
#include "solve_product.hpp"

namespace paco {
// The temporary column and the vote lines occupy the now-dead probe buffer.
// Nothing is committed to the output until every AIV has checked its rows.
constexpr int rankVote=input_plan::workspace-input_plan::line;

#ifdef __DAV_C220_VEC__
class RankOne {
    static constexpr int lanes=input_plan::lanes,line=input_plan::line,limit=8192;
    static_assert(lanes*line+lanes*208<=rankVote);
    TPipe pipe;
    TBuf<TPosition::VECCALC> buf;
    LocalTensor<float> x,y,row,tmp,err;
    GlobalTensor<float> a,work;
    int h,k,lane;

    // Gather a complete column in disjoint ranges, then replicate it in UB.
    // Each four-byte read occupies one 32-byte block in UB.
    __aicore__ inline void Column(int col) {
        const int pitch=(h+8*lanes-1)/(8*lanes)*8;
        const int start=lane*pitch,count=min(pitch,h-start);
        Duplicate(x,0.f,pitch);
        PipeBarrier<PIPE_ALL>();
        if(count>0) {
            DataCopyExtParams read{uint16_t(count),4,uint32_t((k-1)*4),0,0};
            DataCopyPad(tmp,a[start*k+col],read,DataCopyPadExtParams<float>{false,0,0,0.f});
            PipeBarrier<PIPE_ALL>();
            for(int i=0;i<count;++i) x.SetValue(i,tmp.GetValue(8*i));
            PipeBarrier<PIPE_ALL>();
        }
        DataCopy(work[lanes*line+start],x,pitch);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        DataCopy(x,work[lanes*line],(h+7)/8*8);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline float Normalize(LocalTensor<float> v,int size,float sign) {
        Mul(tmp,v,v,size);
        ReduceSum(row,tmp,err,size);
        PipeBarrier<PIPE_ALL>();
        const float norm=sqrt(row.GetValue(0));
        Muls(v,v,sign/norm,size);
        PipeBarrier<PIPE_ALL>();
        return norm;
    }

    // The normalized vector v is the desired first column. With
    // z=v+sign(v0)e0, H=I-zz^T/(1+|v0|) maps e0 to -sign(v0)v.
    // Set the first column explicitly to select v, then retain only the
    // first k columns of H. Write the transpose directly for right factors.
    __aicore__ inline void Basis(GM_ADDR output,LocalTensor<float> v,int height,bool transpose) {
        GlobalTensor<float> dst;
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(output));
        const int rows=transpose?k:height,cols=transpose?height:k,pitch=(cols+7)/8*8;
        const float v0=v.GetValue(0),sign=v0<0.f?-1.f:1.f;
        const float coefficient=-1.f/(1.f+sign*v0);
        v.SetValue(0,v0+sign);
        PipeBarrier<PIPE_ALL>();
        for(int i=lane;i<rows;i+=lanes) {
            const float vi=v.GetValue(i);
            if(transpose && !i) {
                Muls(row,v,1.f,cols);
                PipeBarrier<PIPE_ALL>();
                row.SetValue(0,v0);
            } else {
                Muls(row,v,coefficient*vi,cols);
                PipeBarrier<PIPE_ALL>();
                if(i<cols) row.SetValue(i,row.GetValue(i)+1.f);
                if(!transpose) row.SetValue(0,i?vi:v0);
            }
            PipeBarrier<PIPE_ALL>();
            input_vector::Store(dst[i*cols],row,1,cols,cols,pitch);
            PipeBarrier<PIPE_ALL>();
        }
    }

public:
    __aicore__ inline void Run(Plan p,float scale,GM_ADDR times) {
        h=p->m; k=p->k; lane=GetBlockIdx();
        pipe.InitBuffer(buf,5*limit*sizeof(float));
        x=buf.Get<float>(); y=x[limit]; row=y[limit]; tmp=row[limit]; err=tmp[limit];
        a.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p->a));
        work.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p->parts));
        Column(k/(2*input_plan::samples));
        int at=0;
        float peak=0.f;
        for(int i=0;i<h;++i) {
            const float mag=abs(x.GetValue(i));
            if(mag>peak) { peak=mag; at=i; }
        }
        const int pitch=(k+7)/8*8;
        const float pivot=x.GetValue(at);
        input_vector::Load(y,a[at*k],1,k,k,1,pitch);
        PipeBarrier<PIPE_ALL>();
        // The sample is only a hint. Require every FP32 minor formed with
        // this pivot to vanish. Multiplying through avoids division and
        // does not introduce a tolerance for small independent entries.
        Duplicate(err,0.f,pitch);
        PipeBarrier<PIPE_ALL>();
        for(int i=lane;i<h;i+=lanes) {
            input_vector::Load(row,a[i*k],1,k,k,1,pitch);
            PipeBarrier<PIPE_ALL>();
            Muls(tmp,y,x.GetValue(i),pitch);
            Muls(row,row,pivot,pitch);
            Sub(row,row,tmp,pitch);
            Abs(row,row,pitch);
            Max(err,err,row,pitch);
            PipeBarrier<PIPE_ALL>();
        }
        ReduceMax(row,err,tmp,pitch,false);
        PipeBarrier<PIPE_ALL>();
        // Normalization bounds every entry by two. A small first sample
        // is not a reliable pivot, so it always takes the regular solve.
        const bool ok=peak>=0x1p-12f && row.GetValue(0)==0.f;
        row.SetValue(0,ok?1.f:0.f);
        PipeBarrier<PIPE_ALL>();
        DataCopy(work[lane*line],row,line);
        PipeBarrier<PIPE_ALL>();
        SyncAll();
        DataCopy(row,work,lanes*line);
        PipeBarrier<PIPE_ALL>();
        bool all=true;
        for(int i=0;i<lanes;++i) all=all && row.GetValue(i*line)==1.f;
        if(!lane) {
            row.ReinterpretCast<int32_t>().SetValue(0,all?1:0);
            PipeBarrier<PIPE_ALL>();
            DataCopy(work[rankVote],row,line);
            PipeBarrier<PIPE_ALL>();
        }
        if(!all) return;
        const float nx=Normalize(x,h,1.f);
        const float ny=Normalize(y,k,pivot<0.f?-1.f:1.f);
        if(!lane) {
            GlobalTensor<float> sigma;
            sigma.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(p->high.sigma));
            Duplicate(row,0.f,pitch);
            PipeBarrier<PIPE_ALL>();
            row.SetValue(0,(nx/peak)*ny*scale);
            PipeBarrier<PIPE_ALL>();
            input_vector::Store(sigma,row,1,k,k,pitch);
            PipeBarrier<PIPE_ALL>();
            Stamp(times,Restored);
        }
        if(p->wantLong) Basis(p->longSide,x,h,p->wide);
        if(p->wantShort) Basis(p->shortSide,y,k,!p->wide);
    }
};
#endif
} // namespace paco
