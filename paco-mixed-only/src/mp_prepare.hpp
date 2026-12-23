#pragma once
#include "input_contract.hpp"
#include "aclrtlaunch_mp_prepare.h"
#include <cstring>

namespace triangular {
struct Preparation {
    int32_t fields[input_plan::line];
    float ms;
    float Value(int index) const {
        float x;
        std::memcpy(&x,&fields[index],sizeof(x));
        return x;
    }
    void Timings(std::ostream& out) const {
        using namespace input_plan;
        out<<",\"prepare_ms\":"<<ms<<",\"prepare_lane0_ticks\":{\"scan\":"<<fields[ScanTicks]
           <<",\"max_wait\":"<<fields[MaxWaitTicks]<<",\"pack\":"<<fields[PackTicks]
           <<",\"sample\":"<<fields[SampleTicks]<<",\"gram_wait\":"<<fields[GramWaitTicks]
           <<",\"decision\":"<<fields[DecisionTicks]<<"}";
    }
};

// Only the immutable shape/CLI flags select the probe. A single 64-byte
// status line controls the existing host-side ACL executor construction.
inline Preparation PrepareInput(const Config& c,const Config& requested,aclrtStream stream,
                                int n,input_plan::Probe mode,const std::vector<float>& input,
                                const toms25::Buffer& a,const toms25::Buffer& at) {
    using namespace input_plan;
    using toms25::Buffer;
    using toms25::Check;
    Buffer raw(input.size()*4),scratch(workspace*4),status(line*4);
    raw.Upload(input.data());
    toms25::Event begin,end;
    begin.Record(stream);
    Check(aclrtlaunch_mp_prepare(lanes,stream,raw.ptr,a.ptr,at.ptr,scratch.ptr,status.ptr,
                                  requested.rows,requested.cols,n,mode,c.computeU+2*c.computeVt),
          "prepare Jacobi input");
    end.Record(stream);
    Check(aclrtSynchronizeStream(stream),"input preparation");
    Preparation p;
    status.Download(p.fields);
    p.ms=end.Since(begin);
    if(p.fields[Version]!=version) throw std::runtime_error("invalid input preparation status");
    if(p.fields[Magnitude]>=0x7f800000) throw std::runtime_error("nonfinite matrix input");
    if(!p.fields[Magnitude]) {
        const int k=c.cols;
        Buffer sigma(k*4,&scratch,lanes*line*4),shortSide(k*k*4,&raw),longSide(c.rows*k*4,&a);
        std::ofstream out(c.output+"/metrics.json");
        out<<R"({"algorithm":"zero","stream_ms":[],"converged":true)";
        p.Timings(out);
        SaveOutputs(c.output,sigma,c.computeVt?&shortSide:nullptr,c.computeU?&longSide:nullptr,
                    c.rows,k,requested.rows<requested.cols,out,0);
        out<<"}\n";
        if(!out) throw std::runtime_error("zero SVD metrics write failed");
    }
    return p;
}
} // namespace triangular
