#pragma once
#include "input_contract.hpp"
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

inline void WriteZero(const Config& c,const Config& requested,const Preparation& p,float launchMs,
                      const toms25::Buffer& scratch,const toms25::Buffer& raw,const toms25::Buffer& a) {
    using namespace input_plan;
    using toms25::Buffer;
    if(!p.fields[Magnitude]) {
        const int k=c.cols;
        Buffer sigma(k*4,&scratch,lanes*line*4),shortSide(k*k*4,&raw),longSide(c.rows*k*4,&a);
        std::ofstream out(c.output+"/metrics.json");
        out<<R"({"algorithm":"zero","kernel_launches":1,"stream_includes_prepare":true,"stream_ms":[],"converged":true)";
        out<<",\"launch_ms\":"<<launchMs;
        p.Timings(out);
        SaveOutputs(c.output,sigma,c.computeVt?&shortSide:nullptr,c.computeU?&longSide:nullptr,
                    c.rows,k,requested.rows<requested.cols,out,0);
        out<<"}\n";
        if(!out) throw std::runtime_error("zero SVD metrics write failed");
    }
}
} // namespace triangular
