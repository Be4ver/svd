#pragma once
#include "aclrtlaunch_mp_micro.h"


// An entire solve fits in one AIV's UB. The single event interval includes
// the row order (if requested), QR, compensated projection, sweeps and output.
namespace triangular {
inline std::pair<int,bool> MicroStatus(const int32_t* p,int n,int maxSweeps) {
    if(p[0]!=0x4d535644 || p[1]!=n || p[2]<(n!=64 && p[5]==1?0:1) || p[2]>maxSweeps || (p[3]!=0 && p[3]!=1))
        throw std::runtime_error("invalid small Jacobi completion");
    return {p[2],p[3]!=0};
}

inline std::pair<int,bool> MicroCompletion(const toms25::Buffer& done,int maxSweeps,int& refined) {
    int32_t status[8];
    done.Download(status);
    refined=status[4];
    if(refined<0 || refined>8 || (refined && !status[3]))
        throw std::runtime_error("invalid tail refinement count");
    return MicroStatus(status,64,maxSweeps);
}


inline int RunSmall(const Config& c,const std::vector<float>& input,int n,aclrtStream stream,bool sortRows) {
    using toms25::Buffer;
    using toms25::Check;
    const int h=std::max(c.rows,c.cols),k=std::min(c.rows,c.cols);
    const bool wide=c.rows<c.cols, wantShort=wide?c.computeU:c.computeVt, wantLong=wide?c.computeVt:c.computeU;
    const size_t bytes=input.size()*sizeof(float);
    Buffer a(bytes),sigma(k*4),left(wantLong?bytes:0),vt(wantShort?k*k*4:0),done(size_t(c.repeat)*32),samples(size_t(c.repeat)*8);
    a.Upload(input.data());
    std::ofstream out(c.output+"/metrics.json");
    out<<std::setprecision(9)<<R"({"kernel_launches":1,"precision":"mixed","algorithm":"aiv_givens_compensated","compute_u":)"
       <<(c.computeU?"true":"false")<<",\"compute_vt\":"<<(c.computeVt?"true":"false")
       <<",\"logical_k\":"<<k<<",\"working_k\":"<<n<<",\"runs\":[";
    std::vector<float> times;
    bool ok=true;
    int completed=0;
    Check(aclrtMemset(done.ptr,done.bytes,0xff,done.bytes),"small SVD sentinel");
    toms25::Event start,end;
    start.Record(stream);
    Check(aclrtlaunch_mp_micro(1,stream,a.ptr,sigma.ptr,vt.ptr,left.ptr,done.ptr,n,1.f,
                              c.tol,c.sweeps,sortRows,c.rows,c.cols,c.repeat,samples.ptr),"small Jacobi");
    end.Record(stream);
    Check(aclrtSynchronizeStream(stream),"small SVD completion");
    const float elapsed=end.Since(start);
    std::vector<int32_t> records(done.bytes/4);
    std::vector<int64_t> ticks(c.repeat);
    done.Download(records.data());
    samples.Download(ticks.data());
    for(int i=0;i<c.repeat && ok;++i){
        auto status=records.data()+size_t(i)*8;
        if(status[5]<0) throw std::runtime_error("nonfinite matrix input");
        const auto result=MicroStatus(status,n,c.sweeps);
        completed=status[4];
        if(completed<0 || completed>k) throw std::runtime_error("invalid small basis completion");
        ok=result.second;
        times.push_back(c.repeat==1?elapsed:ticks[i]/50000.f);
        out<<(i?",":"")<<"{\"stage1_sweeps\":0,\"stage3_sweeps\":"<<result.first
           <<",\"stage3_converged\":"<<(ok?"true":"false")<<",\"total_stream_ms\":"<<times.back()<<"}";
    }
    out<<"],\"launch_ms\":"<<elapsed<<",\"stream_ms\":[";
    for(size_t i=0;i<times.size();++i) out<<(i?",":"")<<times[i];
    out<<"],\"converged\":"<<(ok?"true":"false");
    SaveOutputs(c.output,sigma,wantShort?&vt:nullptr,wantLong?&left:nullptr,h,k,wide,out,completed);
    out<<"}\n";
    if(!out) throw std::runtime_error("small SVD metrics write failed");
    return ok?0:2;
}
} // namespace triangular
