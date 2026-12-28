#pragma once
#include "../../small_complex.hpp"
#include "../../svd_input.hpp"
#include "aclrtlaunch_mp_micro.h"
#include "aclrtlaunch_mp_ring.h"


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
    const bool narrow=n>1 && c.adaptive && bcj::Narrow(h,k,false);
    // FinishRows takes the row view of a square, whereas the compensated
    // solver and SaveOutputs use its column view.
    const bool wide=c.rows<c.cols || (narrow && c.rows==c.cols);
    const bool wantShort=wide?c.computeU:c.computeVt, wantLong=wide?c.computeVt:c.computeU;
    // The one-column path reduces a padded, power-of-two scaled vector.
    // Use double for the host scale so even FP32 subnormals can be inputs.
    const bool ring=narrow && bcj::UseRing(h,k,false);
    const int length=(h+7)/8*8+(narrow && wantShort?(k+7)/8*8:0);
    double restore=1.;
    std::vector<float> vector;
    if(n==1 || narrow) {
        const uint32_t bits=svd_input::PeakBits(input.data(),input.size());
        if(bits>=svd_input::kInfinity) throw std::runtime_error("nonfinite matrix input");
        const float peak=svd_input::Magnitude(bits);
        if(peak) restore=std::ldexp(1.,std::ilogb(peak)-(ring?39:0));
        vector.resize(length*(ring?(k+1)/2*2:k));
        const double inv=1./restore;
        for(int i=0;i<k;++i) {
            for(int j=0;j<h;++j) vector[i*length+j]=float(double(input[wide?i*h+j:j*k+i])*inv);
            if(narrow && wantShort) vector[i*length+(h+7)/8*8+i]=1.f;
        }
    }
    const size_t bytes=(vector.empty()?input.size():vector.size())*sizeof(float);
    Buffer a(bytes),sigma(n==1 || narrow?(k+7)/8*32:k*4),left(wantLong || (narrow && wantShort)?bytes:0),vt(!narrow && wantShort?(n==1?32:k*k*4):0),
           done(size_t(c.repeat)*32),samples(size_t(c.repeat)*8);
    a.Upload(vector.empty()?input.data():vector.data());
    std::ofstream out(c.output+"/metrics.json");
    out<<std::setprecision(9)<<R"({"kernel_launches":1,"precision":"mixed","algorithm":")"
       <<(n==1?"aiv_vector_norm":ring?"aiv_ring":narrow?"aiv_narrow":"aiv_givens_compensated")<<R"(","compute_u":)"
       <<(c.computeU?"true":"false")<<",\"compute_vt\":"<<(c.computeVt?"true":"false")
       <<",\"logical_k\":"<<k<<",\"working_k\":"<<n<<",\"runs\":[";
    std::vector<float> times;
    bool ok=true;
    int completed=0;
    Check(aclrtMemset(done.ptr,done.bytes,0xff,done.bytes),"small SVD sentinel");
    toms25::Event start,end;
    start.Record(stream);
    if(ring) {
        Check(aclrtlaunch_mp_ring(1,stream,a.ptr,sigma.ptr,left.ptr,done.ptr,k,(h+7)/8*8,length,
                                  c.sweeps,c.tol,int(wantLong),c.repeat,samples.ptr),"ring Jacobi");
    } else Check(aclrtlaunch_mp_micro(1,stream,a.ptr,sigma.ptr,vt.ptr,left.ptr,done.ptr,n,1.f,
                              c.tol,c.sweeps,narrow?(8+int(wantShort)+2*int(wantLong)):int(sortRows),
                              c.rows,c.cols,c.repeat,samples.ptr),"small Jacobi");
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
    if(narrow) {
        auto norms=DownloadFinite("norms",sigma,k);
        std::vector<float> panel, s(k), u(c.computeU?c.rows*k:0), v(c.computeVt?c.cols*k:0);
        if(wantLong || wantShort) panel=DownloadFinite("factors",left,k*length);
        bcj::FinishRows<float>(c.rows,c.cols,norms.data(),panel.data(),nullptr,length,restore,
            true,s.data(),c.computeU?u.data():nullptr,c.computeVt?v.data():nullptr,ring?0x1p-30f:1.e-7f,1.e-6f);
        Write(c.output+"/sigma.bin",s);
        if(c.computeU) Write(c.output+"/Q.bin",u); else std::filesystem::remove(c.output+"/Q.bin");
        if(c.computeVt) Write(c.output+"/Vt.bin",v); else std::filesystem::remove(c.output+"/Vt.bin");
        if(wantLong || wantShort) {
            std::vector<int32_t> order(k);
            std::iota(order.begin(),order.end(),0);
            Write(c.output+"/Q_order.bin",order);
        } else std::filesystem::remove(c.output+"/Q_order.bin");
        const float cutoff=std::max(ring?0x1p-30f:1.e-7f,*std::max_element(norms.begin(),norms.end())*1.e-6f);
        completed=wantLong?std::count_if(norms.begin(),norms.end(),[&](float v){return v<=cutoff;}):0;
        out<<",\"basis_completion_vectors\":"<<completed<<",\"basis_completion_ms\":0";
    } else SaveOutputs(c.output,sigma,wantShort?&vt:nullptr,wantLong?&left:nullptr,h,k,wide,out,completed,0.f,restore);
    out<<"}\n";
    if(!out) throw std::runtime_error("small SVD metrics write failed");
    return ok?0:2;
}
} // namespace triangular
