#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <acl/acl.h>
#include "aclrtlaunch_cgesvdj_kernel.h"
#include "contract.hpp"

namespace fs = std::filesystem;
using Complex = std::complex<float>;
static_assert(sizeof(Complex)==8, "complex64 file representation");

static void Check(aclError rc,const char* call) {
    if(rc!=ACL_SUCCESS) throw std::runtime_error(std::string(call)+" failed, ACL "+std::to_string(rc));
}
#define ACL(call) Check(call,#call)
struct Runtime {
    int device;
    aclrtContext context=nullptr;
    aclrtStream stream=nullptr;
    explicit Runtime(int d):device(d) {
        ACL(aclInit(nullptr)); ACL(aclrtSetDevice(d));
        ACL(aclrtCreateContext(&context,d)); ACL(aclrtCreateStream(&stream));
    }
    ~Runtime() {
        if(stream) aclrtDestroyStream(stream);
        if(context) aclrtDestroyContext(context);
        aclrtResetDevice(device); aclFinalize();
    }
};
struct Buffer {
    void* ptr=nullptr;
    size_t bytes;
    explicit Buffer(size_t n):bytes(n) {
        ACL(aclrtMalloc(&ptr,n,ACL_MEM_MALLOC_HUGE_FIRST));
        ACL(aclrtMemset(ptr,n,0,n));
    }
    ~Buffer() { if(ptr) aclrtFree(ptr); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    uint64_t Address() const { return reinterpret_cast<uint64_t>(ptr); }
    void Upload(const void* src) { ACL(aclrtMemcpy(ptr,bytes,src,bytes,ACL_MEMCPY_HOST_TO_DEVICE)); }
    template<class T> std::vector<T> Download() const {
        std::vector<T> out(bytes/sizeof(T));
        ACL(aclrtMemcpy(out.data(),bytes,ptr,bytes,ACL_MEMCPY_DEVICE_TO_HOST));
        return out;
    }
};
struct Event {
    aclrtEvent value=nullptr;
    Event() { ACL(aclrtCreateEvent(&value)); }
    ~Event() { if(value) aclrtDestroyEvent(value); }
};
template<class T> static void Write(const fs::path& path,const std::vector<T>& values) {
    std::ofstream f(path,std::ios::binary);
    f.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(T));
    if(!f) throw std::runtime_error("cannot write "+path.string());
}
static int Integer(const std::string& text) {
    size_t used=0; int x=std::stoi(text,&used);
    if(used!=text.size()) throw std::runtime_error("invalid integer "+text);
    return x;
}
static float Positive(const std::string& text) {
    size_t used=0; float x=std::stof(text,&used);
    if(used!=text.size() || !std::isfinite(x) || x<=0) throw std::runtime_error("expected positive finite number");
    return x;
}
static bool Switch(const std::string& value) {
    if(value!="on" && value!="off") throw std::runtime_error("expected on or off");
    return value=="on";
}
struct Config {
    int device=0,m=0,n=0,cores=20,sweeps=100,repeat=1;
    float tolerance=1e-6f,weak=1e-6f;
    bool refresh=true,wantU=true,wantVh=true;
    fs::path input,output;
};
static Config Parse(int argc,char** argv) {
    if(argc<6) throw std::runtime_error(
        "usage cgesvdj_main DEVICE M N INPUT_DIR OUTPUT_DIR [--cores 1..20] "
        "[--max-sweeps N] [--tolerance T] [--weak-relative T] [--refresh on|off] "
        "[--compute-u on|off] [--compute-vh on|off] [--repeat N]");
    Config c;
    c.device=Integer(argv[1]); c.m=Integer(argv[2]); c.n=Integer(argv[3]); c.input=argv[4]; c.output=argv[5];
    for(int i=6;i<argc;i+=2) {
        if(i+1==argc) throw std::runtime_error("missing option value");
        std::string key=argv[i],value=argv[i+1];
        if(key=="--cores") c.cores=Integer(value);
        else if(key=="--max-sweeps") c.sweeps=Integer(value);
        else if(key=="--tolerance") c.tolerance=Positive(value);
        else if(key=="--weak-relative") c.weak=Positive(value);
        else if(key=="--refresh") c.refresh=Switch(value);
        else if(key=="--compute-u") c.wantU=Switch(value);
        else if(key=="--compute-vh" || key=="--compute-vt") c.wantVh=Switch(value);
        else if(key=="--repeat") c.repeat=Integer(value);
        else throw std::runtime_error("unknown option "+key);
    }
    if(c.device<0 || c.m<1 || c.n<1 || c.m>cgesvdj::kMaxDimension || c.n>cgesvdj::kMaxDimension)
        throw std::runtime_error("dimensions must be 1..8192 and device must be nonnegative");
    if(c.cores<1 || c.cores>20 || c.sweeps<0 || c.sweeps>1000 || c.repeat<1 || c.repeat>1000)
        throw std::runtime_error("invalid cores, max-sweeps or repeat");
    if(c.tolerance>=1 || c.weak>=1) throw std::runtime_error("relative thresholds must be smaller than 1");
    if(fs::absolute(c.input).lexically_normal()==fs::absolute(c.output).lexically_normal())
        throw std::runtime_error("input and output directories must differ");
    return c;
}

int main(int argc,char** argv) try {
    const auto c=Parse(argc,argv);
    const size_t elements=size_t(c.m)*c.n;
    const fs::path input=c.input/"A_batch.bin";
    std::ifstream file(input,std::ios::binary|std::ios::ate);
    if(!file || file.tellg()!=static_cast<std::streamoff>(elements*sizeof(Complex)))
        throw std::runtime_error("A_batch.bin must contain exactly M*N row-major complex64 values");
    std::vector<Complex> raw(elements);
    file.seekg(0); file.read(reinterpret_cast<char*>(raw.data()),elements*sizeof(Complex));
    if(!file) throw std::runtime_error("input read failed");
    double maximum=0;
    for(const auto x:raw) {
        if(!std::isfinite(x.real()) || !std::isfinite(x.imag())) throw std::runtime_error("nonfinite input");
        maximum=std::max({maximum,std::abs(double(x.real())),std::abs(double(x.imag()))});
    }
    int exponent=0;
    if(maximum>0) std::frexp(maximum,&exponent);
    const double scale=std::ldexp(1.0,exponent);
    const bool wide=c.m<c.n;
    const int h=std::max(c.m,c.n),k=std::min(c.m,c.n),hp=(h+63)/64*64,kp=(k+63)/64*64;
    const size_t hk=size_t(hp)*kp,kk=size_t(kp)*kp;
    std::vector<float> packed(2*hk,0.f),cube(c.refresh?2*hk:0,0.f);
    double maxColumn=0;
    for(int col=0;col<k;++col) {
        double norm=0;
        for(int row=0;row<h;++row) {
            const auto x=wide?std::conj(raw[size_t(col)*c.n+row]):raw[size_t(row)*c.n+col];
            const float re=static_cast<float>(x.real()/scale),im=static_cast<float>(x.imag()/scale);
            packed[size_t(col)*hp+row]=re; packed[hk+size_t(col)*hp+row]=im;
            if(c.refresh) { cube[size_t(row)*kp+col]=re; cube[hk+size_t(row)*kp+col]=im; }
            norm+=double(re)*re+double(im)*im;
        }
        maxColumn=std::max(maxColumn,norm);
    }
    Runtime runtime(c.device);
    int64_t aic=0,aiv=0;
    ACL(aclrtGetDeviceInfo(c.device,ACL_DEV_ATTR_AICORE_CORE_NUM,&aic));
    ACL(aclrtGetDeviceInfo(c.device,ACL_DEV_ATTR_VECTOR_CORE_NUM,&aiv));
    if(aic<20 || aiv<40) throw std::runtime_error("device does not satisfy the 20 AIC / 40 AIV topology");
    Buffer a(2*hk*4),acube(c.refresh?2*hk*4:64),b(2*hk*4),v(2*kk*4),product(c.refresh?4*hk*4:64);
    Buffer uout(2*hk*4),vout(2*kk*4),norms(kp*64),sigma(kp*4),order(kp*4);
    Buffer lanes(2*c.cores*64),status(64),trace(3*c.cores*64),descriptor(sizeof(cgesvdj::Args));
    a.Upload(packed.data()); if(c.refresh) acube.Upload(cube.data());
    cgesvdj::Args p{};
    p.a=a.Address(); p.acube=acube.Address(); p.b=b.Address(); p.v=v.Address(); p.product=product.Address();
    p.uout=uout.Address(); p.vout=vout.Address(); p.norms=norms.Address(); p.sigma=sigma.Address(); p.order=order.Address();
    p.lanes=lanes.Address(); p.status=status.Address(); p.trace=trace.Address();
    p.h=h; p.k=k; p.hp=hp; p.kp=kp; p.cores=c.cores; p.maxSweeps=c.sweeps; p.refresh=c.refresh;
    p.tolerance=c.tolerance; p.weakRelative=c.weak;
    p.floorSquared=static_cast<float>(maxColumn*1e-14); p.abi=cgesvdj::kAbi;
    descriptor.Upload(&p);
    std::vector<float> milliseconds;
    std::vector<std::array<int64_t,8>> summaries;
    for(int rep=0;rep<c.repeat;++rep) {
        ACL(aclrtMemset(status.ptr,status.bytes,0,status.bytes));
        ACL(aclrtMemset(trace.ptr,trace.bytes,0,trace.bytes));
        Event begin,end;
        ACL(aclrtRecordEvent(begin.value,runtime.stream));
        ACL(ACLRT_LAUNCH_KERNEL(cgesvdj_kernel)(c.cores,runtime.stream,descriptor.ptr));
        ACL(aclrtRecordEvent(end.value,runtime.stream));
        ACL(aclrtSynchronizeStream(runtime.stream));
        float ms=0; ACL(aclrtEventElapsedTime(&ms,begin.value,end.value)); milliseconds.push_back(ms);
        const auto values=status.Download<int64_t>();
        std::array<int64_t,8> summary{}; std::copy(values.begin(),values.end(),summary.begin()); summaries.push_back(summary);
        if(summary[cgesvdj::Error] || summary[cgesvdj::PhaseId]!=cgesvdj::Complete)
            throw std::runtime_error("device output completion failed, error="+std::to_string(summary[cgesvdj::Error])+
                                     " phase="+std::to_string(summary[cgesvdj::PhaseId]));
    }
    auto s=sigma.Download<float>(); s.resize(k);
    for(auto& x:s) {
        const double restored=double(x)*scale;
        if(!std::isfinite(restored) || restored>std::numeric_limits<float>::max())
            throw std::runtime_error("singular value exceeds FP32 output range");
        x=static_cast<float>(restored);
    }
    std::vector<float> longSide,shortSide;
    if((!wide && c.wantU) || (wide && c.wantVh)) longSide=uout.Download<float>();
    if((!wide && c.wantVh) || (wide && c.wantU)) shortSide=vout.Download<float>();
    fs::create_directories(c.output);
    Write(c.output/"sigma.bin",s);
    if(c.wantU) {
        std::vector<Complex> u(size_t(c.m)*k);
        for(int row=0;row<c.m;++row) for(int col=0;col<k;++col) {
            const auto& src=wide?shortSide:longSide;
            const size_t plane=wide?kk:hk,offset=size_t(col)*(wide?kp:hp)+row;
            u[size_t(row)*k+col]={src[offset],src[plane+offset]};
        }
        Write(c.output/"U.bin",u);
    } else fs::remove(c.output/"U.bin");
    if(c.wantVh) {
        std::vector<Complex> vh(size_t(k)*c.n);
        for(int row=0;row<k;++row) for(int col=0;col<c.n;++col) {
            const auto& src=wide?longSide:shortSide;
            const size_t plane=wide?hk:kk,offset=size_t(row)*(wide?hp:kp)+col;
            vh[size_t(row)*c.n+col]={src[offset],-src[plane+offset]};
        }
        Write(c.output/"Vh.bin",vh);
    } else fs::remove(c.output/"Vh.bin");
    const auto times=trace.Download<int64_t>();
    std::ofstream t(c.output/"trace.csv");
    t<<"engine,core,lane,pipeline_ticks,wait_ticks,pair_tasks,cube_ticks,finalize_ticks,pair_mte_ticks,arithmetic_and_normalization_ticks\n";
    for(int i=0;i<3*c.cores;++i) {
        const bool vec=i<2*c.cores;
        t<<(vec?"AIV":"AIC")<<','<<(vec?i/2:i-2*c.cores)<<','<<(vec?i%2:-1);
        for(int j=0;j<7;++j) t<<','<<times[i*8+j];
        t<<'\n';
    }
    const auto result=summaries.back();
    std::ofstream metrics(c.output/"metrics.json");
    metrics<<std::setprecision(9)<<"{\n  \"algorithm\": \"complex_one_sided_jacobi\",\n"
           <<"  \"cann\": \"8.2.RC1\",\n  \"abi\": 1,\n  \"rows\": "<<c.m<<",\n  \"cols\": "<<c.n
           <<",\n  \"cores\": "<<c.cores<<",\n  \"aiv_count\": "<<2*c.cores
           <<",\n  \"wide_conjugate_transpose\": "<<(wide?"true":"false")
           <<",\n  \"cube_refresh\": "<<(c.refresh?"true":"false")<<",\n  \"kernel_launches\": "<<c.repeat
           <<",\n  \"tolerance\": "<<c.tolerance<<",\n  \"weak_relative\": "<<c.weak
           <<",\n  \"scale_exponent\": "<<exponent<<",\n  \"timer_hz\": 50000000,\n  \"sweeps\": "<<result[cgesvdj::Sweeps]
           <<",\n  \"converged\": "<<(result[cgesvdj::Converged]?"true":"false")
           <<",\n  \"completed_weak_columns\": "<<result[cgesvdj::WeakColumns]<<",\n  \"runs\": [";
    bool allConverged=true;
    for(size_t i=0;i<milliseconds.size();++i) {
        if(i) metrics<<',';
        metrics<<"{\"kernel_ms\":"<<milliseconds[i]<<",\"sweeps\":"<<summaries[i][cgesvdj::Sweeps]
               <<",\"converged\":"<<(summaries[i][cgesvdj::Converged]?"true":"false")<<'}';
        allConverged=allConverged && summaries[i][cgesvdj::Converged];
    }
    metrics<<"]\n}\n";
    if(!metrics || !t) throw std::runtime_error("cannot write metrics or trace");
    std::cout<<"cgesvdj "<<c.m<<'x'<<c.n<<" sweeps="<<result[cgesvdj::Sweeps]
             <<" converged="<<result[cgesvdj::Converged]<<" kernel_ms="<<milliseconds.back()<<'\n';
    return allConverged?0:2;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n'; return 1;
}
