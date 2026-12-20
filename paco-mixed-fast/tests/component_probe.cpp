// Isolated component measurements for the SVD study. These are not SVD timings.
// One ordered stream, one warmup and ten event intervals. Prepare executors
// before recording and check every element of the last result after the stop.
#include "mp_mm.hpp"
#include <aclnnop/aclnn_quant_matmul_v3.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <type_traits>

namespace {
using toms25::Buffer;
using toms25::Tensor;
using toms25::Check;
using toms25::Event;
constexpr int kTrials=11;

struct Device {
    int id;
    aclrtContext context=nullptr;
    aclrtStream stream=nullptr;
    explicit Device(int device):id(device) {
        Check(aclInit(nullptr),"init");
        Check(aclrtSetDevice(id),"set device");
        Check(aclrtCreateContext(&context,id),"create context");
        Check(aclrtCreateStream(&stream),"create stream");
    }
    ~Device() {
        if(stream) aclrtDestroyStream(stream);
        if(context) aclrtDestroyContext(context);
        aclrtResetDevice(id);
        aclFinalize();
    }
};

template<class Run>
std::vector<float> measure(aclrtStream stream,Run run) {
    std::vector<Event> start(kTrials),end(kTrials);
    for(int i=0;i<kTrials;++i) {
        start[i].Record(stream);
        run(i);
        end[i].Record(stream);
    }
    Check(aclrtSynchronizeStream(stream),"complete measurements");
    std::vector<float> ms;
    for(int i=0;i<kTrials;++i) {
        const float t=end[i].Since(start[i]);
        if(!(t>0) || !std::isfinite(t)) throw std::runtime_error("invalid event interval");
        ms.push_back(t);
    }
    return ms;
}

void report(const char* kind,int size,size_t bytes,const std::vector<float>& times) {
    std::cout<<std::setprecision(9)<<"{\"kind\":\""<<kind<<"\",\"size\":"<<size
        <<",\"workspace_bytes\":"<<bytes<<",\"all_elements_checked\":true,\"warmups\":1,\"stream_ms\":[";
    for(size_t i=0;i<times.size();++i) std::cout<<(i?",":"")<<times[i];
    std::cout<<"]}"<<std::endl;
}

void copy(aclrtStream stream,int mib) {
    const size_t bytes=size_t(mib)<<20;
    Buffer a(bytes),b(bytes);
    std::vector<uint32_t> values(bytes/4);
    for(size_t i=0;i<values.size();++i) values[i]=uint32_t(i)*2654435761u;
    a.Upload(values.data());
    Check(aclrtMemset(b.ptr,bytes,0,bytes),"clear destination");
    const auto ms=measure(stream,[&](int) {
        Check(aclrtMemcpyAsync(b.ptr,bytes,a.ptr,bytes,ACL_MEMCPY_DEVICE_TO_DEVICE,stream),"device copy");
    });
    b.Download(values.data());
    for(size_t i=0;i<values.size();++i)
        if(values[i]!=uint32_t(i)*2654435761u) throw std::runtime_error("incorrect device copy");
    report("copy_mib",mib,0,ms);
}

// Selected sizes and the signed input units are exactly representable in FP16.
uint16_t half_integer(int x) {
    int magnitude=std::abs(x);
    int e=0;
    while((2<<e)<=magnitude) ++e;
    const int mantissa=(magnitude<<10)>>e;
    if(magnitude==0 || (mantissa<<e)!=(magnitude<<10) || e>15)
        throw std::runtime_error("not an exact half");
    return uint16_t((x<0?0x8000:0)|((15+e)<<10)|(mantissa-1024));
}

template<class T> T exact(int x) {
    if constexpr(std::is_same_v<T,uint16_t>) return half_integer(x);
    return static_cast<T>(x);
}

template<class T,class U=T>
void product(aclrtStream stream,int n,aclDataType dtype,const char* name) {
    constexpr bool quantized=std::is_same_v<T,int8_t>;
    const size_t nn=size_t(n)*n;
    Buffer a(nn*sizeof(T)),b(nn*sizeof(T)),c(nn*sizeof(U));
    {
        std::vector<T> values(nn);
        // The signs of the contracted index cancel. For the integer
        // projection pass transposed A to the same operator as in SVD.
        for(int r=0;r<n;++r) for(int s=0;s<n;++s) {
            int i=quantized?s:r, k=quantized?r:s;
            values[size_t(r)*n+s]=exact<T>(((i^(k/4))&1)?-1:1);
        }
        a.Upload(values.data());
        for(int k=0;k<n;++k) for(int j=0;j<n;++j)
            values[size_t(k)*n+j]=exact<T>(((j/2^k/4)&1)?-1:1);
        b.Upload(values.data());
    }
    Tensor lhs(a.ptr,n,n,false,0,dtype),rhs(b.ptr,n,n,false,0,dtype);
    Tensor dst(c.ptr,n,n,false,0,quantized?ACL_INT32:dtype);
    Buffer one(sizeof(float));
    const float unit=1;
    one.Upload(&unit);
    int64_t dim=1;
    auto del=[](aclTensor* t){ if(t) aclDestroyTensor(t); };
    std::unique_ptr<aclTensor,decltype(del)> scale(
        aclCreateTensor(&dim,1,ACL_FLOAT,&dim,0,ACL_FORMAT_ND,&dim,1,one.ptr),del);
    if(!scale) throw std::runtime_error("create scale");
    std::vector<aclOpExecutor*> tasks(kTrials);
    std::vector<uint64_t> ws(kTrials);
    for(int i=0;i<kTrials;++i) {
        if constexpr(quantized) {
            Check(aclnnQuantMatmulV3GetWorkspaceSize(lhs.p,rhs.p,scale.get(),nullptr,nullptr,
                true,false,dst.p,&ws[i],&tasks[i]),"plan integer product");
        } else {
            Check(aclnnMmGetWorkspaceSize(lhs.p,rhs.p,dst.p,0,&ws[i],&tasks[i]),"plan mm");
        }
    }
    Buffer work(*std::max_element(ws.begin(),ws.end()));
    const auto ms=measure(stream,[&](int i) {
        if constexpr(quantized) {
            Check(aclnnQuantMatmulV3(work.ptr,ws[i],tasks[i],stream),"integer product");
        } else {
            Check(aclnnMm(work.ptr,ws[i],tasks[i],stream),"mm");
        }
    });
    std::vector<U> got(nn);
    c.Download(got.data());
    const U pos=exact<U>(n),neg=exact<U>(-n);
    for(int i=0;i<n;++i) for(int j=0;j<n;++j)
        if(got[size_t(i)*n+j]!=(((i^j/2)&1)?neg:pos))
            throw std::runtime_error("wrong sign or magnitude in test product");
    report(name,n,work.bytes,ms);
}
} // namespace

int main(int argc,char** argv) {
    try {
        if(argc!=4 || std::string(argv[1])!="1")
            throw std::runtime_error("usage component_probe 1 copy_mib|fp16|fp32|int8 size");
        const std::string kind=argv[2];
        const int n=std::stoi(argv[3]);
        if(std::to_string(n)!=argv[3] || (kind=="copy_mib" ? (n!=256 && n!=512) :
           (n<1024 || n>8192 || n%64 || (kind!="fp32" && kind!="fp16" && kind!="int8"))))
            throw std::runtime_error("invalid component or size");
        Device device(1);
        if(kind=="copy_mib") copy(device.stream,n);
        else if(kind=="fp16") product<uint16_t>(device.stream,n,ACL_FLOAT16,"fp16");
        else if(kind=="fp32") product<float>(device.stream,n,ACL_FLOAT,"fp32");
        else product<int8_t,int32_t>(device.stream,n,ACL_INT8,"int8");
    } catch(const std::exception& e) {
        std::cerr<<"component probe error "<<e.what()<<std::endl;
        return 1;
    }
    return 0;
}
