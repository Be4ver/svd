#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <cstdlib>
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
#include "adaptive_plan.hpp"

namespace fs = std::filesystem;
using Complex = std::complex<float>;
static_assert(sizeof(Complex)==8, "complex64 file representation");
// Limit the working set of strided reads/writes when converting between
// interleaved rows and the device's planar column-major matrices.
static constexpr int kPackRows=16;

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
    int device=0,m=0,n=0,cores=20,sweeps=100,repeat=1,block=0,basis=0,band=0,pipeline=0,initial=2,local=1,coarse=0;
    int fp16=0;
    bool adaptive=true,tune=false,structured=false;
    bool v2=false,automatic=false,manualSchedule=false,rectQr=false;
    bool manualBlock=false,manualBasis=false,manualSeed=false,manualProduct=false;
    bool manualInitial=false,manualPipeline=false;
    std::string product="fp32";
    float tolerance=1e-6f,weak=1e-6f,coarseTolerance=1e-3f;
    bool refresh=true,wantU=true,wantVh=true,skipUnchanged=true,bandCycle=false,coarseHF32=false;
    fs::path input,output;
};
static Config Parse(int argc,char** argv) {
    if(argc<6) throw std::runtime_error(
        "usage cgesvdj_main DEVICE M N INPUT_DIR OUTPUT_DIR [--cores 1..20] "
        "[--plan adaptive-v2|adaptive|legacy] [--basis-product fp32|structured-fp32] "
        "[--max-sweeps N] [--tolerance T] [--weak-relative T] [--refresh on|off] [--fp16-sweeps 0..4|auto] "
        "[--compute-u on|off] [--compute-vh on|off] [--repeat N] [--block 0|32] [--basis-steps 0..4] [--band-passes 0..8] [--band-cycle on|off] [--skip-unchanged on|off] [--pipeline on|round|off] [--initial-sweeps 0..8] [--local-sweeps 1..4] [--coarse-sweeps 0..8] [--coarse-tolerance T] [--coarse-hf32 on|off]");
    Config c;
    c.device=Integer(argv[1]); c.m=Integer(argv[2]); c.n=Integer(argv[3]); c.input=argv[4]; c.output=argv[5];
    for(int i=6;i<argc;i+=2) {
        if(i+1==argc) throw std::runtime_error("missing option value");
        std::string key=argv[i],value=argv[i+1];
        if(key=="--band-passes" || key=="--band-cycle" || key=="--coarse-hf32" ||
           key=="--coarse-sweeps" || key=="--coarse-tolerance" || key=="--local-sweeps" ||
           key=="--skip-unchanged" || key=="--fp16-sweeps") c.manualSchedule=true;
        if(key=="--cores") c.cores=Integer(value);
        else if(key=="--max-sweeps") c.sweeps=Integer(value);
        else if(key=="--tolerance") c.tolerance=Positive(value);
        else if(key=="--weak-relative") c.weak=Positive(value);
        else if(key=="--refresh") c.refresh=Switch(value);
        else if(key=="--compute-u") c.wantU=Switch(value);
        else if(key=="--compute-vh" || key=="--compute-vt") c.wantVh=Switch(value);
        else if(key=="--repeat") c.repeat=Integer(value);
        else if(key=="--block") { c.block=Integer(value); c.manualBlock=true; }
        else if(key=="--basis-steps") { c.basis=Integer(value); c.manualBasis=true; }
        else if(key=="--plan") {
            if(value!="adaptive" && value!="adaptive-v2" && value!="legacy")
                throw std::runtime_error("expected adaptive-v2, adaptive or legacy");
            c.v2=value=="adaptive-v2";
            c.adaptive=value!="legacy";
        }
        else if(key=="--basis-product") {
            if(value!="fp32" && value!="structured-fp32")
                throw std::runtime_error("expected fp32 or structured-fp32");
            c.manualProduct=true; c.product=value;
        }
        else if(key=="--fp16-sweeps") {
            c.manualSeed=value!="auto";
            if(value=="auto") c.fp16=-1;
            else {
                c.fp16=Integer(value);
                if(c.fp16<0 || c.fp16>4) throw std::runtime_error("fp16 sweeps must be auto or 0..4");
            }
        }
        else if(key=="--band-passes") c.band=Integer(value);
        else if(key=="--initial-sweeps") { c.initial=Integer(value); c.manualInitial=true; }
        else if(key=="--local-sweeps") c.local=Integer(value);
        else if(key=="--coarse-sweeps") c.coarse=Integer(value);
        else if(key=="--coarse-tolerance") c.coarseTolerance=Positive(value);
        else if(key=="--band-cycle") c.bandCycle=Switch(value);
        else if(key=="--coarse-hf32") c.coarseHF32=Switch(value);
        else if(key=="--skip-unchanged") c.skipUnchanged=Switch(value);
        else if(key=="--pipeline") {
            c.manualPipeline=true;
            if(value!="off" && value!="round" && value!="on")
                throw std::runtime_error("pipeline must be off, round or on");
            c.pipeline=value=="on"?2:value=="round"?1:0;
        }
        else throw std::runtime_error("unknown option "+key);
    }
    if(c.device<0 || c.m<1 || c.n<1 || c.m>cgesvdj::kMaxDimension || c.n>cgesvdj::kMaxDimension)
        throw std::runtime_error("dimensions must be 1..8192 and device must be nonnegative");
    if(c.cores<1 || c.cores>20 || c.sweeps<0 || c.sweeps>1000 || c.repeat<1 || c.repeat>1000)
        throw std::runtime_error("invalid cores, max-sweeps or repeat");
    if(c.tolerance>=1 || c.weak>=1 || c.coarseTolerance>=1) throw std::runtime_error("relative thresholds must be smaller than 1");
    if(c.block!=0 && c.block!=32) throw std::runtime_error("block must be 0 or 32");
    const int k=std::min(c.m,c.n);
    const int h=std::max(c.m,c.n);
    // Explicit scheduling options retain the previous adaptive semantics.
    c.automatic=c.v2 && !c.manualSchedule && !c.manualBlock && !c.manualBasis &&
                !c.manualInitial && !c.manualPipeline && !c.manualProduct &&
                c.cores==20 && c.refresh && c.sweeps>0 && !std::getenv("CGESVDJ_DUMP_INTERNALS");
    if(c.automatic && k<=512 && h>k && k>=64 && h>=2048 && h>=4*k) {
        c.rectQr=true;
        c.block=32; c.pipeline=2; c.initial=0;
    } else if(c.automatic && k>=192 && k<=512 && h!=k) {
        c.block=32; c.pipeline=2; c.initial=0; c.basis=1;
    }
    // PACO excludes the rectangular direct-QR regime from its joint probe.
    // On these inputs keep the existing complex path and user options.
    const bool eligible=k>=512 && !(c.m!=c.n && k<=512);
    c.tune=c.adaptive && eligible && c.cores==20 && c.refresh &&
           (!c.manualBlock || c.block==32) && (!c.manualBasis || c.basis!=0);
    if(c.tune) {
        c.block=32;
        if(!c.manualInitial) c.initial=0;
        if(!c.manualPipeline) c.pipeline=2;
        if(!c.manualSeed) c.fp16=-1;
        if(!c.manualProduct && k>=1024) c.product="structured-fp32";
        if(c.automatic && k>=1024 && (k&(k-1))==0 && c.sweeps>=12) {
            c.band=(h==k && k==4096)?3:5;
            c.bandCycle=true;
            c.coarse=2; c.coarseHF32=true;
        }
    }
    c.structured=c.product=="structured-fp32" && k>=512 && k%128==0 && eligible;
    if(c.basis<0 || c.basis>4 || (c.basis && (c.block!=32 || c.cores!=20 || !c.refresh)))
        throw std::runtime_error("basis steps require block 32, 20 cores and refresh on");
    if(c.tune && !c.manualBasis) c.basis=-1; // The NPU supplies the effective step count.
    if(c.manualProduct && !c.basis) throw std::runtime_error("basis product requires QR basis steps");
    // An explicit auto request has the same fallback as an omitted cap on
    // small and direct-QR shapes. A forced positive cap always needs a basis.
    if(c.fp16 && !c.basis && !(c.adaptive && !eligible && c.fp16<0))
        throw std::runtime_error("FP16 preprocessing requires --basis-steps 1..4");
    if(c.band<0 || c.band>8 || (c.band && (c.block!=32 || !c.refresh)))
        throw std::runtime_error("band passes require block 32 and refresh on");
    if(c.coarse<0 || c.coarse>8) throw std::runtime_error("coarse sweeps must be 0..8");
    if(c.local<1 || c.local>4) throw std::runtime_error("local sweeps must be 1..4");
    if(c.initial<0 || c.initial>8) throw std::runtime_error("initial sweeps must be 0..8");
    if(fs::absolute(c.input).lexically_normal()==fs::absolute(c.output).lexically_normal())
        throw std::runtime_error("input and output directories must differ");
    return c;
}

struct SeedPlan {
    int cap;
    const char* reason;
    double score=-1;
};
static SeedPlan SelectSeed(const Config& c,const std::vector<float>& packed,
                           const std::vector<double>& squares,int h,int hp,int kp) {
    if(c.fp16>=0) return {c.fp16,c.fp16?"fixed":"disabled"};
    const int k=int(squares.size());
    if(k<512) return {0,"small"};
    // PACO's sample statistic, with squared magnitudes of complex inner products.
    constexpr int samples=16;
    std::array<int,samples> ix{};
    double largest=0,peak=0,sum=0;
    int small=0,pairs=0;
    for(int j=0;j<samples;++j) {
        ix[j]=(2*j+1)*k/(2*samples);
        largest=std::max(largest,squares[ix[j]]);
    }
    const int plane=hp*kp;
    for(int j:ix) {
        if(squares[j]<=largest*0x1p-20) ++small;
        for(int i:ix) {
            if(i>=j || !squares[i] || !squares[j]) continue;
            double re=0,im=0;
            for(int r=0;r<h;++r) {
                const int a=i*hp+r,b=j*hp+r;
                const double ar=packed[a],ai=packed[plane+a],br=packed[b],bi=packed[plane+b];
                re+=ar*br+ai*bi; im+=ar*bi-ai*br;
            }
            const double corr=(re*re+im*im)/(squares[i]*squares[j]);
            peak=std::max(peak,corr); sum+=corr; ++pairs;
        }
    }
    const double score=pairs?k*sum/pairs:0;
    if(small>=4 || peak>=0.999*0.999) return {0,"graded-or-dependent",score};
    if(peak<=1e-10) return {0,"nearly-orthogonal",score};
    if(score>1.8) return {0,"concentrated",score};
    // On 910B3 the conversion, sorting and projection barely break even at
    // k=2048. Extra sweeps paid off only at the largest measured size.
    if(k<4096) return {0,"small",score};
    if(score<0.5) return {0,"weak-correlation",score};
    return {k==cgesvdj::kMaxDimension?4:1,"general",score};
}

#include "micro.hpp"

// Same byte indices as ComplexBlockVector::Maps. Upload once per process
// instead of executing two 4096-entry scalar loops per sweep on every AIV.
static std::vector<uint32_t> GatherMaps() {
    constexpr int d=64,n=32,area=d*d;
    std::vector<uint32_t> maps(5*area);
    for(int mode=0;mode<2;++mode) {
        const auto next=[=](int i) {
            if(mode) return i<n?i:(i==d-1?n:i+1);
            return i==0?0:(i==1?n:(i==d-1?n-1:(i<n?i-1:i+1)));
        };
        for(int i=0;i<d;++i) for(int j=0;j<d;++j) {
            const int ix=i*d+j;
            maps[ix]=(j*d+i)*4;
            maps[(1+2*mode)*area+ix]=(next(i)*d+j)*4;
            maps[(2+2*mode)*area+ix]=(next(i)*d+next(j))*4;
        }
    }
    return maps;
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
    if(c.automatic && h<=32) return RunMicro(c,raw);
    const size_t hk=size_t(hp)*kp,kk=size_t(kp)*kp;
    std::vector<float> packed(2*hk,0.f),cube(c.refresh?2*hk:0,0.f);
    std::vector<double> columnSquares(k,0.0);
    for(int first=0;first<h;first+=kPackRows) {
        const int last=std::min(first+kPackRows,h);
        for(int col=0;col<k;++col) {
            double norm=columnSquares[col];
            for(int row=first;row<last;++row) {
                const auto x=wide?std::conj(raw[size_t(col)*c.n+row]):raw[size_t(row)*c.n+col];
                const float re=static_cast<float>(x.real()/scale),im=static_cast<float>(x.imag()/scale);
                packed[size_t(col)*hp+row]=re; packed[hk+size_t(col)*hp+row]=im;
                if(c.refresh) { cube[size_t(row)*kp+col]=re; cube[hk+size_t(row)*kp+col]=im; }
                norm+=double(re)*re+double(im)*im;
            }
            columnSquares[col]=norm;
        }
    }
    const double maxColumn=*std::max_element(columnSquares.begin(),columnSquares.end());
    auto seed=c.tune?SeedPlan{c.fp16,c.manualSeed?"fixed":"adaptive"}:
              (c.adaptive && !c.basis && c.fp16<0)?SeedPlan{0,"standard"}:
              SelectSeed(c,packed,columnSquares,h,hp,kp);
    int steps=c.basis,sampleSmall=0;
    double sampleMax=-1;
    const char* reason="standard";
    namespace ad=cgesvdj::adaptive;
    Runtime runtime(c.device);
    int64_t aic=0,aiv=0;
    ACL(aclrtGetDeviceInfo(c.device,ACL_DEV_ATTR_AICORE_CORE_NUM,&aic));
    ACL(aclrtGetDeviceInfo(c.device,ACL_DEV_ATTR_VECTOR_CORE_NUM,&aiv));
    if(aic<20 || aiv<40) throw std::runtime_error("device does not satisfy the 20 AIC / 40 AIV topology");
    const bool debug=std::getenv("CGESVDJ_DUMP_INTERNALS")!=nullptr;
    Buffer a(2*hk*4),acube(c.refresh?2*hk*4:64),b(2*hk*4),v(2*kk*4),product(c.refresh || debug?4*hk*4:64);
    // The packed input is consumed completely by INITIALIZED. Its storage
    // then becomes the long-side output and QR packing workspace. The
    // immutable row-major copy in acube remains live through refresh.
    Buffer vout(2*kk*4),norms(kp*64),sigma(kp*4),order(kp*4);
    Buffer scratch(c.block?size_t(kp/64)*6*64*64*4:64);
    const size_t qrRows=c.rectQr?hp:kp;
    const size_t qrFloats=6*128*128+2*(2*qrRows*128+2112)+6*qrRows*128+2*qrRows+40*16;
    const bool qr=c.basis || c.rectQr;
    Buffer qrWork(qr?qrFloats*4:64),qrGather(qr?128*4:64),qrEye(qr?128*128*4:64);
    if(qr) {
        std::vector<uint32_t> indices(128,0);
        for(int j=0;j<32;++j) { indices[j]=j*128*4; indices[j+32]=(j*128+64)*4; }
        qrGather.Upload(indices.data());
        std::vector<float> eye(128*128,0.f);
        for(int j=0;j<32;++j) eye[j*33]=-1.f;
        qrEye.Upload(eye.data());
    }
    const int blockCount=c.block?kp/32:0;
    const bool large=c.automatic && h==k && (k==4096 || k==8192) && c.band && c.pipeline==2;
    const int traceLines=3*c.cores+(large?c.sweeps+1:0);
    Buffer report(64),lanes((2*c.cores+(c.block?3*kp/64:0))*64),status(64),trace(traceLines*64),
                 rowVersions(c.block?size_t(blockCount)*64:64),
                 pairCache(c.block?size_t(blockCount)*blockCount*64:64),
                 descriptor((c.rectQr?2:1)*sizeof(cgesvdj::Args));
    const bool precompute=c.v2 && c.block;
    Buffer maps(precompute?5*64*64*4:64);
    if(precompute) maps.Upload(GatherMaps().data());
    if(c.refresh) acube.Upload(cube.data());
    cgesvdj::Args p{};
    p.a=a.Address(); p.acube=acube.Address(); p.b=b.Address(); p.v=v.Address(); p.product=product.Address();
    p.uout=a.Address(); p.vout=vout.Address(); p.norms=norms.Address(); p.sigma=sigma.Address(); p.order=order.Address();
    p.lanes=lanes.Address(); p.status=status.Address(); p.trace=trace.Address();
    p.scratch=scratch.Address(); p.block=c.block;
    p.rowVersions=rowVersions.Address(); p.pairCache=c.skipUnchanged?pairCache.Address():0;
    p.pipeline=c.pipeline; p.initialSweeps=c.initial;
    p.qrWork=qrWork.Address(); p.qrGather=qrGather.Address(); p.qrEye=qrEye.Address(); p.basisSteps=c.basis;
    p.bandPasses=c.band;
    p.reserved2=(debug && c.block && k==64?1u:0u)|(c.bandCycle?2u:0u)|(c.coarseHF32?4u:0u)|(uint32_t(c.local-1)<<8)|(uint32_t(c.coarse)<<16);
    p.reserved2|=c.structured?cgesvdj::kStructured:0u;
    p.maps=precompute?maps.Address():0;
    if(c.automatic) p.reserved2|=cgesvdj::kAutoV2;
    if(large) {
        p.reserved2|=cgesvdj::kLargePipeline;
        p.coarseRadius=k==4096?12:32;
    }
    if(c.rectQr) p.reserved2|=cgesvdj::kRectQr;
    if(c.v2 && !debug) {
        if(!(wide?c.wantVh:c.wantU)) p.reserved2|=cgesvdj::kNoLong;
        if(!(wide?c.wantU:c.wantVh)) p.reserved2|=cgesvdj::kNoShort;
    }
    p.plan=c.tune?report.Address():0;
    p.seedCap=seed.cap;
    p.fixedSeed=c.tune && c.manualSeed;
    p.h=h; p.k=k; p.hp=hp; p.kp=kp; p.cores=c.cores; p.maxSweeps=c.sweeps; p.refresh=c.refresh;
    p.tolerance=c.tolerance; p.weakRelative=c.weak; p.coarseTolerance=c.coarseTolerance;
    p.floorSquared=static_cast<float>(maxColumn*1e-14); p.abi=cgesvdj::kAbi;
    std::array<cgesvdj::Args,2> plans{p,p};
    if(c.rectQr) {
        plans[1].h=k; plans[1].hp=kp;
        // V is required by the full-height refresh even for long-only output.
        if(!(p.reserved2&cgesvdj::kNoLong)) plans[1].reserved2&=~cgesvdj::kNoShort;
    }
    descriptor.Upload(plans.data());
    std::vector<float> milliseconds;
    std::vector<double> probeMs(c.repeat);
    std::vector<std::array<int64_t,8>> summaries;
    for(int rep=0;rep<c.repeat;++rep) {
        a.Upload(packed.data()); // Restore the aliased input before each independent launch.
        ACL(aclrtMemset(status.ptr,status.bytes,0,status.bytes));
        ACL(aclrtMemset(trace.ptr,trace.bytes,0,trace.bytes));
        if(c.tune) ACL(aclrtMemset(report.ptr,report.bytes,0,report.bytes));
        Event begin,end;
        ACL(aclrtRecordEvent(begin.value,runtime.stream));
        ACL(ACLRT_LAUNCH_KERNEL(cgesvdj_kernel)(c.cores,runtime.stream,descriptor.ptr));
        ACL(aclrtRecordEvent(end.value,runtime.stream));
        ACL(aclrtSynchronizeStream(runtime.stream));
        float ms=0; ACL(aclrtEventElapsedTime(&ms,begin.value,end.value)); milliseconds.push_back(ms);
        const auto values=status.Download<int64_t>();
        if(c.tune) {
            const auto fields=report.Download<int32_t>();
            auto real=[&](int i) { float x; std::memcpy(&x,&fields[i],sizeof(x)); return x; };
            const int cap=c.manualSeed?c.fp16:fields[ad::Cap];
            const int count=c.manualBasis?c.basis:fields[ad::Steps];
            if(fields[ad::Version]!=ad::version || fields[ad::Product]!=int(c.structured) ||
               cap<0 || cap>4 || count<0 || count>4 ||
               (!count && !(c.automatic && fields[ad::ReasonId]==ad::Orthogonal && !cap)) ||
               !std::isfinite(real(ad::Score)) ||
               !std::isfinite(real(ad::MaxCos)) || fields[ad::ReasonId]<ad::Graded ||
               fields[ad::ReasonId]>ad::General || values[cgesvdj::SeedSweeps]>cap ||
               (cap>0 && values[cgesvdj::SeedSweeps]<1) ||
               (p.fixedSeed && values[cgesvdj::SeedSweeps]!=cap) ||
               (rep && (seed.cap!=cap || steps!=count)))
                throw std::runtime_error("invalid or inconsistent NPU schedule");
            sampleMax=real(ad::MaxCos); sampleSmall=fields[ad::Small];
            reason=ad::Name(fields[ad::ReasonId]);
            seed={cap,c.manualSeed?"fixed":reason,real(ad::Score)};
            steps=count;
            probeMs[rep]=(fields[ad::SampleTicks]+fields[ad::GramWaitTicks]+fields[ad::DecisionTicks])/50000.0;
        }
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
    if((!wide && c.wantU) || (wide && c.wantVh)) longSide=a.Download<float>();
    if((!wide && c.wantVh) || (wide && c.wantU)) shortSide=vout.Download<float>();
    fs::create_directories(c.output);
    if(std::getenv("CGESVDJ_DUMP_INTERNALS")) {
        Write(c.output/"debug-scratch.bin",scratch.Download<float>());
        Write(c.output/"debug-b.bin",b.Download<float>());
        Write(c.output/"debug-v.bin",v.Download<float>());
        Write(c.output/"debug-lanes.bin",lanes.Download<int64_t>());
        if(c.refresh || debug) Write(c.output/"debug-product.bin",product.Download<float>());
    }
    Write(c.output/"sigma.bin",s);
    if(c.wantU) {
        std::vector<Complex> u(size_t(c.m)*k);
        const auto& src=wide?shortSide:longSide;
        const size_t plane=wide?kk:hk;
        for(int first=0;first<c.m;first+=kPackRows) {
            const int last=std::min(first+kPackRows,c.m);
            for(int col=0;col<k;++col) for(int row=first;row<last;++row) {
                const size_t offset=size_t(col)*(wide?kp:hp)+row;
                u[size_t(row)*k+col]={src[offset],src[plane+offset]};
            }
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
    t<<"engine,core,lane,pipeline_ticks,wait_ticks,pair_tasks,cube_ticks,finalize_ticks,pair_mte_ticks,arithmetic_and_normalization_ticks,skipped_pairs\n";
    for(int i=0;i<3*c.cores;++i) {
        const bool vec=i<2*c.cores;
        t<<(vec?"AIV":"AIC")<<','<<(vec?i/2:i-2*c.cores)<<','<<(vec?i%2:-1);
        for(int j=0;j<8;++j) t<<','<<times[i*8+j];
        t<<'\n';
    }
    const auto result=summaries.back();
    if(large) {
        std::ofstream log(c.output/"sweeps.csv");
        log<<"index,coarse,rounds,active_pairs,elapsed_ticks\n";
        int64_t previous=0;
        for(int i=3*c.cores;i<traceLines && times[i*8];++i) {
            const auto *row=times.data()+i*8;
            log<<i-3*c.cores<<','<<row[3]<<','<<row[2]<<','<<row[1]<<','<<row[0]-previous<<'\n';
            previous=row[0];
        }
        if(!log) throw std::runtime_error("cannot write sweep profile");
    } else fs::remove(c.output/"sweeps.csv");
    const bool direct=c.tune && !steps;
    const char* route=c.rectQr?"rect-qr":direct?"direct-check":c.tune?"joint":
                      c.block?(steps?"blocked-basis":"blocked"):"column";
    std::ofstream metrics(c.output/"metrics.json");
    metrics<<std::setprecision(9)<<"{\n  \"algorithm\": \"complex_one_sided_jacobi\",\n"
           <<"  \"cann\": \"8.2.RC1\",\n  \"abi\": "<<cgesvdj::kAbi<<",\n  \"block\": "<<c.block
           <<",\n  \"plan\": \""<<(c.v2?"adaptive-v2":c.adaptive?"adaptive":"legacy")
           <<"\",\n  \"route\": \""<<route<<"\",\n  \"adaptive_active\": "<<(c.tune?"true":"false")
           <<",\n  \"plan_reason\": \""<<reason<<"\",\n  \"sample_max_cos\": "<<sampleMax
           <<",\n  \"sample_small\": "<<sampleSmall<<",\n  \"basis_requested\": \""<<c.product<<"\""
           <<",\n  \"basis_product\": \""<<(!steps?"none":c.structured?"structured-fp32":"fp32")<<"\""
           <<",\n  \"structured_gram_steps\": "<<(c.structured?steps-int(seed.cap>0):0)
           <<",\n  \"basis_steps\": "<<steps<<",\n  \"band_passes\": "<<(direct?0:c.band)
           <<",\n  \"fp16_mode\": \""<<(c.fp16<0?(c.tune?"adaptive":"auto"):"fixed")<<"\",\n  \"fp16_cap\": "<<seed.cap
           <<",\n  \"fp16_reason\": \""<<seed.reason<<"\",\n  \"fp16_score\": "<<seed.score
           <<",\n  \"skip_unchanged\": "<<(c.skipUnchanged?"true":"false")
           <<",\n  \"pipeline_mode\": "<<c.pipeline
           <<",\n  \"large_pipeline\": "<<(large?"true":"false")
           <<",\n  \"coarse_radius_blocks\": "<<(direct?0:p.coarseRadius)
           <<",\n  \"initial_sweeps\": "<<c.initial
           <<",\n  \"local_sweeps\": "<<c.local
           <<",\n  \"coarse_sweeps\": "<<(direct?0:c.coarse)
           <<",\n  \"coarse_tolerance\": "<<c.coarseTolerance
           <<",\n  \"coarse_hf32\": "<<(c.coarseHF32 && !direct?"true":"false")
           <<",\n  \"band_cycle\": "<<(c.bandCycle && !direct?"true":"false")
           <<",\n  \"rows\": "<<c.m<<",\n  \"cols\": "<<c.n
           <<",\n  \"cores\": "<<c.cores<<",\n  \"aiv_count\": "<<2*c.cores
           <<",\n  \"wide_conjugate_transpose\": "<<(wide?"true":"false")
           <<",\n  \"cube_refresh\": "<<(c.refresh && !direct && !(c.rectQr && (p.reserved2&cgesvdj::kNoLong))?"true":"false")
           <<",\n  \"kernel_launches\": "<<c.repeat
           <<",\n  \"tolerance\": "<<c.tolerance<<",\n  \"weak_relative\": "<<c.weak
           <<",\n  \"scale_exponent\": "<<exponent<<",\n  \"timer_hz\": 50000000,\n  \"sweeps\": "<<result[cgesvdj::Sweeps]
           <<",\n  \"converged\": "<<(result[cgesvdj::Converged]?"true":"false")
           <<",\n  \"completed_weak_columns\": "<<result[cgesvdj::WeakColumns]<<",\n  \"runs\": [";
    bool allConverged=true;
    for(size_t i=0;i<milliseconds.size();++i) {
        if(i) metrics<<',';
        metrics<<"{\"kernel_ms\":"<<milliseconds[i]<<",\"sweeps\":"<<summaries[i][cgesvdj::Sweeps]
               <<",\"probe_ms\":"<<probeMs[i]
               <<",\"fp16_sweeps\":"<<summaries[i][cgesvdj::SeedSweeps]
               <<",\"fp16_ms\":"<<summaries[i][cgesvdj::SeedTicks]/50000.0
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
