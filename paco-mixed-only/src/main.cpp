#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "acl/acl.h"
#include "gram_refinement_options.hpp"
#include "qr_shape_policy.hpp"
#include "rectangular_policy.hpp"
#include "basis_policy.hpp"
#include "fp16_policy.hpp"
#include "adaptive_plan.hpp"
#include "tsqr_policy.hpp"
#include "square_tile_policy.hpp"
#include "projection_contract.hpp"
#include "pair_version_cache.hpp"
#include "rank_output_policy.hpp"
#include "band_start.hpp"
#include "pair_schedule_policy.hpp"
#include "stage3_profile_options.hpp"
#include "stage3_profile_layout.hpp"
#ifndef SVD_ENABLE_GRAM_REFINEMENT
#define SVD_ENABLE_GRAM_REFINEMENT 1
#endif
#include "aclrtlaunch_blocked_jacobi_fused.h"

static void Check(aclError status, const char* what)
{
    if (status != ACL_SUCCESS) throw std::runtime_error(std::string(what) + ": ACL " + std::to_string(status));
}
#define ACL(call) Check((call), #call)

struct Runtime {
    int device; aclrtContext context = nullptr; aclrtStream stream = nullptr;
    explicit Runtime(int d) : device(d) {
        ACL(aclInit(nullptr)); ACL(aclrtSetDevice(device));
        ACL(aclrtCreateContext(&context, device)); ACL(aclrtCreateStream(&stream));
    }
    ~Runtime() {
        if (stream) aclrtDestroyStream(stream);
        if (context) aclrtDestroyContext(context);
        aclrtResetDevice(device); aclFinalize();
    }
};

static int Integer(const char* value) {
    size_t used = 0; int n = std::stoi(value, &used);
    if (value[used] != '\0') throw std::runtime_error("invalid integer");
    return n;
}

struct Config {
    int device,rows,cols,sweeps=100,repeat=1;
    bool adaptive=true,manualSteps=false,manualProduct=false;
    bool fixedSeed=false,autoSeed=false;
    triangular::BasisProduct basisProduct=triangular::BasisProduct::Fp32;
    int projectionSteps=1,refreshAfter=1,mpFp16MaxSweeps=1,mpFp16Block=0,mpFp32Block=0,mpDiagLocalSweeps=1;
    float tol=2.5f*std::numeric_limits<float>::epsilon(),mpFp16Tol=1e-2f;
    bool useMicroFinish=false,computeU=false,computeVt=true,fixed=false,skipUnchangedPairs=true,traceQr=false;
    std::string input,output,precision="mixed",preset="aspect",leftBasis="auto",mpFinalQNormalize="auto";
    std::string tallSeed="auto",tallFinal="auto",tallProduct="auto",tallQr="auto";
    blocked_jacobi::BandStart band{0,0};
    blocked_jacobi::PairOrder pairOrder=blocked_jacobi::PairOrder::Auto;
    triangular::RowOrder rowOrder=triangular::RowOrder::Auto;
    triangular::QForm qrForm=triangular::QForm::Auto;
    blocked_jacobi::PairSchedule pairSchedule=blocked_jacobi::PairSchedule::Auto;
};


template<class T> static void Write(const std::string& path, const std::vector<T>& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
    if (!f) throw std::runtime_error("cannot write " + path);
}
static int Cores(int device, aclrtDevAttr attr) {
    int64_t count = 0;
    ACL(aclrtGetDeviceInfo(device, attr, &count));
    if (count < 1 || count > 256) throw std::runtime_error("invalid device core count");
    return static_cast<int>(count);
}


static int ZeroInput(const Config& c) {
    int k=std::min(c.rows,c.cols);
    Write(c.output+"/sigma.bin",std::vector<float>(k));
    auto identity=[&](int m,int n,const char* name){
        std::vector<float> v(size_t(m)*n);
        for(int i=0;i<k;++i) v[size_t(i)*n+i]=1;
        Write(c.output+name,v);
    };
    if(c.computeU) identity(c.rows,k,"/Q.bin");
    else std::filesystem::remove(c.output+"/Q.bin");
    if(c.computeVt) identity(k,c.cols,"/Vt.bin");
    else std::filesystem::remove(c.output+"/Vt.bin");
    if(c.computeU || c.computeVt){
        std::vector<int32_t> order(k);
        std::iota(order.begin(),order.end(),0);
        Write(c.output+"/Q_order.bin",order);
    } else std::filesystem::remove(c.output+"/Q_order.bin");
    std::ofstream out(c.output+"/metrics.json");
    out<<R"({"algorithm":"zero","stream_ms":[],"converged":true})";
    return out?0:1;
}
#include "triangular_mixed.hpp"

int main(int argc,char** argv) try {
    if(argc<6) throw std::runtime_error("usage: jacobi_svd_main DEVICE M N INPUT_DIR OUTPUT_DIR [--compute-u on|off] [--compute-vt on|off] [--repeat N] [--plan legacy|adaptive] [--fp16-sweeps auto|0..4] [--basis-product fp32|rot128|structured-fp32|hybrid] [--basis-steps N]");
    Config c;
    int basisSteps=0;
    c.device=Integer(argv[1]); c.rows=Integer(argv[2]); c.cols=Integer(argv[3]);
    c.input=argv[4]; c.output=argv[5];
    for(int i=6;i<argc;i+=2){
        if(i+1>=argc) throw std::runtime_error("missing option value");
        std::string key=argv[i],v=argv[i+1];
        if(key=="--repeat") c.repeat=Integer(argv[i+1]);
        else if(key=="--plan") {
            if(v!="legacy" && v!="adaptive") throw std::runtime_error("expected legacy or adaptive");
            c.adaptive=v=="adaptive";
        } else if(key=="--fp16-sweeps") {
            c.autoSeed=(v=="auto");
            c.fixedSeed=!c.autoSeed;
            c.mpFp16MaxSweeps=c.autoSeed?1:Integer(argv[i+1]);
            if(c.mpFp16MaxSweeps<0 || c.mpFp16MaxSweeps>4)
                throw std::runtime_error("expected auto or 0..4 FP16 sweeps");
        } else if(key=="--basis-steps") {
            c.manualSteps=true;
            basisSteps=Integer(argv[i+1]);
            if(basisSteps<1 || basisSteps>4) throw std::runtime_error("expected 1..4 basis steps");
        } else if(key=="--basis-product") {
            c.manualProduct=true;
            if(v=="fp32") c.basisProduct=triangular::BasisProduct::Fp32;
            else if(v=="hybrid") c.basisProduct=triangular::BasisProduct::Hybrid;
            else if(v=="rot128") c.basisProduct=triangular::BasisProduct::Rot128;
            else if(v=="structured-fp32") c.basisProduct=triangular::BasisProduct::StructuredFp32;
            else throw std::runtime_error("expected fp32, rot128, structured-fp32 or hybrid");
        } else if(v!="on" && v!="off") throw std::runtime_error("expected on or off");
        else if(key=="--compute-u") c.computeU=v=="on";
        else if(key=="--compute-vt") c.computeVt=v=="on";
        else throw std::runtime_error("unknown option "+key);
    }
    const int n=std::min(c.rows,c.cols),m=std::max(c.rows,c.cols);
    if(c.device<0 || c.repeat<1 || n<1 || m>8192)
        throw std::runtime_error("invalid device, repeat count or mixed shape");
    c.projectionSteps=n<512?1:(n<2048 || n>=8192?3:4);
    const auto plan=triangular::PlanRectangular(m,n);
    if(basisSteps) {
        if(n<512 || plan.qrSeed) throw std::runtime_error("basis steps require a generic solve with K >= 512");
        c.projectionSteps=basisSteps;
    }
    if(plan.qrSeed){
        c.tallSeed="qr";
        c.tallFinal=plan.micro?"polish":"factor";
        c.useMicroFinish=plan.micro;
        c.projectionSteps=1;
        if(plan.packed) c.tallProduct="packed";
        // A zero-extended panel necessarily has a zero pivot.
        if(plan.micro && n==plan.width && triangular::UseSinglePanel(m,n,c.qrForm,false))
            c.tallQr="guarded";
    }
    c.mpFp16Block=n<1024?16:(n<=2048?32:64);
    c.mpFp32Block=n<1024?16:(n<8192?32:64);
    if(n>=320 || plan.band){
        c.pairOrder=blocked_jacobi::PairOrder::Anti;
        const int nb=((n+c.mpFp32Block-1)/c.mpFp32Block+1)/2*2;
        c.band.passes=4; c.band.width=std::max(1,nb/(plan.band?8:16)); c.band.compact=true;
    }
    std::filesystem::create_directories(c.output);
    return RunTriangularSvd(c);
} catch(const std::exception& e){
    std::cerr<<e.what()<<std::endl;
    return 1;
}
