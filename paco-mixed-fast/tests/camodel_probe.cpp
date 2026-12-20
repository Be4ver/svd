// Functional probes only. Link exclusively to libruntime_camodel, never to
// the hardware runtime. Graph tests replace ACLNN calls with CPU references.
#include <dlfcn.h>
#include <cstring>
#include "experiment/runtime/runtime/rt.h"
#define main unused_production_cli
#include "../src/main.cpp"
#undef main
#ifdef SVD_CAMODEL_GRAPH
#include "camodel_reference_ops.hpp"
#include "packed_probe.hpp"
#endif
#ifdef SVD_CAMODEL_PAIRS
#include "aclrtlaunch_pair_probe.h"
#endif
#ifdef SVD_CAMODEL_ORDER
#include "aclrtlaunch_order_probe.h"
#endif
#ifdef SVD_CAMODEL_RANK
#include "aclrtlaunch_rank_probe.h"
#endif
#ifdef SVD_CAMODEL_GRAM
#include "aclrtlaunch_gram_probe.h"
#endif

// The simulated runtime accepts a small subset of single-stream copies.
extern "C" aclError aclrtMalloc(void** p,size_t n,aclrtMemMallocPolicy) {
    return rtMalloc(p,n,RT_MEMORY_HBM,0);
}
extern "C" aclError aclrtFree(void* p) { return rtFree(p); }
extern "C" aclError aclrtMemset(void* p,size_t n,int32_t a,size_t count) {
    return rtMemset(p,n,a,count);
}
extern "C" aclError aclrtMemcpy(void* d,size_t n,const void* src,size_t count,aclrtMemcpyKind k) {
    if(k==ACL_MEMCPY_DEVICE_TO_HOST) return rtMemcpy(d,n,src,count,RT_MEMCPY_DEVICE_TO_HOST);
    if(k==ACL_MEMCPY_HOST_TO_DEVICE) return rtMemcpy(d,n,src,count,RT_MEMCPY_HOST_TO_DEVICE);
    return ACL_ERROR_INVALID_PARAM;
}

namespace {
constexpr float tol=2.5f*std::numeric_limits<float>::epsilon();
using toms25::Buffer;
using toms25::Read;
using toms25::Save;

void Run(rtStream_t stream,const std::string& mode,int rows,int cols,int setting,bool q,bool v,
         int bandSweeps,int bandWidth,bool compactBand) {
#ifdef SVD_CAMODEL_RANK
    if(mode=="rank") {
        const int n=rows,k=n/40;
        if(cols!=1 || n<128 || n>16384 || n%128 || setting<0 || setting>2)
            throw std::runtime_error("unsupported rank test");
        const bool half=v;
        const size_t extent=size_t(k)*n;
        Buffer order(n*4),sigma(n*4),scales(41*8*4),norms(n*4);
        Buffer matrix(setting==1?0:extent*(half?2:4)),vt(setting==1?0:extent*4);
        if(setting!=1) matrix.Upload(Read("matrix.bin",matrix.bytes/4).data());
        if(setting==2) {
            if(half) throw std::runtime_error("reorder requires FP32");
            Buffer done(40*8*4);
            order.Upload(Read("given.bin",n).data());
            Check(aclrtlaunch_mp_q_reorder(40,stream,matrix.ptr,vt.ptr,order.ptr,k,n,k,done.ptr,1),
                  "full width Q reorder");
            Check(rtStreamSynchronize(stream),"reorder sync");
            triangular::CheckSorted(done,k,true);
            Save("Q.bin",vt);
            return;
        }
        std::vector<float> values(41*8,0.f);
        values[320]=.5f;
        values[321]=1.f;
        scales.Upload(values.data());
        norms.Upload(Read("norms.bin",n).data());
        auto run=[&](int phase) {
            Check(aclrtlaunch_rank_probe(phase==2?40:1,stream,matrix.ptr,norms.ptr,
                  scales.ptr,sigma.ptr,order.ptr,vt.ptr,n,phase,half,q),"rank phase");
            Check(rtStreamSynchronize(stream),"rank sync");
        };
        Buffer& permutation=q?order:sigma;
        if(setting==1) {
            run(1);
        } else {
            permutation.Upload(Read("given.bin",n).data());
            if(!half) run(4);
            run(0);
            run(3);
            Save("Vt.bin",vt);
            // Restore in-place indices after the first lane wrote its sigma.
            permutation.Upload(Read("given.bin",n).data());
        }
        Save("order.bin",permutation);
        run(2);
        Save("norm_result.bin",norms);
        Save("sigma.bin",sigma);
        Save("scales.bin",scales);
        return;
    }
#endif
    const size_t count=static_cast<size_t>(rows)*cols;
#ifdef SVD_CAMODEL_ORDER
    if (mode=="order") {
        const int m=rows, batch=cols, mp=(m+63)/64*64;
        if (m<8 || batch>8 || setting<0 || setting>2 || (setting && m>320))
            throw std::runtime_error("invalid order test");
        const size_t stride=setting==1?mp:m;
        const size_t src=setting?batch*stride*stride:8;
        const size_t dst=setting?batch*m*m:8;
        Buffer norms(count*4),packed(batch*mp*64*4),order(batch*mp*4),inverse(batch*mp*4),
               input(src*4),result(dst*4),sigma(count*4);
        norms.Upload(Read("A_batch.bin",count).data());
        if(setting) input.Upload(Read("init.bin",src).data());
        Check(aclrtMemset(inverse.ptr,inverse.bytes,0,inverse.bytes),"zero inverse");
        Check(aclrtMemset(order.ptr,order.bytes,0xff,order.bytes),"order sentinel");
        Check(aclrtMemset(result.ptr,result.bytes,0xff,result.bytes),"Q sentinel");
        Check(aclrtlaunch_order_probe(20,stream,norms.ptr,packed.ptr,order.ptr,inverse.ptr,
              input.ptr,result.ptr,sigma.ptr,m,batch,setting),"order probe");
        Check(rtStreamSynchronize(stream),"simulated order sync");
        Save("order.bin",order);
        Save("inverse.bin",inverse);
        if(setting) Save("Q.bin",result);
        return;
    }
#endif
#ifdef SVD_CAMODEL_GRAM
    if (mode=="gram") {
        if ((rows!=64 && rows!=128) || cols%32 || setting<1 || setting>2)
            throw std::runtime_error("invalid Gram probe shape");
        const size_t bytes=rows*rows*4;
        Buffer input(2*count*4),scratch(7*bytes),result(2*bytes);
        input.Upload(Read("A_batch.bin",2*count).data());
        Check(aclrtMemset(scratch.ptr,scratch.bytes,0xff,scratch.bytes),"sentinel for Gram probe");
        Check(aclrtMemset(result.ptr,result.bytes,0xff,result.bytes),"sentinel for assembled Gram");
        Check(aclrtlaunch_gram_probe(1,stream,input.ptr,scratch.ptr,result.ptr,rows,cols,setting,int(q)+2*int(v)),
              "Gram probe");
        Check(rtStreamSynchronize(stream),"simulated Gram sync");
        Save("G.bin",scratch);
        Save("assembled.bin",result);
        return;
    }
#endif
#ifdef SVD_CAMODEL_GRAPH
    if(mode=="digits") {
        using namespace projection_contract;
        const bool packed=setting==3 || setting==4;
        if(kDigitBytes!=1 || count>(1u<<21) || (!packed && setting!=0 && setting!=1)
           || (packed && !PackedRightSupported(cols)) || (setting==4 && rows!=cols)
           || kDigits!=bandSweeps)
            throw std::runtime_error("invalid INT8 encoding probe");
        const int tile=packed?PackedTile(count,cols):kTile;
        const int phase=packed?setting-3:setting;
        Buffer x(count*4),out(count*kDigits*(setting==4?kDigits:1)),done(kLanes*kLineBytes);
        x.Upload(Read("A_batch.bin",count).data());
        Check(aclrtMemset(out.ptr,out.bytes,0x55,out.bytes),"digit sentinel");
        Check(aclrtMemset(done.ptr,done.bytes,0xff,done.bytes),"digit completion sentinel");
        Check(aclrtlaunch_mp_projection(kLanes,stream,x.ptr,out.ptr,done.ptr,count,setting,
                                       packed?cols:0,kDigits,float(DigitScale(q))),"digit probe");
        Check(rtStreamSynchronize(stream),"digit sync");
        std::vector<int32_t> records(done.bytes/4);
        done.Download(records.data());
        for(int lane=0;lane<kLanes;++lane) {
            const auto* p=records.data()+lane*(kLineBytes/4);
            if(p[0]!=kComplete+phase || p[1]!=lane || p[2]!=ExpectedElements(count,lane,tile))
                throw std::runtime_error("missing digit writer");
        }
        std::vector<uint8_t> bytes(out.bytes);
        out.Download(bytes.data());
        Write("digits.bin",bytes);
        return;
    }
    if(mode=="tail64") {
        if(rows!=64 || cols!=64 || (setting!=0 && setting!=1)
           || bandSweeps<-40 || bandSweeps>40)
            throw std::runtime_error("invalid short-side comparison");
        const bool parallel=setting, wide=q;
        const float scale=std::ldexp(1.f,bandSweeps);
        const int limit=100;
        Buffer r(4*count),basis(4*count),wt(4*count),jt(4*count),sigma(64*4),
               status(32),done(40*64),tail(9*64),rawSigma(64*4),out(wide?0:4*count);
        r.Upload(Read("A_batch.bin",count).data());
        basis.Upload(Read("init.bin",count).data());
        Check(aclrtMemset(status.ptr,status.bytes,0xff,status.bytes),"Jacobi sentinel");
        Check(aclrtMemset(done.ptr,done.bytes,0xff,done.bytes),"right product sentinel");
        Check(aclrtMemset(tail.ptr,tail.bytes,0xff,tail.bytes),"correction sentinel");
        Check(aclrtlaunch_mp_micro(1,stream,r.ptr,parallel?rawSigma.ptr:sigma.ptr,wt.ptr,jt.ptr,
              status.ptr,64,parallel?1.f:scale,tol,limit,parallel?0:2,1,nullptr),"finish 64");
        // Reuse R as destination for wide matrices to exercise the read barrier.
        Buffer& dst=wide?r:out;
        void* left=wide?basis.ptr:wt.ptr;
        void* right=wide?wt.ptr:basis.ptr;
        if(parallel)
            triangular::ParallelTail64(stream,r.ptr,wt.ptr,jt.ptr,status.ptr,
                                       rawSigma.ptr,sigma.ptr,scale,tail.ptr,wide?nullptr:basis.ptr,
                                       wide?nullptr:dst.ptr,wide?nullptr:done.ptr);
        if(!parallel || wide) triangular::RightProduct64(stream,left,right,dst.ptr,done.ptr);
        Check(rtStreamSynchronize(stream),"short refinement sync");
        int serialRows=0;
        const auto result=triangular::MicroCompletion(status,limit,serialRows);
        triangular::CheckRight64(done);
        const int parallelRows=parallel?triangular::CheckTail64(tail):0;
        if(!result.second || (parallel?serialRows:parallelRows))
            throw std::runtime_error("unexpected tail status");
        std::cout<<"tail64 sweeps="<<result.first<<" refined="<<(serialRows+parallelRows)<<std::endl;
        Save("sigma.bin",sigma);
        Save("Q.bin",jt);
        Save("Vt.bin",wt);
        Save("result.bin",dst);
        return;
    }
    if(mode=="right64") {
        if(rows!=64 || cols!=64) throw std::runtime_error("short product shape");
        Buffer x(count*4),y(count*4),z(count*4),done(40*64);
        x.Upload(Read("A_batch.bin",count).data());
        y.Upload(Read("init.bin",count).data());
        Check(aclrtMemset(done.ptr,done.bytes,0xff,done.bytes),"short product sentinel");
        triangular::RightProduct64(stream,x.ptr,y.ptr,z.ptr,done.ptr);
        Check(rtStreamSynchronize(stream),"short product sync");
        triangular::CheckRight64(done);
        Save("product.bin",z);
        return;
    }
    if(mode=="projection" || mode=="stacked" || mode=="packed-columns") {
        graph_reference::stream=stream;
        ProbePackedRight(stream,rows,cols,setting!=0,mode=="stacked",mode=="packed-columns");
        return;
    }
#endif
#ifdef SVD_CAMODEL_PAIRS
    if (mode=="pairs" || mode=="dots") {
        if (mode=="dots" && (v || q || (rows==128 && cols<1024)))
            throw std::runtime_error("unsupported correction probe");
        if((rows!=32 && rows!=64 && rows!=128) || cols%32 || setting<1 || setting>64)
            throw std::runtime_error("invalid pair probe shape");
        const size_t len=static_cast<size_t>(rows)*rows*setting;
        Buffer x(count*setting*4),g(len*4),r(len*(v?2:4)),flags(32*setting);
        x.Upload(Read("A_batch.bin",count*setting).data());
        g.Upload(Read("G.bin",len).data());
        Check(aclrtlaunch_pair_probe(1,stream,x.ptr,g.ptr,r.ptr,flags.ptr,rows,cols,setting,mode=="dots"?2:int(q),v),
              "simulated pair solver");
        Check(rtStreamSynchronize(stream),"simulated pair sync");
        if (mode=="dots") {
            Save("corrected.bin",g);
            return;
        }
        Save("R.bin",r);
        Save("flags.bin",flags);
        return;
    }
#endif
    auto matrix=Read("A_batch.bin",count);
    Buffer a(count*4);
    if(mode=="micro" || mode=="finish64") {
        if(rows!=cols || (mode=="finish64"?rows!=64:!triangular::MicroOrder(rows)))
            throw std::runtime_error("micro shape");
        float mag=0;
        for(auto x:matrix) mag=std::max(mag,std::abs(x));
        if(mag==0.f) throw std::runtime_error("zero input bypasses the micro kernel");
        int exponent=0;
        std::frexp(mag,&exponent);
        mag=std::ldexp(1.0f,std::min(exponent,127));
        for(auto& x:matrix) x/=mag;
        Buffer u(q?a.bytes:0),vt(v?a.bytes:0),sigma(cols*4),status(32);
        a.Upload(matrix.data());
        Check(aclrtlaunch_mp_micro(1,stream,a.ptr,sigma.ptr,vt.ptr,u.ptr,status.ptr,cols,mag,tol,100,setting,1,nullptr),
              "simulated micro SVD");
        Check(rtStreamSynchronize(stream),"micro sync");
        Save("sigma.bin",sigma);
        if(q) Save("Q.bin",u);
        if(v) Save("Vt.bin",vt);
        Save("status.bin",status);
        return;
    }
    a.Upload(matrix.data());
    if(mode=="qr") {
        if(rows<cols) throw std::runtime_error("QR probe needs at least as many rows as columns");
        Buffer u(q?a.bytes:0),r(cols*cols*4);
        std::vector<float> saved(matrix.size(),std::numeric_limits<float>::quiet_NaN());
        r.Upload(saved.data());
        if(q) u.Upload(saved.data());
        NativeHouseholderQr qr(a.ptr,u.ptr,r.ptr,rows,cols,cols,1,nullptr,setting==1,
                               v?triangular::QForm::Thin:triangular::QForm::Full,
                               false,nullptr,setting==2);
        qr.Prepare();
        qr.Run(stream);
        Check(rtStreamSynchronize(stream),"QR sync");
        const int choice=qr.CheckCompletion();
        if(setting==2) std::cout<<"guarded_qr_status="<<choice<<std::endl;
        a.Download(saved.data());
        if(std::memcmp(saved.data(),matrix.data(),a.bytes))
            throw std::runtime_error("QR overwrote its device input");
        std::cout<<"input_preserved=1 aligned_io="<<int(qr.AlignedIo())<<std::endl;
        if(q) Save("Q.bin",u);
        Save("R.bin",r);
        if(qr.RowPermutation().bytes) Save("order.bin",qr.RowPermutation());
        return;
    }
    if(mode=="stage" && rows<=cols && (setting==16 || setting==32 || setting==64)) {
        Buffer init(q?rows*rows*4:0),ordered(init.bytes),done(q?40*8*4:0);
        if(q) init.Upload(Read("init.bin",rows*rows).data());
        toms25::JacobiStage jac(rows,cols,setting,false,q,nullptr,false,true,100,
                                SVD_PROFILE_STAGE3!=0,v);
        jac.Prepare();
        blocked_jacobi::BandStart band{bandSweeps,bandWidth,compactBand};
        jac.Launch(stream,a.ptr,init.ptr,100,tol,false,nullptr,1,true,false,true,band);
        if(q) Check(aclrtlaunch_mp_q_reorder(40,stream,jac.qout.ptr,ordered.ptr,jac.order.ptr,
                     rows,rows,rows,done.ptr,1),"simulated row order");
        Check(rtStreamSynchronize(stream),"stage sync");
        std::vector<int64_t> skips;
        auto result=jac.Completion(&skips);
        if(result.first<=bandSweeps) throw std::runtime_error("missing full sweep");
        std::cout<<"skips=";
        for(int i=0;i<result.first;++i) std::cout<<(i?",":"")<<skips[i];
        std::cout<<std::endl;
        if(!result.second) throw std::runtime_error("Jacobi did not converge");
        jac.Export("stage_probe.csv",0,result.first,band);
        std::cout<<"diagonal_cache="<<int(jac.reuseGram)<<std::endl;
        std::cout<<"compact_pair_cache="<<int(SVD_COMPACT_PAIR_CACHE)<<std::endl;
        std::cout<<"row_generations="<<int(blocked_jacobi::UseRowGenerations(true,jac.nb,100))<<std::endl;
        std::cout<<"fused_skip="<<int(SVD_FUSED_SKIP)<<std::endl;
        std::cout<<"reuse_output_norms="<<int(SVD_REUSE_OUTPUT_NORMS)<<std::endl;
        std::cout<<"sweeps="<<result.first<<std::endl;
        if(q) {
            triangular::CheckSorted(done,rows,true);
            Save("Q.bin",ordered);
        }
        if(v) Save("Vt.bin",jac.vt);
        Save("sigma.bin",jac.sigma);
        return;
    }
    throw std::runtime_error("invalid camodel probe");
}
} // namespace
int main(int argc,char** argv) {
    Dl_info info{};
    // Use msprof op simulator --export on the completed dump. Do not
    // permit wrappers or hardware RT implementations at dispatch time.
    for(const auto* fn:{(void*)rtSetDevice,(void*)rtStreamCreate,(void*)rtMalloc,
                        (void*)rtStreamSynchronize,(void*)rtDeviceReset}) {
        if(!dladdr(fn,&info) || !strstr(info.dli_fname,"libruntime_camodel.so")) return 81;
    }
    auto loaded=[](const char* lib){ return dlopen(lib,RTLD_LAZY|RTLD_NOLOAD)!=nullptr; };
    if(!loaded("libruntime_camodel.so") || !loaded("libnpu_drv_camodel.so") ||
       loaded("libruntime.so") || loaded("libascendcl.so")) return 82;
    if(argc<7) return 2;
    const int m=std::stoi(argv[2]), n=std::stoi(argv[3]);
    const bool testRank=std::string(argv[1])=="rank";
    if(m<1 || n<1 || m>(testRank?16384:8192) || n>8192) return 2;
    std::cout<<"using "<<info.dli_fname<<std::endl;
    Check(rtSetSocVersion("Ascend910B3"),"sim soc");
    Check(rtSetDevice(0),"sim device");
    rtStream_t stream;
    Check(rtStreamCreate(&stream,0),"sim stream");
    int code=0;
    try {
#ifdef SVD_CAMODEL_GRAPH
        if (std::string(argv[1])=="graph") {
            graph_reference::stream=stream;
            argv[1]=const_cast<char*>("1");
            Config c=Parse(argc,argv);
            if ((c.precision!="mixed" && c.precision!="fp32-iter" && c.precision!="fp32" &&
                 c.precision!="fp16") || c.input!="." || c.output!="." ||
                c.repeat>3 || std::min(m,n)>320)
                throw std::runtime_error("unsupported reference graph");
            std::cout<<"CAModel with CPU reference operators; timing disabled"<<std::endl;
            code=c.IsIteration()?RunTriangularSvd(c) : ::Run(c);
        } else
#endif
        Run(stream,argv[1],m,n,std::stoi(argv[4]),std::stoi(argv[5])!=0,std::stoi(argv[6])!=0,
            argc>7?std::stoi(argv[7]):0,argc>8?std::stoi(argv[8]):0,argc>9 && std::stoi(argv[9])!=0);
    }
    catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; code=3; }
    Check(rtStreamDestroy(stream),"sim free");
    Check(rtDeviceReset(0),"sim reset");
    return code;
}
