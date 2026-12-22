// Standalone regression inside the same CANN build, not a production CLI.
#include "mp_mm.hpp"
#include "basis_policy.hpp"
#include "aclrtlaunch_mp_basis_encode.h"
#include "aclrtlaunch_mp_basis_mm.h"
#include "aclrtlaunch_mp_basis_mirror.h"
#include <cmath>
#include <iostream>
#include <random>
#define ACL(expr) toms25::Check((expr), #expr)

struct Context {
    int device;
    aclrtContext ctx=nullptr;
    aclrtStream stream=nullptr;
    explicit Context(int index):device(index) {
        ACL(aclInit(nullptr));
        ACL(aclrtSetDevice(device));
        ACL(aclrtCreateContext(&ctx,device));
        ACL(aclrtCreateStream(&stream));
    }
    ~Context() {
        aclrtDestroyStream(stream);
        aclrtDestroyContext(ctx);
        aclrtResetDevice(device);
        aclFinalize();
    }
};

int main(int argc,char** argv) try {
    if(argc!=2) throw std::runtime_error("usage: check_triangular_gram DEVICE");
    Context runtime(std::stoi(argv[1]));
    auto stream=runtime.stream;
    std::mt19937 gen(551);
    std::uniform_real_distribution<float> random(-.5f,.5f);
    for(int k:{512,640,1024,1152,2048,4096}) {
        const size_t bytes=size_t(k)*k*sizeof(float);
        std::vector<float> a(size_t(k)*k),ref(a.size()),got(a.size());
        toms25::Buffer data(bytes),encoded(bytes),output(bytes);
        for(int i=0;i<k;++i) for(int j=i;j<k;++j) a[i*k+j]=random(gen);
        data.Upload(a.data());
        for(int d:{0,triangular::BasisDigits(k)}) {
            for(int blocks:{1,2,20}) {
                if(blocks<20 && k>1152) continue;
                void* x=data.ptr;
                const int lanes=2*blocks;
                if(d) {
                    ACL(aclrtlaunch_mp_basis_encode(lanes,stream,x,x,encoded.ptr,k,d));
                    x=encoded.ptr;
                }
                auto run=[&](int shape,std::vector<float>& y) {
                    ACL(aclrtMemset(output.ptr,bytes,0xff,bytes));
                    ACL(aclrtlaunch_mp_basis_mm(blocks,stream,x,x,output.ptr,k,d,shape));
                    ACL(aclrtlaunch_mp_basis_mirror(lanes,stream,output.ptr,k));
                    ACL(aclrtSynchronizeStream(stream));
                    output.Download(y.data());
                };
                run(1,ref);
                for(int epoch=0;epoch<3;++epoch) {
                    run(4,got);
                    if(got!=ref) throw std::runtime_error("triangular and dense Grams disagree");
                }
                for(int t=0;t<100;++t) {
                    int i=gen()%k,j=gen()%k;
                    double sum=0,absSum=0;
                    for(int l=0;l<k;++l) {
                        auto v=double(a[i*k+l])*a[j*k+l];
                        sum+=v;absSum+=std::abs(v);
                    }
                    if(!std::isfinite(got[i*k+j]) || got[i*k+j]!=got[j*k+i] ||
                       std::abs(got[i*k+j]-sum)>5e-5*absSum+1e-6)
                        throw std::runtime_error("invalid Gram entry");
                }
                std::cout<<"PASS "<<k<<" "<<d<<" "<<blocks<<" "<<lanes<<std::endl;
            }
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
