// Independent device check for digit packing, anti-diagonal dot products,
// stream slot reuse and Horner updates. No Jacobi code is involved.
#include "mp_projection.hpp"
#include "packed_probe.hpp"
#include <cmath>
#include <iostream>
#include <random>

namespace {
class Session {
    aclrtContext ctx=nullptr;
public:
    aclrtStream stream=nullptr;
    Session() {
        using toms25::Check;
        Check(aclInit(nullptr),"aclInit");
        Check(aclrtSetDevice(1),"logical device 1");
        Check(aclrtCreateContext(&ctx,1),"context");
        Check(aclrtCreateStream(&stream),"stream");
    }
    ~Session() {
        if(stream) aclrtDestroyStream(stream);
        if(ctx) aclrtDestroyContext(ctx);
        aclrtResetDevice(1);
        aclFinalize();
    }
};

void Probe(aclrtStream stream,int m,int n,bool cancel) {
    std::mt19937 rng(4171+m+n);
    std::uniform_real_distribution<float> random(-1.0f,1.0f);
    std::vector<float> a(m*n),l(m*n),b(n*n);
    for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
        const int k=i*n+j;
        if(cancel && (i&1)) {
            // A deliberately ill-conditioned dot. Most of the leading
            // products cancel despite non-representable FP16 operands.
            a[k]=std::nextafter(-a[k-n],1.0f);
            l[k]=l[k-n];
        } else {
            a[k]=random(rng);
            l[k]=random(rng)/std::sqrt(static_cast<float>(m));
        }
    }
    toms25::Buffer x(m*n*4),q(m*n*4),out(n*n*4);
    x.Upload(a.data()); q.Upload(l.data());
    for(int rep=0;rep<2;++rep) {
        triangular::RefreshProjection projection(x.ptr,q.ptr,out.ptr,m,n);
        toms25::Buffer workspace(projection.Workspace());
        projection.Run(stream,workspace.ptr);
        toms25::Check(aclrtSynchronizeStream(stream),"projection probe");
        projection.CheckCompletion();
        out.Download(b.data());
        double diff=0, norm=0, peak=0;
        for(int i=0;i<n;++i) for(int j=0;j<n;++j) {
            double dot=0;
            for(int k=0;k<m;++k) dot+=double(l[k*n+i])*a[k*n+j];
            const double error=b[i*n+j]-dot;
            diff+=error*error; norm+=dot*dot;
            peak=std::max(peak,std::abs(error));
        }
        const double rel=std::sqrt(diff/norm);
        std::cout<<m<<","<<n<<","<<cancel<<","<<rep<<","<<rel<<","<<peak<<std::endl;
        if(!std::isfinite(rel) || rel>(cancel?1e-4:3e-7) || peak>(cancel?5e-11:5e-7))
            throw std::runtime_error("digit projection mismatches FP64");
    }
}
}
int main(int argc,char** argv) {
    try {
        Session session;
        if(argc==2 && std::string(argv[1])=="--packed-columns") {
            std::cout<<"mode,m,n,cancel,relative_frobenius,layered_ms,packed_columns_ms,check\n";
            for(bool cancel:{false,true}) {
                ProbePackedRight(session.stream,320,64,cancel,false,true);
                ProbePackedRight(session.stream,8000,64,cancel,false,true);
                ProbePackedRight(session.stream,576,320,cancel,false,true);
                ProbePackedRight(session.stream,576,512,cancel,false,true);
            }
            return 0;
        }
        if(argc==2 && std::string(argv[1])=="--packed") {
            std::cout<<"mode,m,n,cancel,relative_frobenius,layered_ms,packed_ms,check\n";
            for(bool cancel:{false,true}) {
                ProbePackedRight(session.stream,33,32,cancel);
                ProbePackedRight(session.stream,131,64,cancel);
                ProbePackedRight(session.stream,8000,64,cancel);
                ProbePackedRight(session.stream,321,320,cancel);
                ProbePackedRight(session.stream,513,512,cancel);
            }
            return 0;
        }
        if(argc==2 && std::string(argv[1])=="--stacked") {
            std::cout<<"mode,m,n,cancel,relative_frobenius,layered_ms,stacked_ms,check\n";
            for(bool cancel:{false,true}) {
                ProbePackedRight(session.stream,17,15,cancel,true);
                ProbePackedRight(session.stream,131,63,cancel,true);
                ProbePackedRight(session.stream,813,64,cancel,true);
                ProbePackedRight(session.stream,2049,320,cancel,true);
                ProbePackedRight(session.stream,1025,576,cancel,true);
            }
            return 0;
        }
        if(argc!=1) throw std::runtime_error("usage: refresh_probe [--packed|--stacked|--packed-columns]");
        std::cout<<"rows,cols,cancellation,rep,relative_frobenius,max_absolute\n";
        Probe(session.stream,127,63,false);
        Probe(session.stream,256,128,false);
        Probe(session.stream,1024,128,true);
        Probe(session.stream,8192,64,true);
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
