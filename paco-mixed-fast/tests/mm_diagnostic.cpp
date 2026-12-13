#include "mp_mm.hpp"
#include <cstdint>
#include <iostream>
#include <vector>
using namespace toms25;
void Probe(int m, int k, bool fp16,int mode,aclrtStream stream) {
    size_t size=static_cast<size_t>(m)*k;
    Buffer l(size*(fp16?2:4)),x(l.bytes),output(m*m*4);
    if(fp16) {
        std::vector<uint16_t> mat(size,0x3c00);
        l.Upload(mat.data());
        for(int i=0;i<m;i++) mat[i]=0x4000;
        x.Upload(mat.data());
    } else {
        std::vector<float> mat(size,1);
        l.Upload(mat.data());
        for(int i=0;i<m;i++) mat[i]=2;
        x.Upload(mat.data());
    }
    Tensor a(l.ptr,k,m,true,0,fp16?ACL_FLOAT16:ACL_FLOAT),b(x.ptr,k,m,false,0,fp16?ACL_FLOAT16:ACL_FLOAT),c(output.ptr,m,m);
    uint64_t w=0;
    aclOpExecutor* executor=nullptr;
    Check(aclnnMmGetWorkspaceSize(a.p,b.p,c.p,mode,&w,&executor),"aclnnMm plan");
    Buffer workspace(w);
    Check(aclnnMm(workspace.ptr,w,executor,stream),"aclnnMm");
    Check(aclrtSynchronizeStream(stream),"sync");
    std::vector<float> h(m*m);
    output.Download(h.data());
    int wrong=0;
    for(auto v:h) wrong+=v!=(k+1);
    std::cout<<m<<","<<k<<","<<fp16<<","<<mode<<","<<k+1<<","<<h[0]<<","<<wrong<<std::endl;
}
int main() {
    aclrtContext c=nullptr;
    aclrtStream s=nullptr;
    Check(aclInit(nullptr),"acl");
    Check(aclrtSetDevice(1),"device 1");
    Check(aclrtCreateContext(&c,1),"ctx");
    Check(aclrtCreateStream(&s),"stream");
    std::cout<<"m,k,f16,mode,expect,first,wrong"<<std::endl;
    for(int m:{64,512}) for(int k:{2048,8192,16384,40960,65536,98304}) {
        for(int mode:{-1,0,1}) {
            try {Probe(m,k,mode==-1,mode<0?0:mode,s);}
            catch(const std::exception& e) {std::cerr<<e.what()<<std::endl;return 1;}
        }
    }
    aclrtDestroyStream(s);
    aclrtDestroyContext(c);
    aclrtResetDevice(1);
    aclFinalize();
}
