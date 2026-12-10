#include <acl/acl.h>
#include <aclrtlaunch_transpose_probe.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>
#define CHECK(x) do { auto e=(x); if(e) throw std::runtime_error(#x ": "+std::to_string(e)); } while(0)
int main() {
    try {
        CHECK(aclInit(nullptr)); CHECK(aclrtSetDevice(0));
        aclrtStream stream; CHECK(aclrtCreateStream(&stream));
        std::vector<float> input(8192), result(40*(8192+8));
        for(int i=0;i<8192;++i) input[i]=float(i);
        void *in, *out;
        CHECK(aclrtMalloc(&in,8192*4,ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK(aclrtMalloc(&out,result.size()*4,ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK(aclrtMemcpy(in,8192*4,input.data(),8192*4,ACL_MEMCPY_HOST_TO_DEVICE));
        for(int mode=0;mode<2;++mode) {
            CHECK(aclrtlaunch_transpose_probe(40,stream,in,out,mode,128));
            CHECK(aclrtSynchronizeStream(stream));
            CHECK(aclrtMemcpy(result.data(),result.size()*4,out,result.size()*4,ACL_MEMCPY_DEVICE_TO_HOST));
            int errors=0; std::vector<uint64_t> cycles;
            for(int block=0;block<40;++block) {
                for(int r=0;r<32;++r) for(int k=0;k<8;++k) for(int c=0;c<32;++c) {
                    int off=block*(8192+8)+(r*8+k)*32+c;
                    if(result[off] != input[(c*8+k)*32+r]) {
                        if(errors++<4) std::cerr<<"mismatch "<<r<<','<<k<<','<<c<<" got "<<result[off]<<'\n';
                    }
                }
                uint64_t t; std::memcpy(&t,&result[block*(8192+8)+8192],8); cycles.push_back(t);
            }
            std::sort(cycles.begin(),cycles.end());
            std::cout<<"mode="<<mode<<" errors="<<errors<<" cycles_per_transpose="<<cycles[20]/128.0<<std::endl;
            if(errors) return 1;
        }
        CHECK(aclrtFree(in)); CHECK(aclrtFree(out)); CHECK(aclrtDestroyStream(stream));
        CHECK(aclrtResetDevice(0)); CHECK(aclFinalize());
    } catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; return 1; }
}
