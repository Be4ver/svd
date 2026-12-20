// Functional test of the batch executable with CANN's CPU simulator only.
// The device objects, argument handling and output permutation are unchanged.
// Event hooks are deliberately inert. Nothing in this test measures latency.
#include <dlfcn.h>
#include <cstring>
#include "experiment/runtime/runtime/rt.h"
#define main unused_batch_entry
#include "../main.cpp"
#undef main

namespace {
rtStream_t modelStream=nullptr;
char token;
bool ModelOnly() {
    Dl_info d{};
    for(const auto* f:{(void*)rtSetDevice,(void*)rtStreamCreate,(void*)rtMalloc,
                      (void*)rtStreamSynchronize,(void*)rtDeviceReset}) {
        if(!dladdr(f,&d) || !std::strstr(d.dli_fname,"libruntime_camodel.so")) return false;
    }
    auto loaded=[](const char* lib) { return dlopen(lib,RTLD_LAZY|RTLD_NOLOAD)!=nullptr; };
    return loaded("libruntime_camodel.so") && loaded("libnpu_drv_camodel.so") &&
           !loaded("libruntime.so") && !loaded("libascendcl.so");
}
}

extern "C" {
aclError aclInit(const char*) { return 0; }
aclError aclFinalize() { return 0; }
aclError aclrtSetDevice(int32_t id) { return id==0?0:ACL_ERROR_INVALID_PARAM; }
aclError aclrtResetDevice(int32_t id) { return id==0?0:ACL_ERROR_INVALID_PARAM; }
aclError aclrtCreateContext(aclrtContext* p,int32_t id) {
    *p=&token;
    return id==0?0:ACL_ERROR_INVALID_PARAM;
}
aclError aclrtDestroyContext(aclrtContext) { return 0; }
aclError aclrtCreateStream(aclrtStream* p) {
    *p=modelStream;
    return *p?0:ACL_ERROR_INVALID_PARAM;
}
aclError aclrtDestroyStream(aclrtStream) { return 0; }
aclError aclrtSynchronizeStream(aclrtStream s) { return rtStreamSynchronize(s); }
aclError aclrtGetDeviceInfo(uint32_t id,aclrtDevAttr attr,int64_t* v) {
    *v=attr==ACL_DEV_ATTR_AICORE_CORE_NUM?20:attr==ACL_DEV_ATTR_VECTOR_CORE_NUM?40:0;
    return id==0 && *v?0:ACL_ERROR_INVALID_PARAM;
}
aclError aclrtCreateEvent(aclrtEvent* p) { *p=&token; return 0; }
aclError aclrtRecordEvent(aclrtEvent,aclrtStream) { return 0; }
aclError aclrtDestroyEvent(aclrtEvent) { return 0; }
aclError aclrtEventElapsedTime(float* ms,aclrtEvent,aclrtEvent) { *ms=0; return 0; }
aclError aclrtMalloc(void** p,size_t n,aclrtMemMallocPolicy) {
    return rtMalloc(p,n,RT_MEMORY_HBM,0);
}
aclError aclrtFree(void* p) { return rtFree(p); }
aclError aclrtMemset(void* p,size_t n,int32_t a,size_t count) {
    return rtMemset(p,n,a,count);
}
aclError aclrtMemcpy(void* d,size_t n,const void* src,size_t count,aclrtMemcpyKind k) {
    if(k==ACL_MEMCPY_DEVICE_TO_HOST) return rtMemcpy(d,n,src,count,RT_MEMCPY_DEVICE_TO_HOST);
    if(k==ACL_MEMCPY_HOST_TO_DEVICE) return rtMemcpy(d,n,src,count,RT_MEMCPY_HOST_TO_DEVICE);
    return ACL_ERROR_INVALID_PARAM;
}
}

int main(int argc,char** argv) {
    if(!ModelOnly()) return 81;
    const Config c=Parse(argc,argv);
    if(c.rows!=c.cols || (c.rows!=8 && c.rows!=16 && c.rows!=24 && c.rows!=32) ||
       c.device!=0 || c.batch<1 || c.batch>640 || c.input!="." || c.output!="." ||
       !c.q || !c.sort || c.repeat!=1 || c.planOnly) return 2;
    std::cout<<"CAModel only. Timing disabled."<<std::endl;
    Check(rtSetSocVersion("Ascend910B3"),"sim soc");
    Check(rtSetDevice(0),"sim device");
    Check(rtStreamCreate(&modelStream,0),"sim stream");
    int code=0;
    try { Run(c); }
    catch(const std::exception& e) { std::cerr<<e.what()<<std::endl; code=3; }
    Check(rtStreamDestroy(modelStream),"free stream");
    Check(rtDeviceReset(0),"reset model");
    return code;
}
