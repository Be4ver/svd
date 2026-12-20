#pragma once
#include <acl/acl.h>
#include <aclnnop/aclnn_mm.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace toms25 {
inline void Check(int rc, const char* call) {
    if (rc) throw std::runtime_error(std::string(call)+": "+std::to_string(rc));
}
struct Buffer {
private:
    std::shared_ptr<void> allocation;
public:
    void* ptr=nullptr; size_t bytes;
    // Only pass reuse for non-overlapping lifetimes on the same ACL stream.
    // Every view has its own logical extent, including disabled (null) outputs.
    explicit Buffer(size_t n, const Buffer* reuse=nullptr, size_t offset=0):bytes(n) {
        // Explicit slices are never silently reallocated. A nested view
        // is relative to its parent's pointer, not the allocation origin.
        if(offset && (!reuse || offset%64 || offset>reuse->bytes || n>reuse->bytes-offset))
            throw std::logic_error("invalid stage buffer slice");
        if(!n) return;
        if(reuse && reuse->bytes>=n) {
            allocation=reuse->allocation;
            ptr=static_cast<unsigned char*>(reuse->ptr)+offset;
        } else {
            Check(aclrtMalloc(&ptr,n,ACL_MEM_MALLOC_HUGE_FIRST),"malloc");
            allocation.reset(ptr,[](void* p){ aclrtFree(p); });
        }
    }
    Buffer(const Buffer&)=delete;
    void Upload(const void* p) { Check(aclrtMemcpy(ptr,bytes,p,bytes,ACL_MEMCPY_HOST_TO_DEVICE),"upload"); }
    void Download(void* p) const { Check(aclrtMemcpy(p,bytes,ptr,bytes,ACL_MEMCPY_DEVICE_TO_HOST),"download"); }
};
struct Tensor {
    aclTensor* p=nullptr;
    Tensor(void* data,int rows,int cols,bool transpose=false,int leadingDim=0,
           aclDataType dataType=ACL_FLOAT) {
        const int ld=leadingDim?leadingDim:cols;
        int64_t storage[2]={rows,ld};
        int64_t shape[2]={transpose?cols:rows,transpose?rows:cols};
        int64_t stride[2]={transpose?1:ld,transpose?ld:1};
        p=aclCreateTensor(shape,2,dataType,stride,0,ACL_FORMAT_ND,storage,2,data);
        if(!p) throw std::runtime_error("aclCreateTensor failed");
    }
    ~Tensor() { if(p) aclDestroyTensor(p); }
};
// Plan every GEMM before enqueuing the device pipeline. Executors are single-use.
// Payloads remain on device; the stream orders every producer/consumer handoff.
class Mm {
    Tensor a,b,c;
    uint64_t bytes=0;
    aclOpExecutor* executor=nullptr;
    void* workspace=nullptr;
public:
    Mm(void* left,void* right,void* out,int m,int n,int k,bool transposeLeft=false,
       bool probeDownPrecision=false,bool sharedWorkspace=false,int rightLeadingDim=0,
       bool transposeRight=false,int leftLeadingDim=0):
        a(left,transposeLeft?k:m,transposeLeft?m:k,transposeLeft,leftLeadingDim),
        b(right,transposeRight?n:k,transposeRight?k:n,transposeRight,rightLeadingDim), c(out,m,n) {
        if(probeDownPrecision) {
            // Deliberately unsafe comparison, ONLY used by the independent probe.
            Check(aclnnMmGetWorkspaceSize(a.p,b.p,c.p,1,&bytes,&executor),"probe Mm workspace HF32");
        } else {
            Check(aclnnMmGetWorkspaceSize(a.p,b.p,c.p,0,&bytes,&executor),"Mm workspace KEEP_DTYPE");
        }
        if(bytes && !sharedWorkspace) Check(aclrtMalloc(&workspace,bytes,ACL_MEM_MALLOC_HUGE_FIRST),"Mm workspace malloc");
    }
    ~Mm() { if(workspace) aclrtFree(workspace); }
    size_t WorkspaceBytes() const { return bytes; }
    void Run(aclrtStream stream,void* shared=nullptr) { Check(aclnnMm(shared?shared:workspace,bytes,executor,stream),"aclnnMm"); }
};
struct Event {
    aclrtEvent e=nullptr;
    Event() { Check(aclrtCreateEvent(&e),"create event"); }
    ~Event() { if(e) aclrtDestroyEvent(e); }
    void Record(aclrtStream s) { Check(aclrtRecordEvent(e,s),"record event"); }
    float Since(const Event& start) const {
        float ms=0; Check(aclrtEventElapsedTime(&ms,start.e,e),"event elapsed"); return ms;
    }
};
inline std::vector<float> Read(const std::string& path,size_t count) {
    std::ifstream f(path,std::ios::binary|std::ios::ate);
    if(!f || f.tellg()!=static_cast<std::streamoff>(count*4)) throw std::runtime_error("input size: "+path);
    std::vector<float> v(count); f.seekg(0); f.read(reinterpret_cast<char*>(v.data()),count*4);
    if(!f) throw std::runtime_error("read: "+path);
    return v;
}
inline void Save(const std::string& path,const Buffer& b) {
    std::vector<float> v(b.bytes/4); b.Download(v.data());
    std::ofstream f(path,std::ios::binary); f.write(reinterpret_cast<const char*>(v.data()),b.bytes);
    if(!f) throw std::runtime_error("write: "+path);
}
}
