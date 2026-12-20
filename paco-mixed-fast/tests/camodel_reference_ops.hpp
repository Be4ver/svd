#pragma once
// Only included in the isolated CANN simulator probe. Exercise the real host
// graph + Ascend C kernels with reference CPU implementations of the three
// ACLNN operations that the standalone model runtime does not provide.
// No timing support: every event interval is zero and the Python checker
// discards the synthetic metrics. Never link these definitions into the CLI.
#ifndef SVD_CAMODEL_GRAPH
#error "Reference operators are simulator-only"
#endif
#include <cmath>
#include <memory>

struct aclTensor {
    int64_t rows,cols,step0,step1,capacity;
    aclDataType type;
    void* data;
    void Transpose() { std::swap(rows,cols); std::swap(step0,step1); }
    int64_t At(int i,int j) const { return i*step0+j*step1; }
    template<class T> std::vector<T> Load() const {
        std::vector<T> x(capacity);
        Check(rtMemcpy(x.data(),capacity*sizeof(T),data,capacity*sizeof(T),
                       RT_MEMCPY_DEVICE_TO_HOST),"reference download");
        return x;
    }
    template<class T> void Store(std::vector<T>& x) const {
        if (step0!=cols || step1!=1 || rows*cols!=static_cast<int64_t>(x.size()))
            throw std::runtime_error("non-contiguous simulator output");
        Check(rtMemcpy(data,x.size()*sizeof(T),x.data(),x.size()*sizeof(T),
                       RT_MEMCPY_HOST_TO_DEVICE),"reference upload");
    }
};
struct aclIntArray {};
struct aclOpExecutor {
    aclTensor a,b,out;
    template<class T,class Acc> void Product() const {
        if (a.cols!=b.rows || a.rows!=out.rows || b.cols!=out.cols ||
            a.data==out.data || b.data==out.data)
            throw std::runtime_error("invalid reference GEMM dimensions or alias");
        const auto x=a.Load<T>(),y=b.Load<T>();
        std::vector<Acc> z(out.rows*out.cols);
        for(int i=0;i<a.rows;++i) for(int j=0;j<b.cols;++j) {
            Acc sum=0;
            for(int k=0;k<a.cols;++k)
                sum+=static_cast<Acc>(x[a.At(i,k)])*y[b.At(k,j)];
            z[i*out.cols+j]=sum;
        }
        out.Store(z);
    }
};

namespace graph_reference {
inline rtStream_t stream=nullptr;
inline char marker;
inline void Sync() { Check(rtStreamSynchronize(stream),"reference stream sync"); }
} // namespace graph_reference
extern "C" {
aclError aclInit(const char*) { return 0; }
aclError aclFinalize() { return 0; }
aclError aclrtSetDevice(int32_t id) { return id==1?0:ACL_ERROR_INVALID_PARAM; }
aclError aclrtResetDevice(int32_t id) { return id==1?0:ACL_ERROR_INVALID_PARAM; }
aclError aclrtCreateContext(aclrtContext* p,int32_t id) {
    *p=&graph_reference::marker;
    return id==1?0:ACL_ERROR_INVALID_PARAM;
}
aclError aclrtDestroyContext(aclrtContext) { return 0; }
aclError aclrtCreateStream(aclrtStream* p) { *p=graph_reference::stream; return *p?0:ACL_ERROR_INVALID_PARAM; }
aclError aclrtDestroyStream(aclrtStream) { return 0; }
aclError aclrtSynchronizeStream(aclrtStream s) { return rtStreamSynchronize(s); }
aclError aclrtGetDeviceInfo(uint32_t id,aclrtDevAttr attr,int64_t* v) {
    *v=attr==ACL_DEV_ATTR_AICORE_CORE_NUM?20:attr==ACL_DEV_ATTR_VECTOR_CORE_NUM?40:0;
    return id==1 && *v?0:ACL_ERROR_INVALID_PARAM;
}
aclError aclrtCreateEvent(aclrtEvent* p) { *p=&graph_reference::marker; return 0; }
aclError aclrtRecordEvent(aclrtEvent,aclrtStream) { return 0; }
aclError aclrtDestroyEvent(aclrtEvent) { return 0; }
aclError aclrtEventElapsedTime(float* ms,aclrtEvent,aclrtEvent) { *ms=0; return 0; }

aclTensor* aclCreateTensor(const int64_t* dim,uint64_t d,aclDataType t,const int64_t* step,
                           int64_t offset,aclFormat fmt,const int64_t* storage,uint64_t ds,void* data) {
    if (!data || offset || d!=ds || !d || d>2 || fmt!=ACL_FORMAT_ND) return nullptr;
    if (d==1 && dim[0]==1 && storage[0]==1) return new aclTensor{1,1,1,1,1,t,data};
    if (!step || d!=2 || dim[0]<1 || dim[1]<1 || step[0]<1 || step[1]<1 ||
        (dim[0]-1)*step[0]+(dim[1]-1)*step[1]>=storage[0]*storage[1]) return nullptr;
    return new aclTensor{dim[0],dim[1],step[0],step[1],storage[0]*storage[1],t,data};
}
aclnnStatus aclDestroyTensor(const aclTensor* t) { delete t; return 0; }
aclIntArray* aclCreateIntArray(const int64_t* a,uint64_t n) {
    return n==2 && a[0]==1 && !a[1]?new aclIntArray{}:nullptr;
}
aclnnStatus aclDestroyIntArray(const aclIntArray* t) { delete t; return 0; }
aclnnStatus aclnnMmGetWorkspaceSize(const aclTensor* a,const aclTensor* b,aclTensor* c,int8_t math,
                                     uint64_t* bytes,aclOpExecutor** e) {
    if (math || a->type!=ACL_FLOAT || b->type!=ACL_FLOAT || c->type!=ACL_FLOAT) return 1;
    *bytes=0; *e=new aclOpExecutor{*a,*b,*c}; return 0;
}
aclnnStatus aclnnMm(void*,uint64_t,aclOpExecutor* e,aclrtStream) {
    std::unique_ptr<aclOpExecutor> once(e);
    graph_reference::Sync();
    e->Product<float,float>();
    return 0;
}
aclnnStatus aclnnQuantMatmulV3GetWorkspaceSize(const aclTensor* a,const aclTensor* b,
        const aclTensor* scale,const aclTensor* offset,const aclTensor* bias,bool ta,bool tb,
        const aclTensor* c,uint64_t* bytes,aclOpExecutor** e) {
    if (a->type!=ACL_INT8 || b->type!=ACL_INT8 || c->type!=ACL_INT32 || !scale ||
        scale->type!=ACL_FLOAT || scale->capacity!=1 || offset || bias || scale->Load<float>()[0]!=1) return 1;
    *bytes=0; *e=new aclOpExecutor{*a,*b,*c};
    if (ta) (*e)->a.Transpose();
    if (tb) (*e)->b.Transpose();
    return 0;
}
aclnnStatus aclnnQuantMatmulV3(void*,uint64_t,aclOpExecutor* e,aclrtStream) {
    std::unique_ptr<aclOpExecutor> once(e);
    graph_reference::Sync();
    e->Product<int8_t,int32_t>();
    return 0;
}
aclnnStatus aclnnPermuteGetWorkspaceSize(const aclTensor* a,const aclIntArray* axes,aclTensor* c,
                                        uint64_t* bytes,aclOpExecutor** e) {
    if (!axes || a->type!=ACL_FLOAT || c->type!=ACL_FLOAT || a->data==c->data ||
        a->rows!=c->cols || a->cols!=c->rows) return 1;
    *bytes=0; *e=new aclOpExecutor{*a,*a,*c}; return 0;
}
aclnnStatus aclnnPermute(void*,uint64_t,aclOpExecutor* e,aclrtStream) {
    std::unique_ptr<aclOpExecutor> once(e);
    graph_reference::Sync();
    auto in=e->a.Load<float>();
    std::vector<float> out(e->out.rows*e->out.cols);
    for(int i=0;i<e->out.rows;++i) for(int j=0;j<e->out.cols;++j)
        out[i*e->out.cols+j]=in[e->a.At(j,i)];
    e->out.Store(out);
    return 0;
}
} // extern "C"
