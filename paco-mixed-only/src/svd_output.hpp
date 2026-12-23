#pragma once
#include "mp_native_qr.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <ostream>

namespace triangular {

// Every device producer writes the compact logical shape. The backing
// allocations can be larger because they alias prior workspaces.
inline std::vector<float> DownloadFinite(const std::string& path, const toms25::Buffer& data,
                                         size_t count) {
    const size_t bytes=count*sizeof(float);
    if(!count || bytes>data.bytes) throw std::logic_error("invalid SVD output extent");
    std::vector<float> values(count);
    toms25::Check(aclrtMemcpy(values.data(),bytes,data.ptr,bytes,ACL_MEMCPY_DEVICE_TO_HOST),
                  "download SVD output");
    if(!std::all_of(values.begin(),values.end(),[](float x){ return std::isfinite(x); }))
        throw std::runtime_error("nonfinite values in " + path);
    return values;
}

// After the final solve A is dead. Use it for the cropped, transposed
// Householder input. Preserve the original short side until sign alignment.
inline float CompleteShortBasis(const toms25::Buffer& vectors,const toms25::Buffer& sigma,
                                const toms25::Buffer& scratch,int k,bool wide,
                                int first,aclrtStream stream) {
    const size_t bytes=size_t(k)*k*4;
    toms25::Buffer input(bytes,&scratch),output(bytes);
    NativeHouseholderQr qr(input.ptr,output.ptr,nullptr,k,k,k,1,nullptr,false,QForm::Full,true);
    qr.Prepare();
    toms25::Event begin,end;
    const auto rows=[&](int mode,void* basis) {
        toms25::Check(LaunchMpVlow(stream,mode,k,k,wide,first,1.f,nullptr,nullptr,nullptr,
                      nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,vectors.ptr,basis,sigma.ptr),
                      "null-space vectors");
    };
    begin.Record(stream);
    rows(16,input.ptr);
    qr.Run(stream);
    rows(17,output.ptr);
    end.Record(stream);
    toms25::Check(aclrtSynchronizeStream(stream),"null-space basis QR");
    qr.CheckCompletion();
    return end.Since(begin);
}

inline void SaveOutputs(const std::string& dir,const toms25::Buffer& spectrum,
                        const toms25::Buffer* shortSide,const toms25::Buffer* longSide,
                        int m,int k,bool wide,std::ostream& metrics,
                        int count,float ms=0.f) {
    const auto sigma=DownloadFinite(dir+"/sigma.bin",spectrum,k);
    Write(dir+"/sigma.bin",sigma);
    const auto shortPath=dir+(wide?"/Q.bin":"/Vt.bin");
    const auto longPath=dir+(wide?"/Vt.bin":"/Q.bin");
    if(shortSide) Write(shortPath,DownloadFinite(shortPath,*shortSide,size_t(k)*k));
    else std::filesystem::remove(shortPath);
    if(longSide) Write(longPath,DownloadFinite(longPath,*longSide,size_t(m)*k));
    else std::filesystem::remove(longPath);
    if(longSide || shortSide) {
        std::vector<int32_t> order(k);
        std::iota(order.begin(),order.end(),0);
        Write(dir+"/Q_order.bin",order);
    } else std::filesystem::remove(dir+"/Q_order.bin");
    metrics<<",\"basis_completion_vectors\":"<<count<<",\"basis_completion_ms\":"<<ms;
}

} // namespace triangular
