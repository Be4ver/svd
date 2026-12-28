#pragma once
#include "mp_native_qr.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <limits>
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

inline void SaveOutputs(const std::string& dir,const toms25::Buffer& spectrum,
                        const toms25::Buffer* shortSide,const toms25::Buffer* longSide,
                        int m,int k,bool wide,std::ostream& metrics,
                        int count,float ms=0.f,double restore=1.) {
    auto sigma=DownloadFinite(dir+"/sigma.bin",spectrum,k);
    if(restore!=1.) {
        const double s=double(sigma[0])*restore;
        if(k!=1 || s>std::numeric_limits<float>::max())
            throw std::overflow_error("singular value exceeds FP32 range");
        sigma[0]=static_cast<float>(s);
    }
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
