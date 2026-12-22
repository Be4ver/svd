#pragma once
#include "mp_native_qr.hpp"
#include "jacobi_floor.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <ostream>

namespace triangular {

// Crop before completing the basis. In a padded solve the physical null
// space also contains the artificial coordinates K..63.
inline std::vector<float> DownloadFinite(const std::string& path, const toms25::Buffer& data,
                                         int rows, int cols, int stride) {
    std::vector<float> values(data.bytes / sizeof(float));
    if(cols<1 || stride<cols || size_t(rows)*stride>values.size())
        throw std::logic_error("invalid SVD output extent");
    data.Download(values.data());
    if(!std::all_of(values.begin(),values.end(),[](float x){ return std::isfinite(x); }))
        throw std::runtime_error("nonfinite values in " + path);
    if(cols<stride)
        for(int i=1;i<rows;++i)
            std::copy_n(values.data()+size_t(i)*stride,cols,values.data()+size_t(i)*cols);
    values.resize(size_t(rows)*cols);
    return values;
}

// Row Jacobi accumulates the long side as orthogonal transformations.
// The short side instead comes from normalizing rows. Complete its sorted
// columns using full Householder Q, including the columns for zero pivots.
// Keep the leading vectors bit-for-bit and align the signs of positive
// tail directions. This is an orthogonalization trigger, not rank truncation.
inline int CompleteShortBasis(std::vector<float>& vectors,const std::vector<float>& sigma,
                              const toms25::Buffer& source,int stride,bool wide,aclrtStream stream) {
    const int k=int(sigma.size());
    // The largest scaled entry is at least 1/2. Cover every row whose
    // squared norm can hit the floor in the Jacobi stopping test.
    const double bound=2.0*std::sqrt(double(blocked_jacobi::kMinGramDiagonal))*sigma.front();
    if(sigma.back()>bound) return 0;
    int first=0;
    while(first<k && sigma[first]>bound) ++first;

    // Q.bin stores columns of U, Vt.bin stores rows of V^T.
    auto at=[k,wide](int i,int j)->size_t { return wide?size_t(j)*k+i:size_t(i)*k+j; };
    // The last solve is complete and the short side is downloaded. Reuse
    // the short-side device slot as destructive QR input. Only repack for
    // padding or for a zero norm with a nonzero row (FP32 underflow).
    bool repack=(k!=stride);
    for(int i=k-1;i>=first && sigma[i]==0.f;--i)
        for(int j=0;j<k;++j) {
            float& x=vectors[at(i,j)];
            if(x!=0.f) { x=0.f; repack=true; }
        }
    const size_t bytes=vectors.size()*sizeof(float);
    toms25::Buffer input(bytes,&source),output(bytes);
    const bool inputT=!wide && TransposedBasis(QForm::Full);
    std::vector<float> q(vectors.size());
    if(!wide && !inputT) {
        for(int i=0;i<k;++i)
            for(int j=0;j<k;++j) q[size_t(j)*k+i]=vectors[at(i,j)];
        input.Upload(q.data());
    } else if(repack) input.Upload(vectors.data());
    NativeHouseholderQr qr(input.ptr,output.ptr,nullptr,k,k,k,1,nullptr,false,QForm::Full,inputT);
    qr.Prepare();
    qr.Run(stream);
    toms25::Check(aclrtSynchronizeStream(stream),"null-space basis QR");
    qr.CheckCompletion();
    output.Download(q.data());
    for(int i=first;i<k;++i) {
        double dot=0;
        for(int j=0;j<k;++j) dot+=double(vectors[at(i,j)])*q[size_t(j)*k+i];
        if(!std::isfinite(dot)) throw std::runtime_error("nonfinite null-space basis");
        const float sign=dot<0?-1.f:1.f;
        for(int j=0;j<k;++j) vectors[at(i,j)]=sign*q[size_t(j)*k+i];
    }
    return k-first;
}

inline void SaveOutputs(const std::string& dir,const toms25::Buffer& spectrum,
                        const toms25::Buffer* shortSide,const toms25::Buffer* longSide,
                        int m,int k,int n,bool wide,aclrtStream stream,std::ostream& metrics) {
    const auto sigma=DownloadFinite(dir+"/sigma.bin",spectrum,1,k,n);
    Write(dir+"/sigma.bin",sigma);
    const auto shortPath=dir+(wide?"/Q.bin":"/Vt.bin");
    const auto longPath=dir+(wide?"/Vt.bin":"/Q.bin");
    int count=0;
    double ms=0;
    if(shortSide) {
        auto vectors=DownloadFinite(shortPath,*shortSide,k,k,n);
        const auto start=std::chrono::steady_clock::now();
        count=CompleteShortBasis(vectors,sigma,*shortSide,n,wide,stream);
        if(count) ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        Write(shortPath,vectors);
    } else std::filesystem::remove(shortPath);
    if(longSide) Write(longPath,DownloadFinite(longPath,*longSide,wide?k:m,wide?m:k,wide?m:n));
    else std::filesystem::remove(longPath);
    if(longSide || shortSide) {
        std::vector<int32_t> order(k);
        std::iota(order.begin(),order.end(),0);
        Write(dir+"/Q_order.bin",order);
    } else std::filesystem::remove(dir+"/Q_order.bin");
    metrics<<",\"basis_completion_vectors\":"<<count<<",\"basis_completion_ms\":"<<ms;
}

} // namespace triangular
