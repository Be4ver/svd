#pragma once
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>
#include "mp_projection.hpp"

// Compare AV with the original layer-by-layer accumulation. Test either
// a single block Toeplitz product or a single final Horner reduction.
inline void ProbePackedRight(aclrtStream stream,int m,int n,bool cancel,bool stacked=false,bool columns=false) {
    using namespace toms25;
    if(m<1 || m>8192 || n<1 || n>8192 || (!stacked && !projection_contract::PackedRightSupported(n)))
        throw std::runtime_error("unsupported right projection case");
    std::mt19937 rng(4171+m+n);
    std::uniform_real_distribution<float> uniform(-.88f,.88f);
    std::vector<float> a(m*n),at(m*n),basis(n*n),expected(m*n),actual(m*n);
    for (int i=0;i<m;++i) for(int j=0;j<n;++j) {
        const int k=i*n+j;
        a[k]=cancel && j%2?std::nextafter(-a[k-1],1.f):uniform(rng);
        at[j*m+i]=a[k];
    }
    for (int i=0;i<n;++i) for(int j=0;j<n;++j) {
        const int k=i*n+j;
        basis[k]=cancel && i%2?basis[k-n]:uniform(rng)/std::sqrt(static_cast<float>(n));
    }
    Buffer x(m*n*4),xt(m*n*4),v(n*n*4),out(m*n*4);
    x.Upload(a.data()); xt.Upload(at.data()); v.Upload(basis.data());
    triangular::RefreshProjection layers(v.ptr,xt.ptr,out.ptr,n,n,m);
    triangular::RefreshProjection candidate(v.ptr,stacked?xt.ptr:x.ptr,out.ptr,n,n,m,!stacked,stacked,false,columns);
    Buffer workspace(std::max(layers.Workspace(),candidate.Workspace()));
    auto run=[&](triangular::RefreshProjection& projection,std::vector<float>& holder) {
        toms25::Check(aclrtMemset(out.ptr,out.bytes,0xff,out.bytes),"output sentinel");
        Event start,finish;
        start.Record(stream);
        projection.Run(stream,workspace.ptr);
        finish.Record(stream);
        toms25::Check(aclrtSynchronizeStream(stream),"right projection probe");
        projection.CheckCompletion();
        out.Download(holder.data());
        return finish.Since(start);
    };
    const auto t0=run(layers,expected);
    const auto t1=run(candidate,actual);
    if(columns) {
        // This is a host-side comparison after the measured interval.
        std::vector<float> rowMajor(m*n);
        for(int i=0;i<m;++i) for(int j=0;j<n;++j) rowMajor[i*n+j]=actual[j*m+i];
        actual.swap(rowMajor);
    }
    if (std::memcmp(expected.data(),actual.data(),out.bytes)!=0)
        throw std::runtime_error("right projection not bitwise equal");
    double delta=0,norm=0;
    for(int i=0;i<m;++i) for(int j=0;j<n;++j) {
        double exact=0;
        for(int k=0;k<n;++k) exact+=double(a[i*n+k])*basis[k*n+j];
        const double error=actual[i*n+j]-exact;
        norm+=exact*exact;
        delta+=error*error;
    }
    const double rel=std::sqrt(delta/norm);
    if (!std::isfinite(rel) || rel>(cancel?2e-4:3e-7))
        throw std::runtime_error("inaccurate right product");
    std::cout<<(columns?"packed-columns,":stacked?"stacked,":"right,")<<m<<","<<n<<","<<cancel<<","<<rel<<","<<t0<<","<<t1
             <<",bitwise_equal"<<std::endl;
}
