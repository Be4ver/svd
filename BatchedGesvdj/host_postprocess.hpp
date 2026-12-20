#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace batched_gesvdj {

struct HostSvdRows {
    std::vector<float> sigma;
    std::vector<float> vt;
    std::vector<int32_t> qOrder;
};

// Device output is matrix-major and unsorted: one norm and normalized B row
// for each Jacobi row. Compact to the public rank on host. When sorting is
// disabled, tall matrices still need rank-row selection; selected rows retain
// their original Jacobi row order instead of being value-sorted.
inline HostSvdRows PostprocessSvdRows(const std::vector<float>& rawSigma,
    const std::vector<float>& rawVt, int rows, int cols, int batch, bool sort,
    bool valuesOnly=false)
{
    if(rows<1 || cols<1 || batch<1)
        throw std::invalid_argument("rows, cols, and batch must be positive");
    const size_t expectedSigma=static_cast<size_t>(batch)*rows;
    const size_t expectedVt=valuesOnly?0:expectedSigma*cols;
    if(rawSigma.size()!=expectedSigma || rawVt.size()!=expectedVt)
        throw std::invalid_argument("raw sigma/Vt size does not match [batch,rows,(cols)]");
    if(!std::all_of(rawSigma.begin(),rawSigma.end(),[](float x){return std::isfinite(x);}) ||
       !std::all_of(rawVt.begin(),rawVt.end(),[](float x){return std::isfinite(x);}))
        throw std::invalid_argument("raw sigma/Vt contains nonfinite values");

    const int rank=std::min(rows,cols);
    HostSvdRows result;
    result.sigma.resize(static_cast<size_t>(batch)*rank);
    if(!valuesOnly) {
        result.vt.resize(static_cast<size_t>(batch)*rank*cols);
        result.qOrder.resize(static_cast<size_t>(batch)*rank);
    }
    std::vector<int> selected(rows);
    for(int m=0;m<batch;++m) {
        std::iota(selected.begin(),selected.end(),0);
        const auto greater=[&](int a,int b) {
            const float va=rawSigma[static_cast<size_t>(m)*rows+a];
            const float vb=rawSigma[static_cast<size_t>(m)*rows+b];
            return va>vb || (va==vb && a<b);
        };
        if(sort) {
            std::stable_sort(selected.begin(),selected.end(),greater);
        } else if(rank<rows) {
            std::nth_element(selected.begin(),selected.begin()+rank,selected.end(),greater);
            std::sort(selected.begin(),selected.begin()+rank);
        }
        for(int k=0;k<rank;++k) {
            const int source=selected[k];
            const size_t out=static_cast<size_t>(m)*rank+k;
            const size_t in=static_cast<size_t>(m)*rows+source;
            result.sigma[out]=rawSigma[in];
            if(valuesOnly) continue;
            result.qOrder[out]=source;
            std::copy_n(rawVt.begin()+in*cols,cols,result.vt.begin()+out*cols);
        }
    }
    return result;
}

} // namespace batched_gesvdj
