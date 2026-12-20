#include "host_postprocess.hpp"
#include <cassert>
#include <limits>

using namespace batched_gesvdj;

int main() {
    for (int m : {1, 3, 8, 16, 24, 32}) {
        for (int n : {1, 3, 8, 16, 24, 32}) {
            constexpr int batch = 5;
            std::vector<float> s(batch*m), v(batch*m*n);
            for (size_t i=0; i<s.size(); ++i) s[i]=float((i*7)%13);
            std::iota(v.begin(),v.end(),0.0f);
            for (bool ordered : {false,true}) {
                const auto ref=PostprocessSvdRows(s,v,m,n,batch,ordered);
                const auto a=PostprocessSvdRows(s,{},m,n,batch,ordered,true);
                assert(a.sigma==ref.sigma && a.sigma.size()==batch*std::min(m,n));
                assert(a.vt.empty() && a.qOrder.empty());
                assert(ref.vt.size()==a.sigma.size()*n && ref.qOrder.size()==a.sigma.size());
            }
        }
    }
    const std::vector<float> s={0,1}, v={1,2,3,4};
    for (int i=0; i<3; ++i) {
        bool failed=false;
        try {
            if (i==0) PostprocessSvdRows(s,{},2,2,1,true);
            if (i==1) PostprocessSvdRows(s,v,2,2,1,true,true);
            if (i==2) PostprocessSvdRows({std::numeric_limits<float>::infinity()},{},1,1,1,false,true);
        } catch (const std::invalid_argument&) { failed=true; }
        assert(failed);
    }
}
