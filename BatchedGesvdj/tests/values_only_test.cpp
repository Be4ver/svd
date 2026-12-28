#include "host_postprocess.hpp"
#include <cassert>
#include <limits>

using namespace batched_gesvdj;

static void CheckPanelReuse() {
    svd_batch::PanelTeam team;
    int visits[8]{};
    for (int count : {2,8,3,1,7,2,8}) {
        auto fail = [&](int id) {
            ++visits[id];
            if (id==count-1) throw std::runtime_error("panel test");
        };
        bool failed=false;
        try { team.Run(count,fail); }
        catch (const std::runtime_error&) { failed=true; }
        assert(failed && !svd_batch::PanelTeam::Active());
        auto check = [&](int id) {
            assert(visits[id]==1);
            svd_batch::ForPanels(17,3,1<<22,[&](int) { ++visits[id]; });
        };
        team.Run(count,check);
        for (int i=0;i<8;++i) {
            assert(visits[i]==(i<count?18:0));
            visits[i]=0;
        }
    }
}

static void CheckExtension() {
    // Four full-rank lanes, four with one weak member and a scalar tail.
    constexpr int batch=9;
    for (int m=2;m<=32;++m) for (int k=1;k<m;++k) {
        std::vector<float> u(batch*k*m),s(batch*k,1.f),q(batch*m*m);
        for(int b=0;b<batch;++b) {
            float* x=u.data()+b*k*m;
            for(int i=0;i<k;++i) x[i*m+i]=1.f;
            for(int j=0;j<m-1;++j) {
                const float a=.07f*(j+1+b), c=std::cos(a), t=std::sin(a);
                for(int i=0;i<k;++i) {
                    float* y=x+i*m+j;
                    const float p=y[0],r=y[1];
                    y[0]=p*c-r*t; y[1]=p*t+r*c;
                }
            }
        }
        s[5*k-1]=0.f;
        std::fill_n(u.data()+(5*k-1)*m,m,0.f);
        const auto original=u;
        ExtendBatch(u.data(),s.data(),batch,m,k,q.data());
        for(int b=0;b<batch;++b) {
            const float* z=q.data()+b*m*m;
            for(int i=0;i<k;++i) if(s[b*k+i]>0)
                for(int j=0;j<m;++j) assert(std::abs(z[i*m+j]-original[(b*k+i)*m+j])<1e-6f);
            for(int i=0;i<m;++i) for(int j=0;j<=i;++j) {
                double dot=0;
                for(int r=0;r<m;++r) dot+=double(z[i*m+r])*z[j*m+r];
                assert(std::abs(dot-double(i==j))<3e-6);
            }
        }
    }
}

int main() {
    CheckPanelReuse();
    CheckExtension();
    for (int m=1;m<=32;++m) for (int n=1;n<=32;++n) {
        std::vector<float> a(3*m*n);
        std::iota(a.begin(),a.end(),0.f);
        auto b=a;
        TransposeBatch(b,m,n);
        for (int i=0;i<m;++i) for(int j=0;j<n;++j)
            assert(b[m*n+j*m+i]==a[m*n+i*n+j]);
        TransposeBatch(b,n,m);
        assert(a==b);
    }
    for (int m=2; m<=32; ++m) {
        float x[32]{}, q[1024]{};
        for(float a : {-1.f, 0.f, 1.f}) {
            x[0] = a; x[m-1] = .75f;
            for(float sigma : {0.f, 1.f}) {
                ExtendColumn(x, sigma, m, q);
                for(int i=0;i<m;++i) for(int j=0;j<m;++j) {
                    double dot=0;
                    for(int k=0;k<m;++k) dot+=double(q[i*m+k])*q[j*m+k];
                    assert(std::abs(dot-double(i==j))<1e-6);
                }
            }
            x[m-1] = 0.f;
        }
    }
    for (bool sorted : {false, true}) {
        // Weak nonzero rows may follow a zero or be nearly parallel to
        // a strong row. Keep their values while restoring a full basis.
        const auto weak = PostprocessSvdRows({0,1e-14f,1,1e-12f},
            {0,0,0,0, 1,0,0,0, 1,0,0,0, .8f,.6f,0,0},4,4,1,sorted);
        for (int i=0;i<4;++i) for (int j=0;j<4;++j) {
            double dot=0;
            for (int x=0;x<4;++x) dot+=weak.vt[4*i+x]*weak.vt[4*j+x];
            assert(std::abs(dot-double(i==j))<1e-6);
        }
        assert(weak.sigma[sorted?1:3]==1e-12f && weak.sigma[sorted?2:1]==1e-14f);
        assert(weak.vt[4*(sorted?1:3)+1]==1.0f);
        auto out=PostprocessSvdRows({0,2,0,0,0,0}, {0,0,0, .6f,.8f,0, 0,0,0,
                                                   0,0,0, 0,0,0, 0,0,0},3,3,2,sorted);
        for(int batch=0;batch<2;++batch) {
            const float* v=out.vt.data()+batch*9;
            for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
                float dot=0;
                for(int col=0;col<3;++col) dot+=v[3*i+col]*v[3*j+col];
                assert(std::abs(dot-float(i==j))<1e-6f);
            }
        }
        const int r=sorted?0:1;
        assert(out.qOrder[r]==1 && out.sigma[r]==2);
        assert(out.vt[r*3]==.6f && out.vt[r*3+1]==.8f);
    }
    for (int m : {1, 3, 8, 16, 24, 32}) {
        for (int n : {1, 3, 8, 16, 24, 32}) {
            constexpr int batch = 5;
            std::vector<float> s(batch*m), v(batch*m*n);
            for (size_t i=0; i<s.size(); ++i) s[i]=float((i*7)%13);
            // Supply valid normalized device rows, including the case
            // where a zero precedes a positive row in unsorted output.
            for (int b=0;b<batch;++b) {
                int live=0;
                for (int r=0;r<m;++r) {
                    const int row=b*m+r;
                    if (live==n) s[row]=0;
                    if (s[row]>0) v[row*n+live++]=1;
                }
            }
            for (bool ordered : {false,true}) {
                const auto ref=PostprocessSvdRows(s,v,m,n,batch,ordered);
                const auto a=PostprocessSvdRows(s,{},m,n,batch,ordered,true);
                assert(a.sigma==ref.sigma && a.sigma.size()==size_t(batch)*std::min(m,n));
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
