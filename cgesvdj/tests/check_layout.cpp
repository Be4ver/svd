#include "../src/host_layout.hpp"
#include "../src/contract.hpp"
#include "../src/block_policy.hpp"
#include "../src/adaptive_plan.hpp"
#include "../../svd_pairs.hpp"
#include <cassert>
#include <iostream>
#include <limits>
#include <random>

using namespace cgesvdj::layout;

// The mailbox protocol increments both row epochs even on a padding job.
// Check those jobs separately from the pairs that actually rotate columns.
static void CheckSchedule(int nb) {
    std::vector<int> seen(nb * nb), rows(nb);
    for(int round=0; round<nb-1; ++round) {
        std::fill(rows.begin(),rows.end(),0);
        for(int j=0; j<nb/2; ++j) {
            int a=svd_pairs::AntiBlock(j,0,round,nb);
            int b=svd_pairs::AntiBlock(j,1,round,nb);
            const auto anti=svd_pairs::Large(j,round,nb,true);
            assert(anti.a==a && anti.b==b && !anti.padding);
            assert(a>=0 && a<nb && b>=0 && b<nb && a!=b);
            ++rows[a]; ++rows[b];
            ++seen[std::min(a,b)*nb+std::max(a,b)];
        }
        for(int count:rows) assert(count==1);
    }
    for(int a=0; a<nb; ++a)
        for(int b=a+1; b<nb; ++b) assert(seen[a*nb+b]==1);
    if((nb & (nb-1))==0) {
        std::fill(seen.begin(),seen.end(),0);
        for(int round=0;round<nb-1;++round) {
            std::fill(rows.begin(),rows.end(),0);
            for(int j=0;j<nb/2;++j) {
                const auto pair=svd_pairs::Large(j,round,nb,false);
                const int a=pair.a,b=pair.b;
                assert(a>=0 && a<nb && b>=0 && b<nb && !pair.padding);
                assert((a^b)==round+1);
                ++rows[a]; ++rows[b];
                ++seen[std::min(a,b)*nb+std::max(a,b)];
            }
            for(int count:rows) assert(count==1);
        }
        for(int a=0;a<nb;++a)
            for(int b=a+1;b<nb;++b) assert(seen[a*nb+b]==1);
    }
    for(int d=1; d<=nb/2; ++d) {
        std::fill_n(seen.begin(),nb,0);
        for(int phase=0; phase<2; ++phase) {
            std::fill(rows.begin(),rows.end(),0);
            for(int j=0; j<nb/2; ++j) {
                auto pair=svd_pairs::Compact(j,2*(d-1)+phase,nb);
                const auto mapped=svd_pairs::Large(j,nb+2*(d-1)+phase,nb,true);
                assert(mapped.a==pair.a && mapped.b==pair.b && mapped.padding==pair.padding);
                assert(pair.a>=0 && pair.a<nb && pair.b>=0 && pair.b<nb);
                ++rows[pair.a]; ++rows[pair.b];
                if(!pair.padding) {
                    assert(pair.b==pair.a+d);
                    ++seen[pair.a];
                }
            }
            for(int count:rows) assert(count==1);
        }
        for(int a=0; a<nb-d; ++a) assert(seen[a]==1);
    }
}

static void Check(int m, int n, int e, int extra=0) {
    const int h=std::max(m,n), k=std::min(m,n);
    const auto shape=cgesvdj::Physical(h,k,true);
    const int hp=shape.hp+extra, kp=shape.kp+extra;
    const size_t plane=size_t(hp)*kp;
    std::vector<Complex> a(size_t(m)*n), actual(a.size());
    std::vector<float> packed(plane*2,17.f);
    std::vector<double> squares(k);
    std::mt19937 rng(m+n);
    std::uniform_real_distribution<float> f(-1.f,1.f);
    float peak=0;
    for(auto& z:a) {
        z={std::ldexp(f(rng),e),std::ldexp(f(rng),e)};
        peak=std::max(peak,std::max(std::abs(z.real()),std::abs(z.imag())));
    }
    assert(CheckAndMax(a)==peak);
    int exponent=0;
    std::frexp(double(peak),&exponent);
    const double scale=std::ldexp(1.,exponent);
    Pack(a.data(),m,n,hp,kp,1./scale,packed.data(),squares.data());
    Unpack(packed.data(),plane,hp,m,n,m<n,actual.data());
    for(int j=0;j<kp;++j) {
        double sq=0;
        for(int r=0;r<hp;++r) {
            Complex x{};
            if(r<h && j<k) {
                const size_t i=m<n?size_t(j)*n+r:size_t(r)*n+j;
                x={float(a[i].real()/scale),float(a[i].imag()/scale)};
                assert(actual[i]==x);
                if(m<n) x=std::conj(x);
                sq+=double(x.real())*x.real()+double(x.imag())*x.imag();
            }
            const int off=j*hp+r;
            assert(Complex(packed[off],packed[plane+off])==x);
        }
        if(j<k) assert(std::abs(sq-squares[j])<=1e-12*std::max(1.,sq));
    }
    a.back()={0,std::numeric_limits<float>::infinity()};
    bool rejected=false;
    try { CheckAndMax(a); } catch(const std::runtime_error&) { rejected=true; }
    assert(rejected);
    a.back()={-std::numeric_limits<float>::quiet_NaN(),0};
    rejected=false;
    try { CheckAndMax(a); } catch(const std::runtime_error&) { rejected=true; }
    assert(rejected);
}

static void CheckShortRefresh() {
    constexpr int h=2048,k=64,plane=h*k;
    std::vector<float> a(2*plane);
    std::vector<double> norm(k,1.);
    // Give the sixteen sampled columns orthogonal support, then replace
    // one with an imaginary multiple of the first.
    for(int i=0;i<16;++i) a[(4*i+2)*h+128*i+64]=1.f;
    assert(!RefreshShort(a.data(),norm.data(),h,k,h,k));
    a[6*h+192]=0.f;
    a[plane+6*h+64]=1.f;
    assert(RefreshShort(a.data(),norm.data(),h,k,h,k));
    a[plane+6*h+64]=0.f;
    a[6*h+192]=1.f;
    norm[0]=0x1p-21;
    assert(RefreshShort(a.data(),norm.data(),h,k,h,k));
    std::fill(norm.begin(),norm.end(),0.);
    assert(!RefreshShort(a.data(),norm.data(),h,k,h,k));
}

int main() {
    using cgesvdj::QrCompletionCount;
    static_assert(!QrCompletionCount(0,512,8192) && !QrCompletionCount(512,512,8192));
    static_assert(!QrCompletionCount(4,256,256) && QrCompletionCount(5,256,256));
    static_assert(!QrCompletionCount(3,1024,1024) && QrCompletionCount(4,1024,1024));
    static_assert(!QrCompletionCount(2,2048,2048) && QrCompletionCount(3,2048,2048));
    static_assert(QrCompletionCount(1,512,8192) && QrCompletionCount(2,1024,4096));
    static_assert(!QrCompletionCount(4,8192,8192) && QrCompletionCount(5,8192,8192));
    namespace ad=cgesvdj::adaptive;
    static_assert(ad::Direct(ad::Orthogonal,512,120,0.f));
    static_assert(ad::Direct(ad::Graded,1024,6,1024.f));
    static_assert(!ad::Direct(ad::Graded,1024,3,1024.f));
    static_assert(!ad::Direct(ad::Graded,1024,120,0.975f*1024));
    static_assert(!ad::Direct(ad::General,1024,120,1.f));
    CheckShortRefresh();
    for(int h=1;h<=8192;++h) for(int k=1;k<=h;++k) {
        auto a=cgesvdj::Physical(h,k,true), b=cgesvdj::Physical(h,k,false);
        assert(k<=a.kp && a.kp<=a.hp && h<=a.hp && a.hp<=8192);
        assert(a.kp%64==0 && a.hp%64==0);
        assert(!a.paddedProduct || (a.kp%128==0 && a.hp%128==0));
        assert(a.kp-k<=640 && a.hp-h<=640);
        assert(!a.Overlap() || a.Compact() || a.kp==4096 || a.kp==8192);
        assert(b.kp==(k+63)/64*64 && b.hp==(h+63)/64*64 && !b.paddedProduct);
    }
    for(int nb=2; nb<=256; nb+=2) CheckSchedule(nb);
    Check(1,8192,-145);
    Check(519,523,-144);
    Check(523,519,127);
    Check(511,513,0);
    Check(513,511,0);
    Check(8192,33,110);
    Check(33,8192,-126);
    Check(65,65,0);
    Check(71,65,-80,640);
    Check(65,71,80,640);
    Check(1025,2049,98);
    Check(2049,1025,-98);
    std::cout<<"PASS pair schedules, complex host layout, scaling, padding and finite checks\n";
}
