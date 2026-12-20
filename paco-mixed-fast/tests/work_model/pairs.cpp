// A scalar reference for estimating active rotations on the CPU.
// Do not use this model for timings. The device has different rounding and
// reduction orders, and the output depends on the exact FP32 decisions.
#include <algorithm>
#include <cmath>
#include <cstdint>
#define __aicore__
#include "core_local_schedule.hpp"
#include "gram_refinement_options.hpp"
#undef __aicore__

using namespace blocked_jacobi;
static_assert(!SVD_ANTIDIAGONAL_PAIRS, "compile the model with the default pair order");

// Save both the logical pairing and its assignment to the physical jobs.
// Workers are numbered continuously from the offset selected by SweepOffset.
extern "C" void pairing(int nb, int anti, int seed, int* indices, int* offsets) {
    constexpr int groups=20;
    const int jobs=nb/2;
    const auto mode=ChoosePairSchedule(PairSchedule::Auto,jobs,groups,true,seed);
    const bool balanced=mode==PairSchedule::Balanced;
    for (int r=0;r<nb-1;r++) {
        for (int j=0;j<jobs;j++) {
            PairCursor cursor{j,r,j};
            const int pair=cursor.LogicalJob(nb,jobs,balanced);
            for (int half=0;half<2;half++)
                *indices++=anti && (nb&(nb-1)) ? AntiPairBlock(PermutePairSlot(pair,r,nb),half,r,nb)
                                               : PairBlock(pair,half,r,nb);
            *offsets++=(balanced?r*jobs:0)+j;
        }
    }
    *offsets=SweepOffset(1,nb-1,jobs,groups,mode);
}

namespace {
// Only a small number of near-threshold candidates are checked directly.
// The device uses compensated FP32 summation. Use FP64 here to approximate
// the decision without relying on the same cancellation in a second SGEMM.
void recheck(float* g, const float* z, int width, int b, bool cross, float tol) {
    const int d=2*b;
    int ii[kGramCandidateLimit],jj[kGramCandidateLimit],n=0;
    for (int i=0;i<(cross?b:d-1);i++) {
        for (int j=cross?b:i+1;j<d;j++) {
            const float bound=tol*std::sqrt(std::abs(g[i*d+i]*g[j*d+j]))+1e-30f;
            const float dot=std::abs(g[i*d+j]);
            if (dot<=bound) continue;
            if (dot>kGramRecheckRatio*bound || n==kGramCandidateLimit) return;
            ii[n]=i; jj[n++]=j;
        }
    }
    for (int j=0;j<n;j++) {
        const float* x=z+ii[j]*width;
        const float* y=z+jj[j]*width;
        double dot=0;
        for (int t=0;t<width;t++) dot+=double(x[t])*y[t];
        g[ii[j]*d+jj[j]]=g[jj[j]*d+ii[j]]=float(dot);
    }
}
} // namespace

// Inputs are contiguous [jobs,2*b,width] rows and their Gram matrices.
// For each pair return the left rotation, pivot count and active round count.
extern "C" int rotate_pairs(float* gram, float* out, int jobs, int b, int cross, float tol,
                            int* stats, const float* rows, int width, int refine) {
    if ((b!=16 && b!=32 && b!=64) || width<=0 || jobs<0) return -1;
    const int d=2*b;
    float cs[64],sn[64];
    int p[64],q[64];
    for (int k=0;k<jobs;k++) {
        float *g=gram+k*d*d,*r=out+k*d*d;
        std::fill_n(r,d*d,0.0f);
        int *s=stats+2*k;
        s[0]=s[1]=0;
        for (int i=0;i<d;i++) r[i*d+i]=1;
        for (int i=0;i<b;i++) { p[i]=i; q[i]=i+b; }
        if (refine) recheck(g,rows+k*d*width,width,b,cross,tol);
        for (int round=0;round<(cross?b:d-1);round++) {
            bool active=false;
            for (int i=0;i<b;i++) {
                const int x=p[i],y=q[i];
                float u=g[x*d+x],v=g[y*d+y],c=g[x*d+y];
                if (std::abs(c)<=std::sqrt(std::abs(u*v))*tol+1e-30f) {
                    cs[i]=1; sn[i]=0;
                    continue;
                }
                float delta=(v-u)*.5f,ad=std::abs(delta),ac=std::abs(c),sc=std::max(ad,ac);
                float ratio=std::min(ad,ac)/sc;
                float t=c/(ad+sc*std::sqrt(1.f+ratio*ratio));
                if (delta<0) t=-t;
                cs[i]=1.f/std::sqrt(1.f+t*t);
                sn[i]=cs[i]*t;
                s[0]++;
                active=true;
            }
            if (active) {
                s[1]++;
                for (int i=0;i<b;i++) {
                    if (sn[i]==0) continue;
                    for (float* mat:{g,r}) {
                        float* x=mat+p[i]*d,*y=mat+q[i]*d;
                        for (int j=0;j<d;j++) {
                            float u=x[j],v=y[j];
                            x[j]=cs[i]*u-sn[i]*v;
                            y[j]=cs[i]*v+sn[i]*u;
                        }
                    }
                }
                for (int i=0;i<d;i++) {
                    auto v=g+i*d;
                    for (int j=0;j<b;j++) {
                        float x=v[p[j]],y=v[q[j]];
                        v[p[j]]=cs[j]*x-sn[j]*y;
                        v[q[j]]=cs[j]*y+sn[j]*x;
                    }
                }
            }
            if (cross) std::rotate(q,q+1,q+b);
            else {
                int t=p[b-1];
                for (int i=b-1;i>=2;i--) p[i]=p[i-1];
                p[1]=q[0];
                for (int i=0;i+1<b;i++) q[i]=q[i+1];
                q[b-1]=t;
            }
        }
        if (s[0]) {
            for (int i=0;i<d;i++) {
                float sum=0;
                for (int j=i*d;j<(i+1)*d;j++) sum+=r[j]*r[j];
                for (int j=i*d;j<(i+1)*d;j++) r[j]*=1.5f-.5f*sum;
            }
        }
    }
    return 0;
}
