#include "qr_shape_policy.hpp"
#include "batch_qr/replay.hpp"
#include "rank_output_policy.hpp"
#include "rectangular_args.hpp"
#include "projection_contract.hpp"
#include <cassert>

using namespace triangular;

int main() {
    using blocked_jacobi::ReuseOutputNorms;
    constexpr int output=blocked_jacobi::kReuseOutputNorms;
    static_assert(ReuseOutputNorms(output|1|16,1,-1,false,false)==bool(SVD_REUSE_OUTPUT_NORMS));
    static_assert(ReuseOutputNorms(output|2|4|8|64|256,1,-1,false,false)==bool(SVD_REUSE_OUTPUT_NORMS));
    static_assert(!ReuseOutputNorms(2,1,-1,false,false));
    static_assert(!ReuseOutputNorms(output|1|32,1,-1,false,false));
    static_assert(!ReuseOutputNorms(output|2,2,-1,false,false));
    static_assert(!ReuseOutputNorms(output|2,1,0,false,false));
    static_assert(!ReuseOutputNorms(output|2,1,-1,true,false));
    static_assert(!ReuseOutputNorms(output|2,1,-1,false,true));
    static_assert(UseThinQ(8000,64,QForm::Auto));
    static_assert(!UseThinQ(8000,64,QForm::Full));
    static_assert(!UseThinQ(8000,8000,QForm::Auto));
    static_assert(UseThinQ(129,129,QForm::Thin));
    static_assert(UseSinglePanel(8000,64,QForm::Auto,false)==bool(SVD_SINGLE_PANEL_QR));
    static_assert(!UseSinglePanel(8000,64,QForm::Full,false));
    static_assert(!UseSinglePanel(8000,64,QForm::Thin,true));
    static_assert(!UseSinglePanel(7999,64,QForm::Auto,false));
    static_assert(!UseSinglePanel(8000,63,QForm::Auto,false));
    static_assert(!UseSinglePanel(8000,128,QForm::Auto,false));
    static_assert(!UseSinglePanel(64,64,QForm::Thin,false));
    static_assert(AlignedQrIo(8000,320,320,false,false,false)==bool(SVD_ALIGNED_QR_IO));
    static_assert(AlignedQrIo(8000,8000,8000,false,false,false)==bool(SVD_ALIGNED_QR_IO));
    static_assert(!AlignedQrIo(8000,320,320,true,false,false));
    static_assert(!AlignedQrIo(8000,320,320,false,true,false));
    static_assert(!AlignedQrIo(8000,64,64,false,false,true));
    static_assert(!AlignedQrIo(8000,320,352,false,false,false));
    static_assert(!AlignedQrIo(8000,319,319,false,false,false));
    static_assert(!AlignedQrIo(7999,320,320,false,false,false));
    for(int n=64;n<=8192;n+=64) {
        // The AIC transpose retains each tile intersecting the upper
        // triangle, including the last 64-row half tile on odd multiples.
        int prefixes[8192]={};
        for(int lane=0;lane<40;++lane)
            for(int r=lane;r<n;r+=40) if(r) {
                assert(prefixes[r]==0);
                prefixes[r]=r;
            }
        for(int i=0;i<n;++i) {
            assert(prefixes[i]==i);
            for(int start=0;start<n;start+=128) {
                const bool cube=start>=i/128*128;
                if(!cube) assert(start+128<=prefixes[i]);
                if(start<=i && i<start+128) assert(cube);
            }
        }
    }
    for(int m=128;m<=8192;m+=64) {
        int owner[8192]={};
        constexpr int band=64;
        for(int core=0;core<20;++core)
            for(int row=core*band;row<m;row+=20*band)
                for(int j=row;j<row+band;++j) {
                    assert(j<m && (row<64)==(j<64));
                    ++owner[j];
                }
        for(int j=0;j<m;++j) assert(owner[j]==1);
    }
    // In every panel the active height n-p and width m-p range over
    // these multiples of 64. Check all sizes including padded matrices.
    for(int height=64;height<=8192;height+=64) {
        constexpr int cores=20;
        const int tail=height-64;
        const int workers=qr_replay::TailWorkers(tail,cores);
        assert(workers>=0 && workers<cores && (workers==0)==(tail==0));
        int projected=0;
        for(int k=0;k<workers;++k) {
            const int lo=qr_replay::Boundary(k,tail,8,workers);
            const int hi=qr_replay::Boundary(k+1,tail,8,workers);
            assert(lo==projected && hi>lo && hi<=tail);
            for(int r=lo;r<hi;r+=128) {
                const int rows=hi-r<128?hi-r:128;
                assert(r==projected && rows%8==0 && rows<=128);
                projected+=rows;
            }
        }
        assert(projected==tail);
        for(int width=height;width<=8192;width+=64) {
            const int owners=cores-workers;
            int columns=0, readIdentity=0;
            for(int k=0;k<owners;++k) {
                const int lo=qr_replay::Boundary(k,width,64,owners);
                const int hi=qr_replay::Boundary(k+1,width,64,owners);
                assert(lo==columns && lo<=hi && hi<=width && (hi-lo)%64==0);
                if(lo==0 && hi>lo) ++readIdentity;
                columns=hi;
            }
            assert(columns==width && readIdentity==1);
            const int blocks=tail/64;
            const int stripe=qr_replay::Stripe(blocks,width,cores);
            const int nb=(width+stripe-1)/stripe;
            assert(stripe==64 || stripe==128 || stripe==256);
            int cells=0;
            for(int core=0;core<cores;++core)
                for(int tile=core;tile<blocks*nb;tile+=cores) {
                    const int r=tile/nb*64+64, c=tile%nb*stripe;
                    const int w=width-c<stripe?width-c:stripe;
                    assert(r>=64 && r+64<=height && w>=64 && w%64==0);
                    assert(c+w<=width);
                    cells+=64*w;
                }
            assert(cells==tail*width);
        }
    }
    static_assert(!TransposedBasis(QForm::Thin));
    static_assert(TransposedBasis(QForm::Auto)==bool(SVD_INPLACE_BASIS_QR));
    static_assert(TransposedBasis(QForm::Full)==bool(SVD_INPLACE_BASIS_QR));
    static_assert((kRectangularNativeQrInputT & 0xffu)==0u);
    for (int skip=0;skip<2;++skip) {
        int current=0;
        for(int step=1;step<=8;++step) {
            if(!skip || step!=1) current=1-current;
            assert(RightInputIndex(step,skip!=0)==current);
        }
    }
    static_assert(OrderInputRows(RowOrder::Norm));
    static_assert(!OrderInputRows(RowOrder::None));
    static_assert(!CompactBasis(false,true,4,1,true,false,false));
    static_assert(!CompactBasis(true,true,4,4,true,false,false));
    static_assert(!CompactBasis(true,false,3,0,true,true,false));
    static_assert(CompactBasis(true,true,4,1,true,false,false));
    static_assert(CompactBasis(true,true,2,1,false,true,false));
    static_assert(!CompactBasis(true,true,4,1,true,false,true));
    static_assert((kRectangularNativeQrSort & kRectangularNativeQrThin)==0u);
    using namespace projection_contract;
    static_assert(!PackedRightSupported(0) && !PackedRightSupported(96+1) && !PackedRightSupported(544));
    // Packed AV reads/writes aligned n-column stripes, independent of m.
    for(int n=32;n<=512;n+=32) for(int m=n;m<=8192;++m) {
        const int tile=PackedTile(m*n,n);
        assert(tile>=n && tile<=kTile && tile%n==0 && tile/n<=128);
        int sum=0;
        for(int lane=0;lane<kLanes;++lane) {
            const int owned=ExpectedElements(m*n,lane,tile);
            assert(owned>=0 && owned%n==0);
            sum+=owned;
        }
        assert(sum==m*n);
    }
    static_assert(blocked_jacobi::RectangularMode(kRectangularNativeQrSort |
                  kRectangularNativeQrThin | kRectangularNativeQr)==0u);
    // Every 64-wide panel, including non-powers of two and odd panel counts.
    for(int m=64;m<=8192;m+=64) for(int n=64;n<=m;n+=64) {
        for(int p=0;p<n;p+=64) {
            const int flag=(p/64)&1;
            const int yoff=(p-flag*64)*m, base=flag*64*m+yoff;
            assert(base==p*m && base+64*m<=n*m);
            assert(base+n*m+64*m<=2*n*m);
            const int active=n-p, width=m-p;
            const int band=active<=320?16:(active<=640?32:64);
            assert(active%band==0 && 64%band==0 && active*64<=128*m);
            const int tiles=(active/64)*((width+255)/256);
            int owned=0;
            for(int core=0;core<20;++core)
                owned+=tiles/20+(core<tiles%20);
            assert(owned==tiles);
        }
    }
}
