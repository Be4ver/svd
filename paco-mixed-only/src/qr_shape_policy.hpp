#pragma once

namespace triangular {
#ifndef SVD_INPLACE_BASIS_QR
#define SVD_INPLACE_BASIS_QR 0
#endif
#ifndef SVD_SINGLE_PANEL_QR
#define SVD_SINGLE_PANEL_QR 0
#endif
#ifndef SVD_STREAM_WY
#define SVD_STREAM_WY 0
#endif
#ifndef SVD_ALIGNED_QR_IO
#define SVD_ALIGNED_QR_IO 0
#endif
enum class QForm { Auto, Full, Thin };
enum class RowOrder { Auto, None, Norm };
constexpr int MicroOrder(int m,int n) {
    const int h=m>n?m:n;
    return h>0 && h<=32 ? (h+7)/8*8 : 0;
}

// The selected output is always thin. The policy chooses only the internal
// representation of the nonzero Householder product.
constexpr bool UseThinQ(int m,int n,QForm form) {
    return form==QForm::Thin || (form==QForm::Auto && (m+63)/64>=2*((n+63)/64));
}
// A single, unpadded panel with an R output. A QR with a row permutation
// must still gather into packed storage and invert the permutation on Q.
constexpr bool UseSinglePanel(int m,int n,QForm form,bool sorted) {
    return SVD_SINGLE_PANEL_QR && m>n && m%64==0 && n==64 && !sorted && UseThinQ(m,n,form);
}
// The native QR input is read-only. Direct output requires an unpadded
// row-major destination, no row permutation and no shared factor storage.
constexpr bool AlignedQrIo(int m,int n,int ld,bool sorted,bool inputT,bool singlePanel) {
    return SVD_ALIGNED_QR_IO && !sorted && !inputT && !singlePanel && ld==n &&
           m>=n && n>0 && m%64==0 && n%64==0;
}
constexpr bool TransposedBasis(QForm form) {
    return SVD_INPLACE_BASIS_QR && form!=QForm::Thin;
}
constexpr int RightInputIndex(int refreshAfter,bool qrSeed) {
    // One B ping-pong swap per executed Step. The QR-only seed bypasses
    // the first Step and directly consumes R0 from index zero.
    return (refreshAfter-int(qrSeed))&1;
}
constexpr bool OrderInputRows(RowOrder order) {
    return order==RowOrder::Norm;
}
constexpr bool CompactBasis(bool wantU,bool refresh,int lastStep,int refreshStep,
                            bool defaultShape,bool force,bool disable) {
    return wantU && refresh && lastStep>refreshStep && !disable && (force || defaultShape);
}
} // namespace triangular
