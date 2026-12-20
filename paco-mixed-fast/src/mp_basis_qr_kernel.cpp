#include "fused_common.hpp"
#include "rectangular_device.hpp"

// The stream has retired the producer of W or the pre-refresh B. No other
// launch reads this buffer. Only this entry point may destroy the input.
extern "C" __global__ __aicore__ void mp_basis_qr(GM_ADDR descriptor)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    const auto* r=reinterpret_cast<const __gm__ RectangularArgs*>(descriptor);
    // A uniform early exit leaves all completion sentinels untouched.
    if ((r->reserved & kRectangularNativeQrInputT)==0 || (r->reserved & kRectangularNativeQrThin) ||
        r->m!=r->n || r->batch!=1 || !r->computeU || !r->qrQ || !r->qout || r->bout) return;
    PrepareNativeQr<true>(r);
}
