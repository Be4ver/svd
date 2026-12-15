// QR-only extraction from qdwh_sdc_fused_jacobi, 2026-11-25.
#pragma once
#ifndef QDWH_FAST_PANEL_ONLY
#define QDWH_FAST_PANEL_ONLY 0
#endif
#ifndef SDC_DISPATCH_AUDIT
#define SDC_DISPATCH_AUDIT 0
#endif
// Shared host/device QR buffer constants. QDWH and SDC algorithms are not
// included; original QR names are retained to ease comparison with the source.

// ---- QR panel 的选择与支持的最大 qd ----
// qd<=8192 retains two columns per AIV. Larger implicit-identity QDWH QR
// streams one column, whose active span is at most nPad+32 (8256 at max size).
static constexpr int kQrColumns = 2;
static constexpr int kQrSingleColumns = 1;
static constexpr int kQrModeSwitchQd = 8192;
static constexpr int kQrChunkSize = 8192;
static constexpr int kQrMaxQd = QDWH_FAST_PANEL_ONLY ? 6144 : 2 * kQrChunkSize;

#if defined(__CCE_AICORE__)
#define QDWH_QR_CFG_INL __aicore__ inline
#else
#define QDWH_QR_CFG_INL inline
#endif
QDWH_QR_CFG_INL int QdwhQrColumns(int qrRows)
{
    return qrRows > kQrModeSwitchQd ? kQrSingleColumns : kQrColumns;
}
QDWH_QR_CFG_INL int QdwhQrPanelWidth(int qrRows, int vectorLanes = 32)
{
    return QdwhQrColumns(qrRows) * vectorLanes;
}
// Two columns must fit the original b staging and dot-product scratch.
// Ordinary split QR needs two full-height reflectors. QDWH stores only the
// top block plus one 64-wide identity panel; check tall/narrow shapes too.
QDWH_QR_CFG_INL bool QdwhQrFastPanelFits(int rows, int cols, bool implicitIdentity)
{
    return implicitIdentity
        ? rows <= 6144 && 2 * (rows - cols + 64) <= kQrChunkSize
        : rows <= kQrChunkSize / 2;
}
#undef QDWH_QR_CFG_INL

// QR 的 chunkSize：单列的 float 容量，也是 aQueueIn（2*chunkSize）的一半。

// ============================================================================
// kSdcBatchMax 由 AIV 的 UB 预算推导，不再硬编码。
//
// qdwh_vec::Init 一共分配 5 个 UB 缓冲，只有 tQueueDst 随 batch 线性增长，
// 其余 4 个与 batch 无关。另外 householder_v(= aQueueOut, 8192 float) 内部
// 按 batch 切片（hvW / wgAll / tmp8 / tau·v0·tauUb），这是更紧的那个约束。
//
// 因此上界 = min(UB 总量约束, householder_v 约束, 定长数组约束)，
// 下面的 static_assert 会在编译期兜住它。
// ============================================================================
static constexpr int kAivUbBytes = 192 * 1024;

// 与 batch 无关的固定占用：aQueueIn / bQueueIn / aQueueOut
static constexpr int kUbFixedBytes =
    2 * kQrChunkSize * 4      // aQueueIn  = 2 * chunkSize float
  + (kQrChunkSize + 64) * 4  // bQueueIn  = chunkSize + padded root span
  +     kQrChunkSize * 4;     // aQueueOut =     chunkSize float
// Pointwise scratch remains the existing 12,288-float allocation. The new
// single-column path is only used for implicit-identity QDWH panels and keeps
// its active reduction span below 8,256 floats.
// Preserve the existing UB allocation; the single-column path uses the first
// 8192 floats for reductions and its vectors fit the implicit-identity span.
static constexpr int kUbWorkFloats = 2 * 6144;

// householder_v(= aQueueOut, 8192 float) 内每个矩阵占的 float 数：
//   hvW 8*columns + wgAll TRowStride
// TRowStride = align_blockdim(<= 32) * columns * 8 = 512（vec.hpp:735 已把
// blockDim 夹到 32，所以这是与运行参数无关的常量）。
// tau/v0/tauUb 已挪进 T_local 的空闲后半段，不再占 householder_v。
static constexpr int kQdwhTRowStrideMax = 32 * kQrColumns * 8;               // 512
static constexpr int kPerBatchInHouseholder = 8 * kQrColumns                  // hvW
                                             + kQdwhTRowStrideMax;            // wgAll

// 约束①：householder_v 能装下 B 个矩阵（另留 tmp8 的 8 float）
static constexpr int kBatchCapHouseholder =
    (kQrChunkSize - 8) / kPerBatchInHouseholder;                              // 15

// 约束②：tQueueDst 每个 batch 256 float（blockDim<=64 时 blockDim*4<=256），
//        其中后 128 float 还给 tau/v0/tauUb 当 scratch（128 + 3*8 = 152 <= 256）
static constexpr int kBatchCapTQueue =
    (kAivUbBytes - kUbFixedBytes - kUbWorkFloats * 4) / (256 * 4);            // 15

// kSdcBatchMax sets the existing UB allocation budget, not the QR window count.
static constexpr int kBatchCapArrays = 15;
static_assert(128 + 3 * 8 <= 256, "tau/v0/tauUb 放不进 T_local 的空闲后半段");

static constexpr int kSdcBatchMaxUb =
    (kBatchCapHouseholder < kBatchCapTQueue)
        ? ((kBatchCapHouseholder < kBatchCapArrays) ? kBatchCapHouseholder : kBatchCapArrays)
        : ((kBatchCapTQueue < kBatchCapArrays) ? kBatchCapTQueue : kBatchCapArrays);

#ifndef SDC_BATCH_MAX
#define SDC_BATCH_MAX kSdcBatchMaxUb
#endif
static constexpr int kSdcBatchMax = SDC_BATCH_MAX;

static_assert(kSdcBatchMax >= 1, "batch 上限必须 >= 1");
static_assert(kSdcBatchMax <= kBatchCapHouseholder,
              "batch 超出 householder_v 的切片容量（改 vec.hpp 的布局或减小 batch）");
static_assert(kUbFixedBytes + kUbWorkFloats * 4 + kSdcBatchMax * 256 * 4 <= kAivUbBytes,
              "batch 超出 AIV 的 192KB UB 预算");
static_assert(kSdcBatchMax + 1 <= 16,
              "QR UB allocation exceeds the reserved layout");


static constexpr int kSdcGroupMax = kSdcBatchMax;
static constexpr int kQdwhWVecTotal = 2048 * kSdcGroupMax;
static constexpr int kQdwhWGap = 16384;
