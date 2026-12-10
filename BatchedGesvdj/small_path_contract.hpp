#pragma once

#include <cstdint>

namespace batched_gesvdj {

#if defined(__DAV_C220_VEC__) || defined(__DAV_C220_CUBE__)
#define BATCHED_GESVDJ_INLINE __aicore__ inline
#else
#define BATCHED_GESVDJ_INLINE inline
#endif

enum class SmallQueueAction : int32_t {
    ApplyAndRequeue,
    ApplyAndResidentTail,
    ApplyAndFinalize,
};

constexpr int32_t kMaxSmallGramOrder = 32;
constexpr int32_t kMaxSmallUbBatchWidth = 32;
constexpr int32_t kSmallVectorRepeatChunkElements = 64;
constexpr int32_t kSmallRotationCoefficientBufferFloats = 2048;
constexpr int32_t kSmallSort32Width = 32;
constexpr int32_t kSmallSort32OutputWords = 64;
constexpr float kSmallRowSortPaddingKey = -1.0f;
constexpr float kSmallSort32FillKey = -2.0f;

struct SmallSort32WorkspaceLayout {
    int32_t keyOffsetFloats;
    int32_t inputIndexOffsetFloats;
    int32_t sortedOffsetFloats;
    int32_t valueOffsetFloats;
    int32_t sortedIndexOffsetFloats;
    int32_t totalFloats;
};

BATCHED_GESVDJ_INLINE constexpr int32_t SmallPaddedCols(int32_t cols)
{
    return cols >= 1 && cols <= 32 ? ((cols + 7) / 8) * 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallBrcbDestinationBlockStride(int32_t width)
{
    return width >= 8 && width <= 32 && width % 8 == 0 ? width / 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallBrcbDestinationRepeatStrideBlocks(
    int32_t width)
{
    return SmallBrcbDestinationBlockStride(width) == 0 ? 0 : width;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentPanelFloats(
    int32_t order, int32_t kPad, int32_t rowWidth)
{
    if ((order != 8 && order != 16 && order != 24 && order != 32) ||
        kPad < 1 || kPad > 32 || (kPad != 1 && kPad != 2 && kPad != 4 && kPad % 8 != 0) ||
        rowWidth < 8 || rowWidth > 32 || rowWidth % 8 != 0) return 0;
    return (order / 2) * kPad * rowWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentQPanelFloats(
    int32_t order, int32_t kPad)
{
    return SmallResidentPanelFloats(order, kPad, order);
}

BATCHED_GESVDJ_INLINE constexpr SmallSort32WorkspaceLayout SmallSort32Workspace(
    int32_t repeatTimes)
{
    if (repeatTimes < 1 || repeatTimes > 32) return {0, 0, 0, 0, 0, 0};
    const int32_t inputFloats = repeatTimes * kSmallSort32Width;
    const int32_t sortedFloats = repeatTimes * kSmallSort32OutputWords;
    return {0, inputFloats, 2 * inputFloats, 2 * inputFloats + sortedFloats,
        3 * inputFloats + sortedFloats, 3 * inputFloats + sortedFloats + inputFloats};
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallRowSortSlotClass(
    int32_t slot, int32_t rows, int32_t order)
{
    if (slot < 0 || slot >= kSmallSort32Width || rows < 1 || rows > order ||
        order < 8 || order > 32 || order % 8 != 0) return 3;
    return slot < rows ? 0 : slot < order ? 1 : 2;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateRepeatGroupWidth(int32_t gramOrder)
{
    return gramOrder == 8 ? 32 : gramOrder == 16 ? 16 : gramOrder == 32 ? 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateFullRepeatWidth(int32_t gramOrder)
{
    return gramOrder == 8 ? 32 : gramOrder == 16 ? 16 : gramOrder == 32 ? 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramCoefficientPlaneFloats(int32_t gramOrder)
{
    const int32_t width = SmallGramRotateFullRepeatWidth(gramOrder);
    return width == 0 ? 0 : width * gramOrder * gramOrder / 2;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateChunkScratchFloats(int32_t gramOrder)
{
    const int32_t width = SmallGramRotateFullRepeatWidth(gramOrder);
    return width == 0 ? 0 : width * kSmallVectorRepeatChunkElements;
}

constexpr int32_t kSmallProfileAivEndpoints = 40;
constexpr int32_t kSmallProfileAicEndpoints = 20;
constexpr int32_t kSmallProfileLineBytes = 64;
constexpr int32_t kSmallProfileLineWords = kSmallProfileLineBytes / sizeof(uint64_t);
constexpr int32_t kSmallProfileEndpointCount =
    kSmallProfileAivEndpoints + kSmallProfileAicEndpoints;

struct SmallEndpointCycles {
    uint64_t aicGram;
    uint64_t aicApply;
    uint64_t aivGram;
    uint64_t aivResident;
    uint64_t aivEmptyQueue;
    uint64_t aivPreparation;
    uint64_t aivFinalization;
};

BATCHED_GESVDJ_INLINE constexpr SmallEndpointCycles DecodeSmallEndpointCycles(
    const uint64_t* words)
{
    return {words[0], words[1], words[2], words[3], words[4], words[5], words[6]};
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallAivProfileLine(int32_t worker)
{
    return worker >= 0 && worker < kSmallProfileAivEndpoints ? worker : -1;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallAicProfileLine(int32_t core)
{
    return core >= 0 && core < kSmallProfileAicEndpoints
        ? kSmallProfileAivEndpoints + core : -1;
}

struct SmallFloatRange {
    int32_t begin;
    int32_t end;
};

BATCHED_GESVDJ_INLINE constexpr SmallFloatRange SmallGramCoefficientPlaneRange(
    int32_t gramOrder, int32_t planeIndex)
{
    if (gramOrder != 32 || planeIndex < 0 || planeIndex >= 2) return {0, 0};
    const int32_t begin = planeIndex * SmallGramCoefficientPlaneFloats(gramOrder);
    return {begin, begin + SmallGramCoefficientPlaneFloats(gramOrder)};
}

BATCHED_GESVDJ_INLINE constexpr SmallFloatRange SmallGramRotateScratchRange(
    int32_t gramOrder)
{
    return gramOrder == 32 ? SmallFloatRange{0, SmallGramRotateChunkScratchFloats(gramOrder)}
                           : SmallFloatRange{0, 0};
}

struct SmallCyclicPivotPair {
    int32_t row0;
    int32_t row1;
};

BATCHED_GESVDJ_INLINE constexpr SmallCyclicPivotPair SmallCyclicPivotPairForRound(
    int32_t gramOrder, int32_t round, int32_t pairIndex)
{
    if ((gramOrder != 8 && gramOrder != 16 && gramOrder != 24 && gramOrder != 32) ||
        round < 0 || round >= gramOrder - 1 || pairIndex < 0 || pairIndex >= gramOrder / 2) {
        return {-1, -1};
    }
    const int32_t ringSize = gramOrder - 1;
    if (pairIndex == 0) return {gramOrder - 1, round};
    const int32_t row0 = (round + pairIndex) % ringSize;
    const int32_t row1 = (round - pairIndex + ringSize) % ringSize;
    return {row0, row1};
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRepeatGroupCount(int32_t matrices,
    int32_t gramOrder)
{
    const int32_t groupWidth = SmallGramRotateRepeatGroupWidth(gramOrder);
    return matrices <= 0 || groupWidth == 0 ? 0 :
        (matrices + groupWidth - 1) / groupWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRepeatGroupSize(int32_t matrices,
    int32_t groupIndex, int32_t gramOrder)
{
    const int32_t groupWidth = SmallGramRotateRepeatGroupWidth(gramOrder);
    if (groupIndex < 0) return 0;
    const int32_t offset = groupIndex * groupWidth;
    if (matrices <= 0 || groupWidth == 0 || offset >= matrices) return 0;
    const int32_t remaining = matrices - offset;
    return remaining < groupWidth ? remaining : groupWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateChunkCount(int32_t gramOrder)
{
    const int32_t halfMatrix = gramOrder * gramOrder / 2;
    return (halfMatrix + kSmallVectorRepeatChunkElements - 1) /
        kSmallVectorRepeatChunkElements;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRotateChunkElements(int32_t gramOrder,
    int32_t chunkIndex)
{
    const int32_t halfMatrix = gramOrder * gramOrder / 2;
    const int32_t offset = chunkIndex * kSmallVectorRepeatChunkElements;
    if (offset < 0 || offset >= halfMatrix) return 0;
    const int32_t remaining = halfMatrix - offset;
    return remaining < kSmallVectorRepeatChunkElements
        ? remaining : kSmallVectorRepeatChunkElements;
}

struct SmallFinalizeCopyLayout {
    uint16_t blockCount;
    uint32_t blockBytes;
    uint32_t sourceStrideBytes;
    uint32_t destinationStrideBytes;
};

BATCHED_GESVDJ_INLINE constexpr int32_t SmallFinalizeScratchFloats(int32_t gramOrder)
{
    return gramOrder * 32;
}

BATCHED_GESVDJ_INLINE constexpr SmallFinalizeCopyLayout SmallFinalizeRowCopyLayout(int32_t cols)
{
    return {1, static_cast<uint32_t>(cols * sizeof(float)), 0, 0};
}

struct SmallInitializeCopyLayout {
    uint16_t blockCount;
    uint32_t blockBytes;
    uint32_t sourceStrideBlocks;
    uint32_t destinationStrideBlocks;
    uint8_t rightPadding;
};

// DataCopyPad strides are measured in 32B blocks; the destination keeps the
// selected fixed row pitch after per-row alignment padding.
BATCHED_GESVDJ_INLINE constexpr SmallInitializeCopyLayout SmallInitializeRowCopyLayout(
    int32_t rows, int32_t cols, int32_t colsPad)
{
    if (rows < 1 || rows > 32 || cols < 1 || cols > 32 || colsPad < 8 || colsPad % 8 != 0)
        return {0, 0, 0, 0, 0};
    const int32_t alignedCols = ((cols + 7) / 8) * 8;
    if (alignedCols > colsPad) return {0, 0, 0, 0, 0};
    return {static_cast<uint16_t>(rows),
        static_cast<uint32_t>(cols * sizeof(float)), 0,
        static_cast<uint32_t>((colsPad - alignedCols) / 8),
        static_cast<uint8_t>((8 - cols % 8) % 8)};
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramOrderForRows(int32_t rows)
{
    return rows >= 1 && rows <= 8 ? 8 :
           rows <= 16 && rows >= 9 ? 16 :
           rows <= 24 && rows >= 17 ? 24 :
           rows <= 32 && rows >= 25 ? 32 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallUbBatchWidth(int32_t gramOrder)
{
    return gramOrder == 8 ? 32 : gramOrder == 16 ? 16 :
        gramOrder == 24 ? 8 : gramOrder == 32 ? 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramBatchElements(int32_t gramOrder,
    int32_t count)
{
    return count > 0 && count <= SmallUbBatchWidth(gramOrder)
        ? count * gramOrder * gramOrder : 0;
}

// Order-32 stores expanded rotation coefficients in rNext_, so its batched
// gather must avoid the temporary expanded-index buffer in that same workset.
BATCHED_GESVDJ_INLINE constexpr bool SmallGramGatherUsesPerMatrix(int32_t gramOrder)
{
    return gramOrder == 32;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramRepeatStrideBlocks(int32_t gramOrder)
{
    return SmallUbBatchWidth(gramOrder) > 0 ? gramOrder * gramOrder / 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramCoefficientRepeatStrideBlocks(
    int32_t gramOrder)
{
    return (gramOrder == 8 || gramOrder == 16 || gramOrder == 32)
        ? gramOrder * gramOrder / 16 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallBatchedGatherSourceOffsetBytes(int32_t matrixIndex,
    int32_t matrixElements)
{
    return matrixIndex >= 0 && matrixElements > 0
        ? matrixIndex * matrixElements * static_cast<int32_t>(sizeof(float)) : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentTailWidth(int32_t gramOrder, int32_t colsPad = 32, int32_t order8Policy = 0)
{
    return gramOrder == 8 ? (colsPad == 8 && (order8Policy & 4) ? 32 : 16) : gramOrder == 16 ? 16 :
        gramOrder == 24 ? 8 : gramOrder == 32 ? 8 : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentPaddedWidth(int32_t order,
    int32_t count, int32_t order32TailPolicy = 0, int32_t order8Policy = 0)
{
    if (count < 1 || count > SmallResidentTailWidth(order, 8, order8Policy)) return 0;
    if (order == 8 && count == 1 && (order8Policy & 1)) return 1;
    if (order == 8 && count <= 4 && (order8Policy & 2)) return 4;
    if (order == 32 && count <= 4)
        return count == 1 ? 1 : count == 2 && order32TailPolicy == 1 ? 2 : 4;
    if ((order == 16 || order == 24) && count <= 4) return count == 1 ? 1 : 4;
    return ((count + 7) / 8) * 8;
}

// Index into contiguous next-U/next-V fields after the fused cyclic rotation.
// fieldStride can exceed pairCount*kPad for padded Order24 angle fields.
BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentNormRingSourceIndex(
    int32_t pairs, int32_t kPad, int32_t fieldStride, int32_t output)
{
    const int32_t panel = pairs * kPad;
    if (pairs < 2 || kPad < 1 || fieldStride < panel ||
        output < 0 || output >= 2 * panel) return -1;
    const bool isV = output >= panel;
    const int32_t local = isV ? output - panel : output;
    const int32_t pair = local / kPad;
    const int32_t lane = local % kPad;
    if (isV) return pair == 0 ? kPad + lane : fieldStride + (pair - 1) * kPad + lane;
    return pair == 0 ? lane : pair == pairs - 1
        ? fieldStride + pair * kPad + lane : (pair + 1) * kPad + lane;
}

BATCHED_GESVDJ_INLINE constexpr bool SmallResidentRowReorderSweepSupported(
    int32_t gramOrder, int32_t sweep)
{
    return (gramOrder == 24 || gramOrder == 32) && (sweep == 1 || sweep == 2);
}

// Order32 resident Q uses two independent [U,V] panel buffers. The second
// buffer reuses the former rotation scratch and index-map area after Sort32;
// live angle metadata follows it and ends below the 184 KiB UB allocation.
BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder32QPanelBufferStartFloats()
{
    return 4 * SmallUbBatchWidth(32) * 32 * 32 + 1024;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder32QPanelBufferFloats()
{
    return 2 * SmallResidentQPanelFloats(32, SmallResidentTailWidth(32));
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder32ParamsStartFloats()
{
    return SmallResidentOrder32QPanelBufferStartFloats() +
        SmallResidentOrder32QPanelBufferFloats();
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder32MaskStartFloats()
{
    return SmallResidentOrder32ParamsStartFloats() +
        16 * SmallUbBatchWidth(32) * 16;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder32BroadcastStartFloats()
{
    return SmallResidentOrder32MaskStartFloats() +
        (3 * SmallUbBatchWidth(32) * 64) / static_cast<int32_t>(sizeof(float));
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder32LiveEndFloats()
{
    return SmallResidentOrder32BroadcastStartFloats() + 512;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallSort32ScratchStartFloats(int32_t order)
{
    // Three persistent 128-word panel-angle maps and a 128-byte mask follow
    // the resident broadcast region. They must survive Q ping-pong reuse.
    if (order == 32) return SmallResidentOrder32LiveEndFloats() + 3 * 128 + 32;
    const int32_t capacity = SmallUbBatchWidth(order);
    if (capacity == 0) return 0;
    // Order24 resident B panels must also hold the colsPad=32 rectangle.
    const int32_t worksetColumns = order == 24 ? 32 : order;
    const int32_t worksetEnd = 4 * capacity * order * worksetColumns;
    const int32_t pivotStride = ((order / 2 + 7) / 8) * 8;
    const int32_t angleStride = capacity * pivotStride;
    const int32_t maskFloats = 3 * capacity * 64 / 4;
    const int32_t mapStart = worksetEnd + 5632 + 16 * angleStride + maskFloats;
    // Three 1024-word index maps, three 16-word coefficient maps, and the
    // 128-byte identity mask end at mapStart + 3152 floats.
    return mapStart + 3152;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallSort32UbRequiredFloats(
    int32_t order, int32_t repeatTimes)
{
    const SmallSort32WorkspaceLayout workspace = SmallSort32Workspace(repeatTimes);
    return workspace.totalFloats == 0 ? 0 :
        SmallSort32ScratchStartFloats(order) + workspace.totalFloats;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder24RequiredFloats()
{
    const int32_t tailWidth = SmallResidentTailWidth(24);
    const int32_t qPanelScratchFloats =
        2 * SmallResidentQPanelFloats(24, tailWidth);
    const int32_t finalizeScratchFloats = 24 * tailWidth * 32;
    const int32_t scratchFloats = qPanelScratchFloats > finalizeScratchFloats
        ? qPanelScratchFloats : finalizeScratchFloats;
    return SmallSort32ScratchStartFloats(24) +
        scratchFloats + 24 * 24 * tailWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder16CoefficientPanelStartFloats()
{
    return 40496;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder16CoefficientPanelFloats(
    int32_t colsPad)
{
    return colsPad >= 8 && colsPad <= 32 && colsPad % 8 == 0
        ? 8 * SmallResidentTailWidth(16) * colsPad : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder16NormCacheStartFloats()
{
    // sinB starts at 16384 and needs the largest padded 16x32 panel; the
    // norm cache then occupies 4 * 128 floats before the broadcast workspace.
    return 16384 + SmallResidentOrder16CoefficientPanelFloats(32);
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder16BroadcastStartFloats()
{
    return 16384 + 5120;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentOrder16NormCacheFloats()
{
    return 4 * 128;
}

// Order8 solve phases use these half-open float ranges in a 184 KiB UB.
// Initialization may reuse the dead B panels for its Sort32 workspace.
struct SmallResidentOrder8Workspace {
    SmallFloatRange b0, b1, q0, q1, dot, cosQ, sinQ, scales;
};
BATCHED_GESVDJ_INLINE constexpr SmallResidentOrder8Workspace SmallResidentOrder8Layout()
{
    return {{22832, 26928}, {26928, 31024}, {31024, 33072}, {33072, 35120},
        {35120, 39216}, {39216, 40240}, {40240, 41264}, {41264, 41296}};
}
BATCHED_GESVDJ_INLINE constexpr bool SmallResidentOrder8LayoutFitsUb()
{
    const auto l = SmallResidentOrder8Layout();
    const SmallFloatRange ranges[] = {l.b0, l.b1, l.q0, l.q1, l.dot, l.cosQ, l.sinQ, l.scales};
    for (int i = 0; i < 8; ++i) {
        if (ranges[i].begin % 8 || ranges[i].end > 184 * 1024 / 4 ||
            ranges[i].begin >= ranges[i].end) return false;
        for (int j = 0; j < i; ++j)
            if (ranges[i].begin < ranges[j].end && ranges[j].begin < ranges[i].end) return false;
    }
    // G <=4096; resident row-major Q <=2048 at [4096,6144).
    // Initialization's sorted B can extend to8192; tmp begins at8192.
    // Angle fields/maps end below the solve panels, and coefficient B
    // planes occupy [9216,11264) and [11264,13312).
    return 4096 + 2048 <= 8192 && 4096 + 16 * 8 * 32 <= 8192 &&
        SmallSort32ScratchStartFloats(8) + SmallSort32Workspace(32).totalFloats <= l.b1.end &&
        l.b0.end - l.b0.begin >= 2 * 4 * 16 * 32 &&
        l.q0.end - l.q0.begin >= 2 * 4 * 32 * 8 &&
        l.cosQ.end - l.cosQ.begin >= 4 * 32 * 8;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallResidentDirectScaleStartFloats(
    int32_t gramOrder)
{
    return gramOrder == 8 ? SmallResidentOrder8Layout().scales.begin :
        gramOrder == 16 ? SmallResidentOrder16CoefficientPanelStartFloats() +
            SmallResidentOrder16CoefficientPanelFloats(32) :
        gramOrder == 24 ? SmallResidentOrder24RequiredFloats() :
        gramOrder == 32 ? SmallSort32UbRequiredFloats(32,
            SmallResidentTailWidth(32)) : 0;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallDirectResidentWorkerFirst(int32_t worker)
{
    return worker >= 0 && worker < kSmallProfileAivEndpoints
        ? worker / 2 + (worker & 1) * 20 : -1;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallDirectResidentMatrix(
    int32_t base, int32_t lane, int32_t batch)
{
    if (base < 0 || lane < 0 || lane >= kSmallProfileAivEndpoints || batch < 1)
        return -1;
    const int32_t matrix = base + 40 * lane;
    return matrix < batch ? matrix : -1;
}

BATCHED_GESVDJ_INLINE constexpr uint32_t SmallResidentGatherLaneOffsetBytes(
    int32_t residentCount, int32_t lane, int32_t column)
{
    if (residentCount < 1 || residentCount > 8 || lane < 0 || lane >= 8 ||
        column < 0 || column >= 32) return 0;
    const int32_t sourceLane = lane < residentCount ? lane : 0;
    return static_cast<uint32_t>((sourceLane * 32 + column) * sizeof(float));
}

BATCHED_GESVDJ_INLINE constexpr bool SmallResidentLaneParticipates(int32_t lane,
    int32_t residentCount, bool completed)
{
    return lane >= 0 && lane < residentCount && !completed;
}

BATCHED_GESVDJ_INLINE constexpr int32_t ResidentTailChunkCount(int32_t items, int32_t chunkWidth)
{
    return items <= 0 || chunkWidth <= 0 ? 0 : (items + chunkWidth - 1) / chunkWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t ResidentTailChunkSize(int32_t items, int32_t chunkWidth,
    int32_t chunkIndex)
{
    if (items <= 0 || chunkWidth <= 0 || chunkIndex < 0) return 0;
    const int32_t offset = chunkIndex * chunkWidth;
    if (offset >= items) return 0;
    const int32_t remaining = items - offset;
    return remaining < chunkWidth ? remaining : chunkWidth;
}

BATCHED_GESVDJ_INLINE constexpr int32_t SmallGramPreludeSweepTarget(int32_t gramOrder)
{
    return gramOrder == 32 ? 4 : 0;
}

// Diagnostic overrides: route 1=direct, 2=queue; zero selects the measured
// default. Both engines must evaluate this exact predicate before any work.
BATCHED_GESVDJ_INLINE constexpr bool SmallUseResidentDirect(int32_t order,
    int32_t batch, int32_t order32Route = 0)
{
    if (order == 32) return order32Route == 1 ||
        (order32Route == 0 && batch <= 128);
    return SmallGramPreludeSweepTarget(order) == 0;
}

// The order-8 path retains its three-sweep minimum. Order32 uses a short
// queue-driven AIV Gram / AIC apply prelude before switching to Resident Tail;
// orders 16/24 still start directly in the resident path.
BATCHED_GESVDJ_INLINE constexpr int32_t SmallQueueGramSweepCount(int32_t,
    int32_t gramOrder, int32_t completedSweeps, int32_t maxSweeps, bool)
{
    const int32_t remaining = SmallGramPreludeSweepTarget(gramOrder) - completedSweeps;
    const int32_t sweepBudget = maxSweeps - completedSweeps;
    if (remaining <= 0 || sweepBudget <= 0 || SmallUbBatchWidth(gramOrder) == 0) return 0;
    return remaining < sweepBudget ? remaining : sweepBudget;
}

BATCHED_GESVDJ_INLINE constexpr bool ShouldEnterResidentTail(int32_t,
    int32_t gramOrder, int32_t sweep, int32_t maxSweeps)
{
    const int32_t completed = sweep + 1;
    return SmallGramPreludeSweepTarget(gramOrder) > 0 && sweep >= 0 &&
        maxSweeps > completed && completed >= SmallGramPreludeSweepTarget(gramOrder);
}

BATCHED_GESVDJ_INLINE constexpr SmallQueueAction SmallQueueActionForResult(int32_t,
    int32_t gramOrder, bool, int32_t completedSweeps, int32_t maxSweeps)
{
    const int32_t completed = completedSweeps + 1;
    if (completed >= maxSweeps) return SmallQueueAction::ApplyAndFinalize;
    if (ShouldEnterResidentTail(0, gramOrder, completedSweeps, maxSweeps))
        return SmallQueueAction::ApplyAndResidentTail;
    return SmallQueueAction::ApplyAndRequeue;
}

}  // namespace batched_gesvdj

#undef BATCHED_GESVDJ_INLINE
