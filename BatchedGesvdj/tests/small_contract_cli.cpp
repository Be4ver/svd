#include "small_task_queue.hpp"

#include <cassert>
#include <cstdint>
#include <initializer_list>
#include <vector>

int main() {
    using namespace batched_gesvdj;

    assert(SmallResidentPaddedWidth(32, 1) == 1);
    assert(SmallResidentPaddedWidth(32, 2) == 4);
    assert(SmallResidentPaddedWidth(32, 3) == 4);
    assert(SmallResidentPaddedWidth(32, 4) == 4);
    assert(SmallResidentPaddedWidth(32, 5) == 8);
    assert(SmallResidentPaddedWidth(32, 8) == 8);
    for (int order : {16, 24}) {
        assert(SmallResidentPaddedWidth(order, 1) == 1);
        for (int count : {2, 3, 4}) assert(SmallResidentPaddedWidth(order, count) == 4);
        for (int count : {5, 7, 8}) assert(SmallResidentPaddedWidth(order, count) == 8);
    }
    assert(SmallResidentPanelFloats(16, 1, 16) == 128);
    assert(SmallResidentPanelFloats(24, 1, 24) == 288);
    assert(SmallResidentPanelFloats(16, 4, 16) == 512);
    assert(SmallResidentPanelFloats(24, 4, 24) == 1152);
    assert(SmallResidentPaddedWidth(32, 2, 1) == 2);
    assert(SmallUseResidentDirect(32, 64));
    assert(SmallUseResidentDirect(32, 128));
    assert(!SmallUseResidentDirect(32, 256));
    assert(SmallUseResidentDirect(32, 4096, 1));
    assert(!SmallUseResidentDirect(32, 64, 2));
    assert(SmallUseResidentDirect(16, 4096));
    assert(SmallUseResidentDirect(8, 64));
    for (int width : {2, 4, 8}) {
        constexpr int pairs = 16;
        const int field = pairs * width;
        for (int lane = 0; lane < width; ++lane) {
            assert(SmallResidentNormRingSourceIndex(pairs, width, field, lane) == lane);
            assert(SmallResidentNormRingSourceIndex(pairs, width, field,
                field + lane) == width + lane);
            for (int pair = 1; pair < pairs - 1; ++pair)
                assert(SmallResidentNormRingSourceIndex(pairs, width, field,
                    pair * width + lane) == (pair + 1) * width + lane);
            assert(SmallResidentNormRingSourceIndex(pairs, width, field,
                (pairs - 1) * width + lane) == field + (pairs - 1) * width + lane);
            for (int pair = 1; pair < pairs; ++pair)
                assert(SmallResidentNormRingSourceIndex(pairs, width, field,
                    field + pair * width + lane) == field + (pair - 1) * width + lane);
        }
    }
    // Order24 stores 48 valid pivots in each 64-float angle field. The
    // V source starts at 64, while output V indices start at 48.
    for (int lane = 0; lane < 4; ++lane) {
        assert(SmallResidentNormRingSourceIndex(12, 4, 64, lane) == lane);
        assert(SmallResidentNormRingSourceIndex(12, 4, 64, 48 + lane) == 4 + lane);
        assert(SmallResidentNormRingSourceIndex(12, 4, 64, 44 + lane) == 108 + lane);
        for (int pair = 1; pair < 11; ++pair)
            assert(SmallResidentNormRingSourceIndex(12, 4, 64,
                pair * 4 + lane) == (pair + 1) * 4 + lane);
        for (int pair = 1; pair < 12; ++pair)
            assert(SmallResidentNormRingSourceIndex(12, 4, 64,
                48 + pair * 4 + lane) == 64 + (pair - 1) * 4 + lane);
    }
    assert(SmallResidentNormRingSourceIndex(12, 4, 47, 0) == -1);
    assert(SmallResidentNormRingSourceIndex(12, 4, 64, 96) == -1);

    // These regions survive across queue Gram / resident Q / sort transitions.
    // Sorting and persistent angle indices cannot alias a live Q panel.
    assert(SmallSort32ScratchStartFloats(32) >= SmallResidentOrder32LiveEndFloats());
    assert(SmallSort32UbRequiredFloats(32, 8) <= 184 * 1024 / 4);

    assert(SmallGramOrderForRows(1) == 8);
    assert(SmallGramOrderForRows(8) == 8);
    assert(SmallGramOrderForRows(9) == 16);
    assert(SmallGramOrderForRows(16) == 16);
    assert(SmallGramOrderForRows(17) == 24);
    assert(SmallGramOrderForRows(24) == 24);
    assert(SmallGramOrderForRows(25) == 32);
    assert(SmallGramOrderForRows(32) == 32);
    assert(SmallGramOrderForRows(0) == 0);
    assert(SmallGramOrderForRows(33) == 0);

    assert(SmallUbBatchWidth(8) == 32);
    assert(SmallUbBatchWidth(16) == 16);
    assert(SmallUbBatchWidth(24) == 8);
    assert(SmallUbBatchWidth(32) == 8);
    assert(SmallResidentTailWidth(8) == 16);
    assert(SmallResidentTailWidth(16) == 16);
    assert(SmallResidentTailWidth(24) == 8);
    assert(SmallResidentTailWidth(32) == 8);
    assert(SmallResidentRowReorderSweepSupported(24, 1));
    assert(SmallResidentRowReorderSweepSupported(24, 2));
    assert(SmallResidentRowReorderSweepSupported(32, 1));
    assert(SmallResidentRowReorderSweepSupported(32, 2));
    assert(!SmallResidentRowReorderSweepSupported(16, 1));
    assert(!SmallResidentRowReorderSweepSupported(32, 0));
    assert(!SmallResidentRowReorderSweepSupported(24, 3));
    assert(SmallUbBatchWidth(7) == 0);
    assert(SmallUbBatchWidth(64) == 0);
    assert(SmallQueueInitialState(8) == kQueueTailReady);
    assert(SmallQueueInitialState(16) == kQueueTailReady);
    assert(SmallQueueInitialState(32) == kQueueGramReady);
    assert(SmallQueueInitialState(8, 0) == kQueueTailReady);
    assert(SmallQueueInitialState(16, 0) == kQueueTailReady);
    assert(SmallQueueInitialState(16, 1) == kQueueGramReady);
    assert(SmallQueueInitialState(32, 0) == kQueueTailReady);
    assert(SmallQueueInitialState(32, 5) == kQueueGramReady);
    assert(SmallQueueInitialState(24) == kQueueTailReady);
    assert(SmallGramPreludeSweepTarget(24) == 0);
    assert(SmallGramPreludeSweepTarget(32) == 4);

    assert(SmallPaddedCols(1) == 8);
    assert(SmallPaddedCols(8) == 8);
    assert(SmallPaddedCols(9) == 16);
    assert(SmallPaddedCols(16) == 16);
    assert(SmallPaddedCols(17) == 24);
    assert(SmallPaddedCols(24) == 24);
    assert(SmallPaddedCols(25) == 32);
    assert(SmallPaddedCols(32) == 32);
    assert(SmallPaddedCols(0) == 0);
    assert(SmallPaddedCols(33) == 0);
    for (const int32_t width : {8, 16, 24, 32}) {
        assert(SmallBrcbDestinationBlockStride(width) == width / 8);
        assert(SmallBrcbDestinationRepeatStrideBlocks(width) == width);
    }
    assert(SmallBrcbDestinationBlockStride(7) == 0);
    assert(SmallBrcbDestinationRepeatStrideBlocks(40) == 0);
    assert(SmallResidentPanelFloats(24, 8, 32) == 3072);
    assert(SmallResidentPanelFloats(24, 8, 24) == 2304);
    assert(SmallResidentQPanelFloats(24, 8) == 2304);
    assert(SmallResidentPanelFloats(32, 8, 24) == 3072);
    assert(SmallResidentQPanelFloats(32, 8) == 4096);
    assert(2 * SmallResidentQPanelFloats(24, 8) == 4608);
    assert(2 * SmallResidentQPanelFloats(24, 8) ==
        24 * SmallResidentTailWidth(24) * 24);
    assert(SmallResidentOrder24RequiredFloats() == 46544);
    assert(SmallResidentOrder24RequiredFloats() <=
        184 * 1024 / static_cast<int32_t>(sizeof(float)));
    assert(SmallResidentOrder32QPanelBufferStartFloats() == 33792);
    assert(SmallResidentOrder32QPanelBufferFloats() == 8192);
    for (const int32_t order : {8, 16, 24, 32}) {
        const int32_t scaleStart = SmallResidentDirectScaleStartFloats(order);
        const int32_t scaleCount = SmallResidentTailWidth(order);
        assert(scaleStart >= 0 && scaleStart % 8 == 0);
        assert(scaleStart + scaleCount <= 184 * 1024 / static_cast<int32_t>(sizeof(float)));
        if (order == 32) {
            assert(scaleStart >= SmallSort32ScratchStartFloats(32) +
                SmallSort32Workspace(SmallResidentTailWidth(32)).totalFloats);
        }
    }
    // Order16's B coefficients expand across [8 pivot pairs x 16 lanes x
    // colsPad]. Rectangular colsPad=32 needs 4,096 floats before the retained
    // direct scales can begin.
    assert(SmallResidentDirectScaleStartFloats(16) >= 40496 + 128 * 32);
    assert(SmallResidentOrder16CoefficientPanelStartFloats() == 40496);
    assert(SmallResidentOrder16CoefficientPanelFloats(16) == 2048);
    assert(SmallResidentOrder16CoefficientPanelFloats(32) == 4096);
    for (const int32_t colsPad : {8, 16, 24, 32})
        assert(SmallResidentDirectScaleStartFloats(16) >=
            SmallResidentOrder16CoefficientPanelStartFloats() +
                SmallResidentOrder16CoefficientPanelFloats(colsPad));
    for (const int32_t batch : {1, 16, 256, 1024, 4096, 65536}) {
        std::vector<uint8_t> seen(static_cast<size_t>(batch), 0);
        int32_t completed = 0;
        for (int32_t worker = 0; worker < 40; ++worker) {
            for (int32_t base = SmallDirectResidentWorkerFirst(worker);
                base < batch; base += 40 * SmallResidentTailWidth(32)) {
                for (int32_t lane = 0; lane < SmallResidentTailWidth(32); ++lane) {
                    const int32_t matrix = SmallDirectResidentMatrix(base, lane, batch);
                    if (matrix < 0) continue;
                    assert(!seen[static_cast<size_t>(matrix)]);
                    seen[static_cast<size_t>(matrix)] = 1;
                    ++completed;
                }
            }
        }
        assert(completed == batch);
        for (uint8_t value : seen) assert(value == 1);
    }
    assert(SmallResidentOrder32ParamsStartFloats() == 41984);
    assert(SmallResidentOrder32LiveEndFloats() == 44928);
    assert(SmallResidentOrder32QPanelBufferStartFloats() +
        SmallResidentOrder32QPanelBufferFloats() ==
        SmallResidentOrder32ParamsStartFloats());
    assert(SmallResidentOrder32LiveEndFloats() <=
        184 * 1024 / static_cast<int32_t>(sizeof(float)));

    // Each Sort32 repeat consumes 32 keys and indices, emits 32 8-byte
    // records, then Extract writes 32 keys and 32 indices.
    assert(kSmallSort32Width == 32);
    assert(kSmallSort32OutputWords == 64);
    assert(kSmallRowSortPaddingKey == -1.0f);
    assert(kSmallSort32FillKey == -2.0f);
    for (const int32_t order : {8, 16, 32}) {
        const int32_t width = SmallResidentTailWidth(order);
        assert(SmallSort32ScratchStartFloats(order) % 8 == 0);
        assert(SmallSort32UbRequiredFloats(order, width) <= 184 * 1024 / 4);
        for (int32_t count = 1; count <= width; ++count) {
            const SmallSort32WorkspaceLayout layout = SmallSort32Workspace(count);
            assert(layout.keyOffsetFloats == 0);
            assert(layout.inputIndexOffsetFloats == count * 32);
            assert(layout.sortedOffsetFloats == count * 64);
            assert(layout.valueOffsetFloats == count * 128);
            assert(layout.sortedIndexOffsetFloats == count * 160);
            assert(layout.totalFloats == count * 192);
            assert(layout.keyOffsetFloats % 8 == 0);
            assert(layout.inputIndexOffsetFloats % 8 == 0);
            assert(layout.sortedOffsetFloats % 8 == 0);
            assert(layout.valueOffsetFloats % 8 == 0);
            assert(layout.sortedIndexOffsetFloats % 8 == 0);
            assert(SmallRowSortSlotClass(0, 3, order) == 0);
            assert(SmallRowSortSlotClass(2, 3, order) == 0);
            assert(SmallRowSortSlotClass(3, 3, order) == 1);
            if (order < 32) assert(SmallRowSortSlotClass(order, 3, order) == 2);
        }
    }
    assert(SmallSort32ScratchStartFloats(8) == 22608);
    assert(SmallSort32ScratchStartFloats(16) == 27984);
    assert(SmallSort32ScratchStartFloats(24) == 35792);
    assert(SmallSort32ScratchStartFloats(32) == 45344);
    assert(SmallSort32UbRequiredFloats(8, 16) == 25680);
    assert(SmallSort32UbRequiredFloats(16, 16) == 31056);
    assert(SmallSort32UbRequiredFloats(24, 8) == 37328);
    assert(SmallSort32UbRequiredFloats(32, 8) == 46880);
    assert(SmallSort32Workspace(0).totalFloats == 0);
    assert(SmallSort32Workspace(32).totalFloats == 32 * 192);
    assert(SmallSort32Workspace(33).totalFloats == 0);
    assert(SmallRowSortSlotClass(-1, 3, 8) == 3);
    assert(SmallRowSortSlotClass(32, 3, 8) == 3);
    assert(SmallResidentOrder24RequiredFloats() == 46544);
    assert(SmallResidentPanelFloats(24, 8, 32) == 3072);
    assert(SmallResidentPanelFloats(24, 8, 24) == 2304);
    assert(SmallResidentQPanelFloats(24, 8) == 2304);
    assert(2 * SmallResidentQPanelFloats(24, 8) == 4608);
    assert(SmallResidentOrder24RequiredFloats() ==
        SmallSort32ScratchStartFloats(24) + 24 * SmallResidentTailWidth(24) * 32 +
            24 * 24 * SmallResidentTailWidth(24));
    assert(SmallResidentPanelFloats(24, 16, 32) == 6144);
    assert(SmallResidentPanelFloats(24, 8, 31) == 0);

    // Matrix-major Gram batches use the full UB batch as a single repeat
    // group. Batch-tail counts retain the same per-matrix source stride.
    for (const int32_t order : {8, 16, 32}) {
        const int32_t width = SmallUbBatchWidth(order);
        assert(SmallGramBatchElements(order, 1) == order * order);
        assert(SmallGramBatchElements(order, width) == width * order * order);
        assert(SmallGramRepeatStrideBlocks(order) == order * order / 8);
        assert(SmallGramCoefficientRepeatStrideBlocks(order) == order * order / 16);
        assert(SmallGramGatherUsesPerMatrix(order) == (order == 32));
        assert(SmallBatchedGatherSourceOffsetBytes(0, order * order) == 0);
        assert(SmallBatchedGatherSourceOffsetBytes(1, order * order) ==
            order * order * static_cast<int32_t>(sizeof(float)));
        assert(SmallBatchedGatherSourceOffsetBytes(width - 1, order * order) ==
            (width - 1) * order * order * static_cast<int32_t>(sizeof(float)));
        assert(SmallGramBatchElements(order, width - 1) == (width - 1) * order * order);
        const int32_t groupWidth = SmallGramRotateRepeatGroupWidth(order);
        assert(groupWidth == (order == 8 ? 32 : order == 16 ? 16 : 8));
        if (order == 32) {
            assert(groupWidth * (order * order / 2) ==
                SmallGramCoefficientPlaneFloats(order));
        } else {
            assert(groupWidth * (order * order / 2) <=
                kSmallRotationCoefficientBufferFloats);
        }
        const int32_t groups = SmallGramRepeatGroupCount(width, order);
        assert(groups == (width + groupWidth - 1) / groupWidth);
        int32_t coveredMatrices = 0;
        for (int32_t group = 0; group < groups; ++group) {
            const int32_t groupSize = SmallGramRepeatGroupSize(width, group, order);
            assert(groupSize > 0 && groupSize <= groupWidth);
            coveredMatrices += groupSize;
        }
        assert(coveredMatrices == width);
        assert(SmallGramRepeatGroupSize(width, groups, order) == 0);
        for (int32_t count = 1; count <= width; ++count) {
            assert(SmallGramRepeatGroupCount(count, order) ==
                (count + groupWidth - 1) / groupWidth);
            assert(SmallGramRepeatGroupSize(count, 0, order) ==
                (count < groupWidth ? count : groupWidth));
        }
        const int32_t chunks = SmallGramRotateChunkCount(order);
        assert(chunks == ((order * order / 2 + 63) / 64));
        int32_t covered = 0;
        for (int32_t i = 0; i < chunks; ++i) {
            const int32_t chunk = SmallGramRotateChunkElements(order, i);
            assert(chunk > 0 && chunk <= kSmallVectorRepeatChunkElements);
            if (order == 32) assert(chunk % 8 == 0);
            covered += chunk;
        }
        assert(covered == order * order / 2);
        assert(SmallGramRotateChunkElements(order, chunks) == 0);
    }

    assert(!SmallGramGatherUsesPerMatrix(0));
    assert(!SmallGramGatherUsesPerMatrix(7));
    assert(!SmallGramGatherUsesPerMatrix(64));

    // Full-K coefficient planes and compact vector scratch used by the
    // order-32 Gram rotation.
    assert(SmallGramRotateFullRepeatWidth(8) == 32);
    assert(SmallGramRotateFullRepeatWidth(16) == 16);
    assert(SmallGramRotateFullRepeatWidth(32) == 8);
    assert(SmallGramRotateFullRepeatWidth(7) == 0);
    assert(SmallGramCoefficientPlaneFloats(32) == 4096);
    assert(2 * SmallGramCoefficientPlaneFloats(32) == 8192);
    assert(SmallGramCoefficientPlaneFloats(7) == 0);
    assert(SmallGramRotateChunkScratchFloats(32) == 512);
    assert(SmallGramRotateChunkScratchFloats(7) == 0);
    const auto cosRange = SmallGramCoefficientPlaneRange(32, 0);
    const auto sinRange = SmallGramCoefficientPlaneRange(32, 1);
    const auto scratchRange = SmallGramRotateScratchRange(32);
    assert(cosRange.begin == 0 && cosRange.end == 4096);
    assert(sinRange.begin == 4096 && sinRange.end == 8192);
    assert(scratchRange.begin == 0 && scratchRange.end == 512);
    assert(cosRange.end <= sinRange.begin);
    assert(sinRange.end <= SmallGramBatchElements(32, SmallUbBatchWidth(32)));
    assert(scratchRange.end <= SmallGramRotateFullRepeatWidth(32) *
        kSmallVectorRepeatChunkElements);
    assert(cosRange.begin % 8 == 0 && cosRange.end % 8 == 0);
    assert(sinRange.begin % 8 == 0 && sinRange.end % 8 == 0);
    assert(scratchRange.begin % 8 == 0 && scratchRange.end % 8 == 0);
    assert(SmallGramCoefficientPlaneRange(16, 0).end == 0);
    assert(SmallGramCoefficientPlaneRange(32, 2).end == 0);
    assert(SmallGramRotateScratchRange(16).end == 0);

    // A cyclic round-robin schedule covers every unordered pivot pair once.
    // Its mapping is based on Gram order, so partial matrix tails do not alter it.
    for (const int32_t order : {8, 16, 24, 32}) {
        const int32_t rounds = order - 1;
        const int32_t pairsPerRound = order / 2;
        bool seen[32][32] = {};
        for (int32_t round = 0; round < rounds; ++round) {
            bool rowUsed[32] = {};
            for (int32_t pairIndex = 0; pairIndex < pairsPerRound; ++pairIndex) {
                const auto pair = SmallCyclicPivotPairForRound(order, round, pairIndex);
                assert(pair.row0 >= 0 && pair.row0 < order);
                assert(pair.row1 >= 0 && pair.row1 < order);
                assert(pair.row0 != pair.row1);
                assert(!rowUsed[pair.row0] && !rowUsed[pair.row1]);
                rowUsed[pair.row0] = true;
                rowUsed[pair.row1] = true;
                const int32_t low = pair.row0 < pair.row1 ? pair.row0 : pair.row1;
                const int32_t high = pair.row0 < pair.row1 ? pair.row1 : pair.row0;
                assert(!seen[low][high]);
                seen[low][high] = true;
            }
            for (int32_t row = 0; row < order; ++row) assert(rowUsed[row]);
        }
        for (int32_t row0 = 0; row0 < order; ++row0) {
            for (int32_t row1 = row0 + 1; row1 < order; ++row1) assert(seen[row0][row1]);
        }
        assert(SmallCyclicPivotPairForRound(order, -1, 0).row0 == -1);
        assert(SmallCyclicPivotPairForRound(order, -1, 0).row1 == -1);
        assert(SmallCyclicPivotPairForRound(order, rounds, 0).row0 == -1);
        assert(SmallCyclicPivotPairForRound(order, 0, -1).row1 == -1);
        assert(SmallCyclicPivotPairForRound(order, 0, pairsPerRound).row0 == -1);
        assert(SmallCyclicPivotPairForRound(7, 0, 0).row1 == -1);
        // The mapping API has no resident-count input, so batch tails cannot
        // affect these row indices.
        const auto fixedMap = SmallCyclicPivotPairForRound(order, 3, 2);
        assert(fixedMap.row0 >= 0 && fixedMap.row1 >= 0);
    }

    // All supported orders enter Resident Tail directly; Order8 retains its
    // three-sweep minimum inside the direct path.
    for (const int32_t order : {8, 16, 24, 32}) {
        const int32_t target = order == 32 ? 4 : 0;
        assert(SmallGramPreludeSweepTarget(order) == target);
        if (target == 0) {
            assert(SmallQueueInitialState(order) == kQueueTailReady);
            assert(SmallQueueInitialState(order, 0) == kQueueTailReady);
            if (order == 8)
                assert(SmallQueueInitialState(order, 1) == kQueueTailReady);
            else
                assert(SmallQueueInitialState(order, 1) == kQueueGramReady);
            assert(SmallQueueGramSweepCount(0, order, 0, 100, false) == 0);
            assert(SmallQueueGramSweepCount(999, order, 0, 10, false) == 0);
            assert(!ShouldEnterResidentTail(0, order, 0, 100));
            continue;
        }
        assert(SmallQueueGramSweepCount(0, order, 0, 100, false) == target);
        assert(SmallQueueGramSweepCount(999, order, 0, 10, false) == target);
        assert(SmallQueueGramSweepCount(0, order, target - 1, 10, false) == 1);
        assert(SmallQueueGramSweepCount(999, order, 2, 10, true) ==
            (target > 2 ? target - 2 : 0));
        assert(SmallQueueGramSweepCount(0, order, 0, target - 1, false) == target - 1);
        assert(SmallQueueGramSweepCount(0, order, 10, 10, false) == 0);
        assert(!ShouldEnterResidentTail(0, order, target - 2, 100));
        assert(ShouldEnterResidentTail(0, order, target - 1, 100));
        assert(ShouldEnterResidentTail(999, order, target - 1, 100));
        assert(!ShouldEnterResidentTail(999, order, target - 1, target));
        assert(SmallQueueActionForResult(0, order, false, target - 2, 100) ==
            SmallQueueAction::ApplyAndRequeue);
        assert(SmallQueueActionForResult(0, order, false, target - 1, 100) ==
            SmallQueueAction::ApplyAndResidentTail);
        assert(SmallQueueActionForResult(999, order, false, target - 1, 100) ==
            SmallQueueAction::ApplyAndResidentTail);
        assert(SmallQueueActionForResult(0, order, false, target - 2, target - 1) ==
            SmallQueueAction::ApplyAndFinalize);
        const int32_t sharedBatchCount = SmallQueueGramSweepCount(0, order,
            target - 2, 100, false);
        assert(sharedBatchCount == 2);
        // Queue members with different sweep progress receive the same AIV
        // batch work, then the AIC routes each member by its own fixed count.
        assert(SmallQueueActionForResult(0, order, false,
            (target - 2) + sharedBatchCount - 1, 100) ==
            SmallQueueAction::ApplyAndResidentTail);
        assert(SmallQueueActionForResult(0, order, false,
            sharedBatchCount - 1, 100) == SmallQueueAction::ApplyAndRequeue);
    }

    // Initialization loads all logical input rows in one padded copy while
    // placing each row at the fixed 32-float UB stride.
    for (int32_t rows = 1; rows <= 32; ++rows) {
        for (int32_t cols = 1; cols <= 32; ++cols) {
            const int32_t colsPad = SmallPaddedCols(cols);
            const auto layout = SmallInitializeRowCopyLayout(rows, cols, colsPad);
            const int32_t alignedCols = ((cols + 7) / 8) * 8;
            assert(layout.blockCount == rows);
            assert(layout.blockBytes == static_cast<uint32_t>(cols * sizeof(float)));
            assert(layout.sourceStrideBlocks == 0);
            assert(layout.destinationStrideBlocks == static_cast<uint32_t>((colsPad - alignedCols) / 8));
            assert(layout.rightPadding == static_cast<uint8_t>((8 - cols % 8) % 8));
        }
    }

    // Each final output row uses one aligned UB source and an explicit byte
    // count; compact GM rows may have any width from 1 through 32.
    for (int32_t rows = 1; rows <= 32; ++rows) {
        const int32_t order = SmallGramOrderForRows(rows);
        assert(SmallFinalizeScratchFloats(order) <= SmallUbBatchWidth(order) * order * order);
        for (int32_t cols = 1; cols <= 32; ++cols) {
            const auto b = SmallFinalizeRowCopyLayout(cols);
            assert(b.blockCount == 1);
            assert(b.blockBytes == static_cast<uint32_t>(cols * sizeof(float)));
            assert(b.sourceStrideBytes == 0);
            assert(b.destinationStrideBytes == 0);
        }
        const auto q = SmallFinalizeRowCopyLayout(rows);
        assert(q.blockCount == 1);
        assert(q.blockBytes == static_cast<uint32_t>(rows * sizeof(float)));
        assert(q.sourceStrideBytes == 0);
        assert(q.destinationStrideBytes == 0);
    }

    assert(SmallResidentTailWidth(8) * 8 * (32 + 8) <= 4 * 32 * 8 * 8);
    assert(SmallResidentTailWidth(16) * 16 * (32 + 16) <= 4 * 16 * 16 * 16);
    assert(SmallResidentTailWidth(32) * 32 * (32 + 32) <= 4 * 8 * 32 * 32);

    // A lane has one full UB batch and a one-item tail at the next head.
    for (const int32_t width : {32, 16, 8}) {
        const int32_t depth = 2 * width + 1;
        assert(SmallQueueIsBatchHead(0, width));
        assert(SmallQueueBatchCount(0, depth, width) == width);
        const int32_t tailHead = 2 * width;
        assert(SmallQueueIsBatchHead(tailHead, width));
        assert(SmallQueueBatchCount(tailHead, depth, width) == 1);
        assert(!SmallQueueIsBatchHead(2, width));
        assert(SmallQueueBatchSlot(0, width - 1) == 2 * (width - 1));
        assert(SmallQueueBatchSlot(tailHead, 0) == tailHead);
    }

    // Resident-tail chunks can be smaller than K after a mixed convergence batch.
    assert(ResidentTailChunkCount(1, 16) == 1);
    assert(ResidentTailChunkCount(16, 16) == 1);
    assert(ResidentTailChunkCount(17, 16) == 2);
    assert(ResidentTailChunkSize(17, 16, 0) == 16);
    assert(ResidentTailChunkSize(17, 16, 1) == 1);
    assert(ResidentTailChunkCount(0, 16) == 0);
    for (int32_t residentCount = 1; residentCount <= 8; ++residentCount) {
        for (int32_t lane = 0; lane < 8; ++lane) {
            assert(SmallResidentLaneParticipates(lane, residentCount, false) ==
                (lane < residentCount));
            assert(!SmallResidentLaneParticipates(lane, residentCount, true));
        }
    }
    assert(!SmallResidentLaneParticipates(-1, 1, false));
    for (int32_t residentCount : {1, 7, 8}) {
        for (int32_t lane = 0; lane < 8; ++lane) {
            const int32_t sourceLane = lane < residentCount ? lane : 0;
            assert(SmallResidentGatherLaneOffsetBytes(residentCount, lane, 0) ==
                static_cast<uint32_t>(sourceLane * 32 * sizeof(float)));
            assert(SmallResidentGatherLaneOffsetBytes(residentCount, lane, 31) ==
                static_cast<uint32_t>((sourceLane * 32 + 31) * sizeof(float)));
        }
    }

    // Literal offsets pin the table encoding independently of the helper formula.
    assert(SmallResidentGatherLaneOffsetBytes(1, 0, 0) == 0);
    assert(SmallResidentGatherLaneOffsetBytes(1, 0, 31) == 124);
    assert(SmallResidentGatherLaneOffsetBytes(1, 7, 31) == 124);
    assert(SmallResidentGatherLaneOffsetBytes(7, 6, 31) == 892);
    assert(SmallResidentGatherLaneOffsetBytes(7, 7, 0) == 0);
    assert(SmallResidentGatherLaneOffsetBytes(7, 7, 31) == 124);
    assert(SmallResidentGatherLaneOffsetBytes(8, 1, 0) == 128);
    assert(SmallResidentGatherLaneOffsetBytes(8, 7, 31) == 1020);
    assert(SmallResidentGatherLaneOffsetBytes(0, 0, 0) == 0);
    assert(SmallResidentGatherLaneOffsetBytes(9, 0, 0) == 0);
    assert(SmallResidentGatherLaneOffsetBytes(1, -1, 0) == 0);
    assert(SmallResidentGatherLaneOffsetBytes(1, 8, 0) == 0);
    assert(SmallResidentGatherLaneOffsetBytes(1, 0, -1) == 0);
    assert(SmallResidentGatherLaneOffsetBytes(1, 0, 32) == 0);

    const uint64_t profileWords[8] = { 11, 22, 33, 44, 55, 66, 77, 0 };
    const SmallEndpointCycles endpointCycles = DecodeSmallEndpointCycles(profileWords);
    assert(endpointCycles.aicGram == 11);
    assert(endpointCycles.aicApply == 22);
    assert(endpointCycles.aivGram == 33);
    assert(endpointCycles.aivResident == 44);
    assert(endpointCycles.aivEmptyQueue == 55);
    assert(endpointCycles.aivPreparation == 66);
    assert(endpointCycles.aivFinalization == 77);
    assert(SmallAivProfileLine(0) == 0);
    assert(SmallAivProfileLine(39) == 39);
    assert(SmallAicProfileLine(0) == 40);
    assert(SmallAicProfileLine(19) == 59);
    assert(SmallAivProfileLine(-1) == -1);
    assert(SmallAivProfileLine(40) == -1);
    assert(SmallAicProfileLine(-1) == -1);
    assert(SmallAicProfileLine(20) == -1);

    // Descriptor words use a literal 64-byte line with mailbox followed by payload.
    const int64_t descriptorWords[8] = { 6, 0x102030405LL, 17, 23, 1, 29, 3, 31 };
    const SmallQueueDescriptor descriptor = DecodeSmallQueueDescriptor(descriptorWords);
    assert(descriptor.mailbox == 6);
    assert(descriptor.entry.ticket == 0x102030405LL);
    assert(descriptor.entry.matrix == 17);
    assert(descriptor.entry.sweep == 23);
    assert(descriptor.entry.lane == 1);
    assert(descriptor.entry.activeRotations == 29);
    assert(descriptor.entry.state == 3);
    assert(descriptor.entry.sweepsProcessed == 31);

}
