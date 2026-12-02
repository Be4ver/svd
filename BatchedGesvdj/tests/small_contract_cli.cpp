#include "small_task_queue.hpp"

#include <cassert>
#include <cstdint>
#include <initializer_list>

int main() {
    using namespace batched_gesvdj;

    assert(SmallGramOrderForRows(1) == 8);
    assert(SmallGramOrderForRows(8) == 8);
    assert(SmallGramOrderForRows(9) == 16);
    assert(SmallGramOrderForRows(16) == 16);
    assert(SmallGramOrderForRows(17) == 32);
    assert(SmallGramOrderForRows(32) == 32);
    assert(SmallGramOrderForRows(0) == 0);
    assert(SmallGramOrderForRows(33) == 0);

    assert(SmallUbBatchWidth(8) == 32);
    assert(SmallUbBatchWidth(16) == 16);
    assert(SmallUbBatchWidth(32) == 8);
    assert(SmallResidentTailWidth(8) == 16);
    assert(SmallResidentTailWidth(16) == 16);
    assert(SmallResidentTailWidth(32) == 8);
    assert(SmallUbBatchWidth(7) == 0);
    assert(SmallUbBatchWidth(64) == 0);
    assert(SmallQueueInitialState(8) == kQueueTailReady);
    assert(SmallQueueInitialState(16) == kQueueGramReady);
    assert(SmallQueueInitialState(32) == kQueueGramReady);

    // Matrix-major Gram batches use the full UB batch as a single repeat
    // group. Batch-tail counts retain the same per-matrix source stride.
    for (const int32_t order : {8, 16, 32}) {
        const int32_t width = SmallUbBatchWidth(order);
        assert(SmallGramBatchElements(order, 1) == order * order);
        assert(SmallGramBatchElements(order, width) == width * order * order);
        assert(SmallGramRepeatStrideBlocks(order) == order * order / 8);
        assert(SmallGramCoefficientRepeatStrideBlocks(order) == order * order / 16);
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
    for (const int32_t order : {8, 16, 32}) {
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

    // Restore the prior Gram prelude counts: 3/4/5 for order 8/16/32.
    for (const int32_t order : {8, 16, 32}) {
        const int32_t target = order == 8 ? 3 : order == 16 ? 4 : 5;
        assert(SmallGramPreludeSweepTarget(order) == target);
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
