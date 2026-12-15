#include <cassert>
#include "pair_version_cache.hpp"

int main() {
    using blocked_jacobi::CanSkipUnchangedPair;
    using blocked_jacobi::PairCheckMode;
    assert(PairCheckMode(0) == 1);
    assert(PairCheckMode(1) == 2);
    assert(!CanSkipUnchangedPair(0, 1, 2, 7, 7, 9, 9));
    assert(!CanSkipUnchangedPair(4, 0, 2, 7, 7, 9, 9));
    assert(CanSkipUnchangedPair(4, 0, 1, 7, 7, 9, 9));
    assert(CanSkipUnchangedPair(4, 3, 2, 7, 7, 9, 9));
    assert(!CanSkipUnchangedPair(4, 3, 2, 7, 6, 9, 9));
    assert(!CanSkipUnchangedPair(4, 3, 2, 7, 7, 10, 9));

    using blocked_jacobi::PairCacheWorkspaceLayout;
    assert(PairCacheWorkspaceLayout::CoreLines(40, 128, 0) == 417);
    assert(PairCacheWorkspaceLayout::PairCacheLines(128) == 49280);
    assert(PairCacheWorkspaceLayout::SkipStatsBaseLine(40, 128, 0) == 49697);
    assert(PairCacheWorkspaceLayout::TotalLines(40, 128, 0, true, 60) == 52097);
    assert(PairCacheWorkspaceLayout::TotalLines(40, 128, 0, false, 60) == 417);
    assert(PairCacheWorkspaceLayout::CoreLines(40, 8, 6) == 222);
    assert(PairCacheWorkspaceLayout::SkipStatsLine(49697, 40, 39, 12) == 50216);
}
