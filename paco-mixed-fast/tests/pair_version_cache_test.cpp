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

    using namespace blocked_jacobi;
    static_assert(PairCheckIndex(0,1)==0 && PairCheckIndex(127,126)==8127);
    static_assert(PairCheckIndex(22,74)==PairCheckIndex(74,22));
    static_assert(!CanSkipStampedPair(1,0,0,0,0));
    static_assert(!CanSkipStampedPair(0,0,PairCheckStamp(0,0),0,0));
    static_assert(CanSkipStampedPair(1,0,PairCheckStamp(0,0),0,0));
    static_assert(CanSkipStampedPair(5,3,PairCheckStamp(1,9),1,9));
    static_assert(!CanSkipStampedPair(5,0,PairCheckStamp(1,9),1,9));
    static_assert(!CanSkipStampedPair(5,2,PairCheckStamp(1,9),1,10));
    static_assert(!CanSkipStampedPair(5,2,PairCheckStamp(1,9),10,9));
    constexpr int64_t t=kSkipGramTag-1;
    static_assert(ApplyRequestValue(t,true,false)==t && ApplyRequestValue(t,false,false)==-t);
    static_assert(!SkipsGramMailbox(0) && !SkipsGramMailbox(t) && !SkipsGramMailbox(-t));
    static_assert(ApplyRequestToken(-t)==t && ApplyRequestToken(0)==0);
    static_assert(ApplyRequestToken(ApplyRequestValue(t,false,true))==t);
    static_assert(SkipsGramMailbox(ApplyRequestValue(t,false,true))==bool(SVD_FUSED_SKIP));

    static_assert(UseRowGenerations(true,256,200)==kRowGenerations);
    static_assert(!UseRowGenerations(false,250,200));
    static_assert(!UseRowGenerations(true,258,200));
    static_assert(!UseRowGenerations(true,256,201));
    static_assert(RowEpoch(102200)==102200); // maximum legacy 512-block version
    constexpr int64_t legacy=200LL*512*511*1000000/2;
    static_assert(ApplyRequestToken(ApplyRequestValue(legacy,false,false),false)==legacy);
    static_assert(PublishedRow(102200,legacy,true,false)==102200);
    if (kRowGenerations) {
        constexpr int64_t maxRequests=200LL*256*255/2;
        constexpr int bound=255*200;
        for(int e=1;e<=bound;++e) for(int skip=0;skip<=1;++skip) {
            const int a=(e-1)/2,b=e-1;
            const int64_t wa=(int64_t(a)<<32)|(e-1), wb=(int64_t(b)<<32)|(e-1);
            const auto neg=ApplyRequestValue(maxRequests,false,skip,wa,wb);
            assert(neg<0 && SkipsGramMailbox(neg)==(skip && SVD_FUSED_SKIP));
            assert(ApplyRequestToken(neg,true)==maxRequests);
            assert(PublishedRow(e,neg,false,true)==wa+1);
            assert(PublishedRow(e,neg,true,true)==wb+1);
            const auto pos=ApplyRequestValue(maxRequests,true,false,wa,wb);
            assert(pos==maxRequests && !SkipsGramMailbox(pos));
            for(int second=0;second<2;++second) {
                const auto v=PublishedRow(e,pos,second,true);
                assert(RowEpoch(v)==e && RowGeneration(v)==e);
            }
        }
    }

    assert(PairCacheWorkspaceLayout::CoreLines(40, 128, 0) == 417);
    assert(PairCacheWorkspaceLayout::PairCacheLines(128) == (SVD_COMPACT_PAIR_CACHE ? 8256 : 49280));
    assert(PairCacheWorkspaceLayout::SkipStatsBaseLine(40, 128, 0) == (SVD_COMPACT_PAIR_CACHE ? 8673 : 49697));
    assert(PairCacheWorkspaceLayout::TotalLines(40, 128, 0, true, 60) == (SVD_COMPACT_PAIR_CACHE ? 11073 : 52097));
    assert(PairCacheWorkspaceLayout::TotalLines(40, 128, 0, false, 60) == 417);
    assert(PairCacheWorkspaceLayout::CoreLines(40, 8, 6) == 222);
    assert(PairCacheWorkspaceLayout::SkipStatsLine(49697, 40, 39, 12) == 50216);
}
