// Exercise the actual AIC/AIV polling loops without Ascend C. CPU atomics
// model visible publications, not device DMA/cache ordering or performance.
#include <atomic>
#include <cassert>
#include <chrono>
#include <thread>
#include <vector>

#define __aicore__
#include "core_local_schedule.hpp"
#include "gram_diagonal_policy.hpp"
#include "band_start.hpp"
#include "pair_version_cache.hpp"
#include "round_activity_policy.hpp"

namespace blocked_jacobi {
thread_local int actor;
int GetBlockIdx() { return actor; }
int GetBlockNum() { return 20; }
int64_t GetSystemCycle() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

struct CoreSignals {
    using Cell = std::atomic<int64_t>;
    const int groups, nb, jobs;
    const PairSchedule mode;
    const bool q, balanced;
    int sweep=0;
    BandStart band{0,0};
    bool anti=kDefaultAnti;
    std::vector<Cell> lines, gram, rotation;
    std::vector<int> lastWrite;
    std::atomic<int> solved{0}, applied{0}, updated{0};
    CoreSignals(int groups, int nb, int batch, bool q, PairSchedule mode)
        : groups(groups), nb(nb), jobs(batch*nb/2), mode(mode), q(q), balanced(mode==PairSchedule::Balanced),
          lines(8*groups+2*nb*batch), gram(PairScratchCount(jobs,groups,balanced)),
          rotation(gram.size()*(q?2:1)), lastWrite(2*jobs) {
        for (auto& v: lines) v=0;
        for (auto& v: gram) v=-1;
        for (auto& v: rotation) v=-1;
    }
    int GramRequest(int w) const { return w; }
    int ApplyRequest(int w) const { return 2*groups+w; }
    int GramAck(int w) const { return 4*groups+w; }
    int ApplyAck(int w) const { return 6*groups+w; }
    int Version(int i) const { return 8*groups+i; }
    int QVersion(int i) const { return 8*groups+2*jobs+i; }
    bool LinkedRows() const { return UseRowGenerations(2*jobs==nb,nb,200); }
    int64_t Read(int line) {
        static thread_local unsigned polls=0;
        if (++polls%64==0) std::this_thread::sleep_for(std::chrono::microseconds(2));
        return lines.at(line).load();
    }
    void Publish(int line, int64_t value) {
        if (line>=QVersion(0)) assert(lines.at(line).load()+1==value);
        else if (line>=Version(0)) {
            const int epoch=RowEpoch(lines.at(line).load())+1;
            const int last=lastWrite.at(line-Version(0));
            const int64_t expected=epoch+(LinkedRows()?int64_t(last)<<32:0);
            assert(value==expected);
        }
        lines.at(line).store(value);
    }
    bool WaitRow(int line,int epoch,int64_t& word) {
        for (;;) {
            word=Read(line);
            if (RowEpoch(word)==epoch) return true;
            assert(RowEpoch(word)<epoch);
            std::this_thread::sleep_for(std::chrono::microseconds(1));
        }
    }
    bool Wait(int line, int64_t value) {
        for (;;) {
            int64_t actual=Read(line);
            if (actual==value) break;
            assert(actual<value);
            std::this_thread::sleep_for(std::chrono::microseconds(1));
        }
        return true;
    }
    bool Aborted() const { return false; }
    void Abort() { assert(false); }
    bool ProfileStage3Enabled() const { return true; }
    void StoreProfileRecord(int generation, int index, const int64_t* rec) {
        assert(generation==sweep);
        const int rounds=band.Rounds(sweep,nb);
        const int offset=SweepOffset(balanced?band.FirstEpoch(sweep,nb):sweep,1,jobs,groups,mode);
        if (index<2*groups) {
            const int rank=(WorkerJob(index,0,groups)+2*groups-offset)%(2*groups);
            const int count=balanced ? jobs*rounds : jobs;
            const int owned=(count+2*groups-1-rank)/(2*groups)*(balanced?1:rounds);
            assert(rec[10]+rec[11]==owned && rec[11]==rec[12]);
            assert(rec[15]==2*owned-(SVD_FUSED_SKIP?rec[10]:0));
        } else {
            const int core=index-2*groups;
            const auto owned=CorePairCount(core,groups,jobs,rounds,balanced,offset);
            assert(rec[12]+rec[13]==owned && rec[7]==rec[12]);
            assert(rec[14]+rec[15]<=rec[6]);
            if(!sweep || !DiagonalPlane()) assert(rec[14]==0);
            assert(rec[8]==(q?rec[7]:0) && rec[11]==(q?owned:0));
        }
    }
    void RecordSkipCount(int,int,int) {}
    void RecordPairResult(PairTask task,int n,int epoch,bool) {
        assert(n==nb && !task.padding && epoch==band.FirstEpoch(sweep,nb)+task.round);
    }
    bool ShouldSkipPair(int j,int r,int s,int) const {
        return s==2 || (s>0 && (j+3*r)%5==0);
    }
    bool ExpectedSkip(int j,int r) const {
        if(band.passes && sweep==band.passes && !r) return false;
        if(band.Compact(sweep)) return CompactPairTask(j,r,nb).padding || ShouldSkipPair(j,r,sweep,nb);
        const int a=PairBlock(j%(nb/2),0,r,nb,anti), b=PairBlock(j%(nb/2),1,r,nb,anti);
        if(sweep<band.passes && r && (a>b+band.width || b>a+band.width)) return true;
        return ShouldSkipPair(j,r,sweep,nb);
    }
    int DiagonalPlane() const {
        return SVD_REUSE_GRAM_DIAGONAL && sweep>=band.passes && 2*jobs==nb ? 4096 : 0;
    }
    bool Partial(int j,int r,int s) const {
        return DiagonalPlane() && s>0 && r>0 && ((j+3*r+s)%3!=0);
    }
    bool ShouldSkipPair(PairTask task,int s,int size,int epoch,bool& cross,
                        int64_t rowA,int64_t rowB) const {
        const int j=task.job,r=task.round;
        assert(!task.padding && epoch==band.FirstEpoch(sweep,nb)+r);
        const int base=j/(nb/2)*nb;
        assert(rowA==lines.at(Version(base+task.a)).load());
        assert(rowB==lines.at(Version(base+task.b)).load());
        const bool skip=ShouldSkipPair(j,r,s,size);
        cross=!skip && Partial(j,r,s);
        return skip;
    }
    int RotationReady(int,int) { assert(false); return 0; }
    int QReleased() { assert(false); return 0; }
    bool WaitAtLeast(int,int) { assert(false); return false; }
    bool ComputesQ() const { return q; }
    int id(int j,int r) const { return (sweep*(nb-1)+r)*jobs+j; }
    int address(PairScratch slot) const {
        return q ? 2*slot.index+(slot.phase&1) : slot.index;
    }
    void CheckVersions(PairTask task,bool checkQ) {
        const int j=task.job,r=task.round;
        const int pairs=nb/2;
        assert(!task.padding);
        auto expected=band.Compact(sweep)?CompactPairTask(j,r,nb):FullPairTask(j,r,nb,anti);
        assert(task.a==expected.a && task.b==expected.b);
        for(int row:{task.a,task.b}) {
            const int block=(j/pairs)*nb+row;
            assert(RowEpoch(Read(checkQ?QVersion(block):Version(block)))==band.FirstEpoch(sweep,nb)+r);
        }
    }
    void GramJob(PairTask task,int slot,int plane,bool cross) {
        const int j=task.job,r=task.round;
        CheckVersions(task,false);
        assert(!ExpectedSkip(j,r));
        assert(plane==(sweep || r==nb-2 ? DiagonalPlane() : 0));
        assert(cross==Partial(j,r,sweep));
        assert(gram.at(slot).exchange(id(j,r))==-1);
    }
    bool ParametersJob(PairTask task,int local,float,bool cross,int e,PairScratch slot,int plane) {
        const int j=task.job,r=task.round;
        assert(e==band.FirstEpoch(sweep,nb)+r);
        assert(plane==(Partial(j,r,sweep)?DiagonalPlane():0));
        assert(local==(r==0?2:1) && cross==(r!=0));
        assert(gram.at(slot.index).exchange(-1)==id(j,r));
        CheckVersions(task,false);
        ++solved;
        if (sweep && id(j,r)%7<3) return false;
        assert(rotation.at(address(slot)).exchange(id(j,r))==-1);
        return true;
    }
    void ApplyBJob(PairTask task,PairScratch slot) {
        const int j=task.job,r=task.round;
        CheckVersions(task,false);
        // Independent oracle. Only an actual ApplyBJob updates a row.
        const int base=j/(nb/2)*nb;
        lastWrite[base+task.a]=lastWrite[base+task.b]=band.FirstEpoch(sweep,nb)+r+1;
        auto& v=rotation.at(address(slot));
        assert((q?v.load():v.exchange(-1))==id(j,r));
        ++applied;
    }
    void UpdateQJob(PairTask task,PairScratch slot) {
        const int j=task.job,r=task.round;
        CheckVersions(task,!JoinShortQ(jobs,groups,q,false));
        assert(q && rotation.at(address(slot)).exchange(-1)==id(j,r));
        ++updated;
    }
};

struct AccumulatedQTasks {
    void Init(int,int,int,bool enabled,int) { assert(!enabled); }
    bool Outstanding() const { return false; }
    bool Service(CoreSignals&,CoreSignals&,int64_t* = nullptr) { return false; }
};
}

#define SVD_HOST_QUEUE_TEST
#include "core_local_pipeline.hpp"

void exercise(int groups,int nb,int batch,bool q,blocked_jacobi::PairSchedule mode,int start=0,bool compact=false,bool grow=false) {
    using namespace blocked_jacobi;
    CoreSignals sim(groups,nb,batch,q,mode);
    if(nb==122 || nb==250) sim.anti=true;
    if(batch==1 && (nb==10 || nb==78 || (compact && nb==42)))
        sim.anti=!kDefaultAnti;
    if(start) sim.band={start,nb>=8 ? nb/8 : 1,compact,grow};
    std::vector<int64_t> sequence(2*groups);
    int64_t gram[20][2]{}, apply[20][2]{};
    int expected=0, rotations=0;
    for (int sweep=0;sweep<(grow?start+2:4);++sweep) {
        sim.sweep=sweep;
        std::vector<std::thread> actors;
        for (int g=0;g<groups;++g) {
            actors.emplace_back([&,g] {
                actor=g;
                CubeSweep(sim,sim,nb,sim.jobs,sweep,gram[g],apply[g],false,groups,mode,sim.band,sim.anti);
            });
            for (int w=2*g;w<2*g+2;++w) actors.emplace_back([&,w] {
                actor=w;
                const bool active=VectorSweep(sim,sim,nb,sim.jobs,sweep,2,0,sequence[w],
                                              false,groups,mode,sim.band,sim.anti);
                if(sweep<start) assert(active);
            });
        }
        for (auto& t: actors) t.join();
        for (int r=0;r<sim.band.Rounds(sweep,nb);++r) for (int j=0;j<sim.jobs;++j) {
            if (sim.ExpectedSkip(j,r)) continue;
            ++expected;
            if (!sweep || sim.id(j,r)%7>=3) ++rotations;
        }
        assert(sim.solved==expected && sim.applied==rotations && sim.updated==(q?rotations:0));
        for (int w=0;w<2*groups;++w) {
            assert(gram[w/2][w%2]==sequence[w] && apply[w/2][w%2]==sequence[w]);
        }
        for (int i=0;i<2*sim.jobs;++i) {
            const int end=sim.band.FirstEpoch(sweep+1,nb);
            const bool separateQ=q && !JoinShortQ(sim.jobs,groups,q,false);
            assert(RowEpoch(sim.Read(sim.Version(i)))==end && sim.Read(sim.QVersion(i))==(separateQ?end:0));
        }
        for (auto& v: sim.gram) assert(v==-1);
        for (auto& v: sim.rotation) assert(v==-1);
    }
}

int main() {
    using P=blocked_jacobi::PairSchedule;
    using blocked_jacobi::JoinShortQ;
    using blocked_jacobi::ValidRowPublication;
    // For eight B blocks, mailbox line 160+i is legal only for i in [0,8).
    // A negative index and an epoch from a different sweep must fail too.
    assert(ValidRowPublication(0,7,0,0,7,4));
    assert(ValidRowPublication(7,5,20,17,4,4));
    assert(!ValidRowPublication(0,129,128,0,7,4));
    assert(!ValidRowPublication(1,8,0,0,7,4));
    assert(!ValidRowPublication(-1,0,1,0,7,4));
    assert(!ValidRowPublication(1,1,3,0,7,4));
    assert(!ValidRowPublication(7,5,16,17,4,4));
    assert(!ValidRowPublication(7,5,21,17,4,4));
    static_assert(JoinShortQ(20,20,true,false)==bool(SVD_JOIN_SHORT_Q));
    static_assert(!JoinShortQ(1,20,true,true) && !JoinShortQ(1,20,false,false));
    static_assert(!JoinShortQ(21,20,true,false));
    for (auto mode: {P::Static,P::Sweep,P::Balanced}) {
        exercise(1,6,3,false,mode);
        exercise(1,2,1,true,mode);
        exercise(1,6,3,true,mode);
        exercise(3,16,2,true,mode);
        exercise(7,10,1,true,mode);
        exercise(3,10,1,false,mode,2);
        exercise(20,4,1,true,mode,2);
        exercise(20,42,1,true,mode,3);
        exercise(20,4,1,true,mode,3,true);
        exercise(3,10,1,false,mode,2,true);
        exercise(20,32,1,true,mode,3,true);
        exercise(20,8,1,true,mode);
        exercise(20,8,5,true,mode);
        exercise(20,40,1,true,mode,3,true);
        exercise(20,42,1,true,mode,2,true);
        exercise(20,250,1,true,mode,3,true);
        exercise(20,122,1,false,mode,6,true,true);
        if(mode==P::Balanced) exercise(20,250,1,true,mode,6,true,true);
        if(mode==P::Balanced) exercise(20,122,1,false,mode);
        exercise(20,2,1,true,mode);
        exercise(20,4,1,true,mode);
        exercise(20,22,5,false,mode);
        // Around the 20 AIC / 40 AIV wave boundaries, including queues
        // whose second lane is the only owner after a sweep offset.
        exercise(20,42,1,true,mode);
        exercise(20,64,1,true,mode);
        exercise(20,78,1,false,mode);
        exercise(20,80,1,false,mode);
        exercise(20,82,1,true,mode);
        exercise(20,128,1,true,mode);
        exercise(20,256,1,true,mode);
    }
}
