// Exercise the actual AIC/AIV polling loops without Ascend C. CPU atomics
// model visible publications, not device DMA/cache ordering or performance.
#include <atomic>
#include <cassert>
#include <chrono>
#include <thread>
#include <vector>

#define __aicore__
#include "core_local_schedule.hpp"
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
    std::vector<Cell> lines, gram, rotation;
    std::atomic<int> solved{0}, applied{0}, updated{0};
    CoreSignals(int groups, int nb, int batch, bool q, PairSchedule mode)
        : groups(groups), nb(nb), jobs(batch*nb/2), mode(mode), q(q), balanced(mode==PairSchedule::Balanced),
          lines(8*groups+2*nb*batch), gram(PairScratchCount(jobs,groups,balanced)),
          rotation(gram.size()*(q?2:1)) {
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
    int64_t Read(int line) {
        static thread_local unsigned polls=0;
        if (++polls%64==0) std::this_thread::sleep_for(std::chrono::microseconds(2));
        return lines.at(line).load();
    }
    void Publish(int line, int64_t value) {
        if (line>=Version(0)) assert(lines.at(line).load()+1==value);
        lines.at(line).store(value);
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
        const int offset=SweepOffset(sweep,nb-1,jobs,groups,mode);
        if (index<2*groups) {
            const int rank=(WorkerJob(index,0,groups)+2*groups-offset)%(2*groups);
            const int count=balanced ? jobs*(nb-1) : jobs;
            const int owned=(count+2*groups-1-rank)/(2*groups)*(balanced?1:nb-1);
            assert(rec[10]+rec[11]==owned && rec[11]==rec[12] && rec[15]==2*owned);
        } else {
            const int core=index-2*groups;
            const auto owned=CorePairCount(core,groups,jobs,nb-1,balanced,offset);
            assert(rec[12]+rec[13]==owned && rec[7]==rec[12]);
            assert(rec[8]==(q?rec[7]:0) && rec[11]==(q?owned:0));
        }
    }
    void RecordSkipCount(int,int,int) {}
    void RecordPairResult(int,int,int,int,bool) {}
    bool ShouldSkipPair(int j,int r,int s,int) const {
        return s==2 || (s>0 && (j+3*r)%5==0);
    }
    int RotationReady(int,int) { assert(false); return 0; }
    int QReleased() { assert(false); return 0; }
    bool WaitAtLeast(int,int) { assert(false); return false; }
    bool ComputesQ() const { return q; }
    int id(int j,int r) const { return (sweep*(nb-1)+r)*jobs+j; }
    int address(PairScratch slot) const {
        return q ? 2*slot.index+(slot.phase&1) : slot.index;
    }
    void CheckVersions(int j,int r,bool checkQ) {
        const int pairs=nb/2;
        for (int half=0;half<2;++half) {
            const int block=(j/pairs)*nb+PairBlock(j%pairs,half,r,nb);
            assert(Read(checkQ?QVersion(block):Version(block))==sweep*(nb-1)+r);
        }
    }
    void GramJob(int j,int r,int slot) {
        CheckVersions(j,r,false);
        assert(!ShouldSkipPair(j,r,sweep,nb));
        assert(gram.at(slot).exchange(id(j,r))==-1);
    }
    bool ParametersJob(int j,int local,float,bool cross,int e,PairScratch slot) {
        const int r=e%(nb-1);
        assert(local==(r==0?2:1) && cross==(r!=0));
        assert(gram.at(slot.index).exchange(-1)==id(j,r));
        CheckVersions(j,r,false);
        ++solved;
        if (sweep && id(j,r)%7<3) return false;
        assert(rotation.at(address(slot)).exchange(id(j,r))==-1);
        return true;
    }
    void ApplyBJob(int j,int r,PairScratch slot) {
        CheckVersions(j,r,false);
        auto& v=rotation.at(address(slot));
        assert((q?v.load():v.exchange(-1))==id(j,r));
        ++applied;
    }
    void UpdateQJob(int j,int r,PairScratch slot) {
        CheckVersions(j,r,true);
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

void exercise(int groups,int nb,int batch,bool q,blocked_jacobi::PairSchedule mode) {
    using namespace blocked_jacobi;
    CoreSignals sim(groups,nb,batch,q,mode);
    std::vector<int64_t> sequence(2*groups);
    int64_t gram[20][2]{}, apply[20][2]{};
    int expected=0, rotations=0;
    for (int sweep=0;sweep<4;++sweep) {
        sim.sweep=sweep;
        std::vector<std::thread> actors;
        for (int g=0;g<groups;++g) {
            actors.emplace_back([&,g] {
                actor=g;
                CubeSweep(sim,sim,nb,sim.jobs,sweep,gram[g],apply[g],false,groups,mode);
            });
            for (int w=2*g;w<2*g+2;++w) actors.emplace_back([&,w] {
                actor=w;
                VectorSweep(sim,sim,nb,sim.jobs,sweep,2,0,sequence[w],false,groups,mode);
            });
        }
        for (auto& t: actors) t.join();
        for (int r=0;r<nb-1;++r) for (int j=0;j<sim.jobs;++j) {
            if (sim.ShouldSkipPair(j,r,sweep,nb)) continue;
            ++expected;
            if (!sweep || sim.id(j,r)%7>=3) ++rotations;
        }
        assert(sim.solved==expected && sim.applied==rotations && sim.updated==(q?rotations:0));
        for (int w=0;w<2*groups;++w) {
            assert(gram[w/2][w%2]==sequence[w] && apply[w/2][w%2]==sequence[w]);
        }
        for (int i=0;i<2*sim.jobs;++i) {
            const int end=(sweep+1)*(nb-1);
            assert(sim.Read(sim.Version(i))==end && sim.Read(sim.QVersion(i))==(q?end:0));
        }
        for (auto& v: sim.gram) assert(v==-1);
        for (auto& v: sim.rotation) assert(v==-1);
    }
}

int main() {
    using P=blocked_jacobi::PairSchedule;
    for (auto mode: {P::Static,P::Sweep,P::Balanced}) {
        exercise(1,6,3,false,mode);
        exercise(1,2,1,true,mode);
        exercise(1,6,3,true,mode);
        exercise(3,16,2,true,mode);
        exercise(7,10,1,true,mode);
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
