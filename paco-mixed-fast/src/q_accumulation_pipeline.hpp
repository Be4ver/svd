#pragma once
#include "core_local_sync.hpp"

namespace blocked_jacobi {
#ifdef __DAV_C220_CUBE__
// Q-only stages, with the original B scheduler free to run ahead. Four R
// slots cover two stages; an AIV may reuse one only after QReleased reaches
// its previous epoch. RotationReady is published by the B consumer after
// FIX_S. QCoreDone follows all of a core's Q stores. Core 0 joins these
// fixed AIC participants and publishes QReleased, protecting both R reuse
// and Q ping-pong input reuse. No barrier is added to the B/Gram pipeline.
class AccumulatedQTasks {
public:
    __aicore__ inline void Init(int nb, int jobs, int sweep, bool enabled, int groups = 0) {
        nb_=nb; jobs_=jobs; sweep_=sweep; enabled_=enabled;
        groups_=groups ? groups : GetBlockNum();
        stage_=0; job_=GetBlockIdx(); localDone_=false;
    }
    __aicore__ inline bool Outstanding() { return enabled_ && stage_<nb_/2; }
    template<typename Cube>
    __aicore__ inline bool Service(Cube& cube, CoreSignals& signals
#if SVD_PROFILE_STAGE3
        , int64_t* profile = nullptr
#endif
    ) {
        if (!Outstanding()) return false;
        const int core=GetBlockIdx(), cores=groups_, np=nb_/2;
        const int first=2*stage_, last=first+1<nb_-1 ? first+1 : first;
        const int base=sweep_*(nb_-1), seq=sweep_*np+stage_+1;
        if (signals.Read(signals.QReleased())<base+first) return false;
        if (job_<jobs_) {
            if (signals.Read(signals.RotationReady(job_,last))!=base+last+1) return false;
            if (last!=first) {
                const int m=job_/np, pair=job_%np;
                for (int half=0; half<2; ++half) {
                    const int row=PairBlock(pair,half,last,nb_);
                    const int previousJob=m*np+PairCoordinate(row,first,nb_)/2;
                    if (signals.Read(signals.RotationReady(previousJob,first))!=base+first+1)
                        return false;
                }
            }
#if SVD_PROFILE_STAGE3
            const int64_t qStart = profile ? GetSystemCycle() : 0;
#endif
            cube.UpdateAccumulatedQJob(job_,first,sweep_);
#if SVD_PROFILE_STAGE3
            if (profile) {
                profile[3] += GetSystemCycle() - qStart;
                ++profile[8];
                ++profile[10];
            }
#endif
            job_+=cores;
            return true;
        }
#if SVD_PROFILE_STAGE3
        bool releaseProgress = false;
#endif
        if (!localDone_) {
            signals.Publish(signals.QCoreDone(core),seq);
            localDone_=true;
#if SVD_PROFILE_STAGE3
            releaseProgress = true;
#endif
        }
        if (core==0) {
            bool done=true;
            for (int c=0; c<cores && done; ++c)
                done=signals.Read(signals.QCoreDone(c))>=seq;
            if (done) signals.Publish(signals.QReleased(),base+last+1);
        }
        if (signals.Read(signals.QReleased())<base+last+1) {
#if SVD_PROFILE_STAGE3
            if (profile && releaseProgress) ++profile[10];
#endif
            return false;
        }
#if SVD_PROFILE_STAGE3
        if (profile) ++profile[10];
#endif
        ++stage_; job_=core; localDone_=false;
        return true;
    }
private:
    int nb_, jobs_, sweep_, stage_, job_, groups_;
    bool enabled_, localDone_;
};
#endif
}
