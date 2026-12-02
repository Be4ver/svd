#pragma once
#include "core_local_sync.hpp"
#include "q_accumulation_pipeline.hpp"

namespace blocked_jacobi {
#ifdef __DAV_C220_VEC__
__aicore__ inline bool VectorSweep(FusedVector& vec, CoreSignals& signals,
    int nb, int jobs, int sweep, int localSweeps, float tol, int64_t& sequence,
    bool accumulateR = false, int logicalGroups = 0)
{
    const int worker = GetBlockIdx(), groups = logicalGroups ? logicalGroups : GetBlockNum(), np = nb / 2;
    bool active = false;
    int64_t pendingApply = 0;
    int prefetchedJob = -1;
    int64_t prefetchedToken = 0;
    for (int round = 0; round < nb - 1; ++round) {
        for (int ordinal = 0; WorkerJob(worker, ordinal, groups) < jobs; ++ordinal) {
            const int job = WorkerJob(worker, ordinal, groups);
            const int m = job / np, pair = job % np;
            const int a = m * nb + PairBlock(pair, 0, round, nb);
            const int b = m * nb + PairBlock(pair, 1, round, nb);
            const int epoch = sweep * (nb - 1) + round;
            if (!signals.Wait(signals.Version(a), epoch)) return active;
            if (!signals.Wait(signals.Version(b), epoch)) return active;
            int64_t token;
            if (prefetchedJob == job) {
                token = prefetchedToken;
            } else {
                // No GM panel staging in the direct-row path.
                token = ++sequence;
                signals.Publish(signals.GramRequest(worker), token);
            }
            if (!signals.Wait(signals.GramAck(worker), token)) return active;
            prefetchedJob = -1;
            // Each job has its own Gram storage. Prefetch a ready,
            // disjoint pair before solving this Gram; never wait here for a
            // dependency that the current Apply may need to release.
            const int next = WorkerJob(worker, ordinal + 1, groups);
            const int nextM = next / np, nextPair = next % np;
            if (next < jobs &&
                signals.Read(signals.Version(nextM * nb + PairBlock(nextPair, 0, round, nb))) == epoch &&
                signals.Read(signals.Version(nextM * nb + PairBlock(nextPair, 1, round, nb))) == epoch) {
                // No GM panel staging in the direct-row path.
                prefetchedJob = next;
                prefetchedToken = ++sequence;
                signals.Publish(signals.GramRequest(worker), prefetchedToken);
            }
            if (accumulateR && round>=4 &&
                !signals.WaitAtLeast(signals.QReleased(),epoch-3)) return active;
            const bool changed = vec.ParametersJob(job, localSweeps, tol, round != 0, epoch, false);
            if (changed) active = true;
            // One outstanding Apply per worker. Its acknowledgment releases
            // the B consumer; the previous R remains live for deferred Q in
            // the alternate epoch slot.
            if (pendingApply && !signals.Wait(signals.ApplyAck(worker), pendingApply)) return active;
            signals.Publish(signals.ApplyRequest(worker), changed ? token : -token);
            pendingApply = token;
        }
        // Pairings change at the next round. Its rows can become ready on
        // other workers before this worker's last B Apply has consumed R.
        // Drain the B mailbox before reusing any per-job R slot.
        // Q remains deferred and uses the alternate epoch slot.
        if (pendingApply && !signals.Wait(signals.ApplyAck(worker), pendingApply)) return active;
        pendingApply = 0;
    }
    return active;
}
#elif defined(__DAV_C220_CUBE__)
__aicore__ inline void CubeSweep(FusedCube& cube, CoreSignals& signals,
    int nb, int jobs, int sweep, int64_t (&servedGram)[2], int64_t (&servedApply)[2],
    bool accumulateR = false, int logicalGroups = 0)
{
    const int group = GetBlockIdx(), groups = logicalGroups ? logicalGroups : GetBlockNum(), np = nb / 2;
    const int count = group < jobs ? (jobs - 1 - group) / groups + 1 : 0;
    const int lanes = count < 2 ? count : 2;
    int32_t gramCursor[2] = {group, group + groups}, gramRounds[2] = {0, 0};
    int32_t applyCursor[2] = {group, group + groups}, applyRounds[2] = {0, 0};
    int64_t completed = 0;
    bool pendingQ[2] = {false, false};
    bool qChanged[2] = {false, false};
    int qJob[2], qRound[2], qEpoch[2];
    int64_t qEnqueued[2] = {0, 0};
    int polls = 0;
    int64_t lastProgress = GetSystemCycle();
    AccumulatedQTasks qTasks;
    qTasks.Init(nb,jobs,sweep,accumulateR,groups);
    // Poll every populated slot. Blocking on a particular lane could prevent a ready
    // Apply on the other lane from releasing a dependency of the first one.
    while (completed < static_cast<int64_t>(count) * (nb - 1) || pendingQ[0] || pendingQ[1] || qTasks.Outstanding()) {
        if ((++polls & 1023) == 0) {
            if (signals.Aborted()) return;
            if (GetSystemCycle() - lastProgress > 2000000000LL) { signals.Abort(); return; }
        }
        bool gramProgress = false;
        for (int lane = 0; lane < lanes; ++lane) {
            const int worker = group * 2 + lane;
            const int64_t gramRequest = signals.Read(signals.GramRequest(worker));
            const int64_t gramToken = gramRequest < 0 ? -gramRequest : gramRequest;
            if (gramToken == servedGram[lane] + 1) {
                cube.GramJob(gramCursor[lane], gramRounds[lane]);
                signals.Publish(signals.GramAck(worker), gramToken);
                AdvanceWorkerJob(gramCursor[lane], gramRounds[lane], worker, groups, jobs);
                servedGram[lane] = gramToken;
                lastProgress = GetSystemCycle();
                gramProgress = true;
            }
        }
        if (qTasks.Service(cube,signals)) lastProgress=GetSystemCycle();
        // Service Q after publishing a new Gram, while the AIV solves it.
        // Also drain when a producer needs to submit another Apply, or has
        // finished this sweep. Never block one lane on another lane's Q.
        for (int lane = 0; lane < lanes; ++lane) {
            if (!pendingQ[lane]) continue;
            const int worker = group * 2 + lane;
            const int64_t request = signals.Read(signals.ApplyRequest(worker));
            const int64_t token = request < 0 ? -request : request;
            if (!gramProgress && token != servedApply[lane] + 1 &&
                applyRounds[lane] < nb - 1 && GetSystemCycle() - qEnqueued[lane] < 100) continue;
            const int job = qJob[lane], round = qRound[lane], epoch = qEpoch[lane];
            const int m = job / np, pair = job % np;
            const int a = m * nb + PairBlock(pair, 0, round, nb);
            const int b = m * nb + PairBlock(pair, 1, round, nb);
            if (signals.Read(signals.QVersion(a)) != epoch ||
                signals.Read(signals.QVersion(b)) != epoch) continue;
            if (qChanged[lane]) cube.UpdateQJob(job, round, epoch);
            signals.Publish(signals.QVersion(a), epoch + 1);
            signals.Publish(signals.QVersion(b), epoch + 1);
            pendingQ[lane] = false;
            lastProgress = GetSystemCycle();
        }
        for (int lane = 0; lane < lanes; ++lane) {
            const int worker = group * 2 + lane;
            const int64_t applyRequest = signals.Read(signals.ApplyRequest(worker));
            const int64_t applyToken = applyRequest < 0 ? -applyRequest : applyRequest;
            if (!pendingQ[lane] && applyToken == servedApply[lane] + 1) {
                const int job = applyCursor[lane], round = applyRounds[lane];
                const int currentEpoch = sweep * (nb - 1) + round;
                if (applyRequest > 0) cube.ApplyBJob(job, round, currentEpoch);
                const int m = job / np, pair = job % np;
                const int epoch = sweep * (nb - 1) + round + 1;
                // Q has its own producer-side version.  This publication only
                // certifies the B rows after the Cube FIX phase.
                signals.Publish(signals.Version(m * nb + PairBlock(pair, 0, round, nb)), epoch);
                signals.Publish(signals.Version(m * nb + PairBlock(pair, 1, round, nb)), epoch);
                AdvanceWorkerJob(applyCursor[lane], applyRounds[lane], worker, groups, jobs);
                signals.Publish(signals.ApplyAck(worker), applyToken);
                servedApply[lane] = applyToken;
                if (accumulateR) {
                    // R was made visible before ApplyRequest; B FIX_S has
                    // now completed. The Q consumer owns this slot until
                    // its stage release, independently of ApplyAck.
                    signals.Publish(signals.RotationReady(job,round),currentEpoch+1);
                } else if (cube.ComputesQ()) {
                    // Inactive updates still advance Q in dependency order.
                    // Keep them as queued tasks to avoid skipping an epoch.
                    pendingQ[lane] = true;
                    qJob[lane] = job; qRound[lane] = round; qEpoch[lane] = currentEpoch;
                    qChanged[lane] = applyRequest > 0;
                    qEnqueued[lane] = GetSystemCycle();
                }
                ++completed;
                lastProgress = GetSystemCycle();
            }
        }
    }
}
#endif
}
