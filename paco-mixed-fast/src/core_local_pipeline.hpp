#pragma once
#include "core_local_sync.hpp"
#include "q_accumulation_pipeline.hpp"

namespace blocked_jacobi {
#ifdef __DAV_C220_VEC__
template<typename Vector>
__aicore__ inline bool VectorSweep(Vector& vec, CoreSignals& signals,
    int nb, int jobs, int sweep, int localSweeps, float tol, int64_t& sequence,
    bool accumulateR = false, int logicalGroups = 0)
{
    const int worker = GetBlockIdx(), groups = logicalGroups ? logicalGroups : GetBlockNum(), np = nb / 2;
#if SVD_PROFILE_STAGE3
    const bool profileEnabled = signals.ProfileStage3Enabled();
    int64_t profile[16] = {};
    const int64_t profileStart = profileEnabled ? GetSystemCycle() : 0;
#endif
    bool active = false;
    int skippedPairs = 0;
    int64_t pendingApply = 0;
    int prefetchedJob = -1;
    bool prefetchedSkip = false;
    int64_t prefetchedToken = 0;
    for (int round = 0; round < nb - 1; ++round) {
        for (int ordinal = 0; WorkerJob(worker, ordinal, groups) < jobs; ++ordinal) {
            const int job = WorkerJob(worker, ordinal, groups);
            const int m = job / np, pair = job % np;
            const int a = m * nb + PairBlock(pair, 0, round, nb);
            const int b = m * nb + PairBlock(pair, 1, round, nb);
            const int epoch = sweep * (nb - 1) + round;
#if SVD_PROFILE_STAGE3
            int64_t waitStart = profileEnabled ? GetSystemCycle() : 0;
            const bool versionAReady = signals.Wait(signals.Version(a), epoch);
            if (profileEnabled) { profile[1] += GetSystemCycle() - waitStart; ++profile[13]; }
            if (!versionAReady) return active;
            waitStart = profileEnabled ? GetSystemCycle() : 0;
            const bool versionBReady = signals.Wait(signals.Version(b), epoch);
            if (profileEnabled) { profile[1] += GetSystemCycle() - waitStart; ++profile[13]; }
            if (!versionBReady) return active;
#else
            if (!signals.Wait(signals.Version(a), epoch)) return active;
            if (!signals.Wait(signals.Version(b), epoch)) return active;
#endif
            int64_t token;
            bool skipPair;
            if (prefetchedJob == job) {
                token = prefetchedToken;
                skipPair = prefetchedSkip;
            } else {
#if SVD_PROFILE_STAGE3
                const int64_t decisionStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                skipPair = signals.ShouldSkipPair(job, round, sweep, nb);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) profile[5] += GetSystemCycle() - decisionStart;
#endif
                token = ++sequence;
#if SVD_PROFILE_STAGE3
                const int64_t publishStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                signals.Publish(signals.GramRequest(worker), skipPair ? -token : token);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) { profile[8] += GetSystemCycle() - publishStart; ++profile[15]; }
#endif
            }
            if (skipPair) {
                ++skippedPairs;
#if SVD_PROFILE_STAGE3
                if (profileEnabled) ++profile[10];
#endif
            } else {
#if SVD_PROFILE_STAGE3
                if (profileEnabled) ++profile[11];
#endif
            }
#if SVD_PROFILE_STAGE3
            waitStart = profileEnabled ? GetSystemCycle() : 0;
            const bool gramReady = signals.Wait(signals.GramAck(worker), token);
            if (profileEnabled) { profile[2] += GetSystemCycle() - waitStart; ++profile[13]; }
            if (!gramReady) return active;
#else
            if (!signals.Wait(signals.GramAck(worker), token)) return active;
#endif
            prefetchedJob = -1;
            // Each job has its own Gram storage. Prefetch a ready,
            // disjoint pair before solving this Gram; never wait here for a
            // dependency that the current Apply may need to release.
            const int next = WorkerJob(worker, ordinal + 1, groups);
            const int nextM = next / np, nextPair = next % np;
            if (next < jobs &&
                signals.Read(signals.Version(nextM * nb + PairBlock(nextPair, 0, round, nb))) == epoch &&
                signals.Read(signals.Version(nextM * nb + PairBlock(nextPair, 1, round, nb))) == epoch) {
#if SVD_PROFILE_STAGE3
                const int64_t decisionStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                prefetchedSkip = signals.ShouldSkipPair(next, round, sweep, nb);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) profile[5] += GetSystemCycle() - decisionStart;
#endif
                prefetchedJob = next;
                prefetchedToken = ++sequence;
#if SVD_PROFILE_STAGE3
                const int64_t publishStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                signals.Publish(signals.GramRequest(worker), prefetchedSkip ? -prefetchedToken : prefetchedToken);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) { profile[8] += GetSystemCycle() - publishStart; ++profile[15]; }
#endif
            }
            if (accumulateR && round>=4) {
#if SVD_PROFILE_STAGE3
                waitStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                const bool qReleased = signals.WaitAtLeast(signals.QReleased(),epoch-3);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) { profile[4] += GetSystemCycle() - waitStart; ++profile[13]; }
#endif
                if (!qReleased) return active;
            }
#if SVD_PROFILE_STAGE3
            const int64_t parametersStart = profileEnabled ? GetSystemCycle() : 0;
#endif
            const bool changed = skipPair ? false :
                vec.ParametersJob(job, RoundLocalSweeps(round, localSweeps), tol, round != 0, epoch, false);
#if SVD_PROFILE_STAGE3
            if (profileEnabled && !skipPair) { profile[6] += GetSystemCycle() - parametersStart; ++profile[12]; }
#endif
            if (!skipPair) {
#if SVD_PROFILE_STAGE3
                const int64_t pairResultStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                signals.RecordPairResult(job, round, nb, epoch, changed);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) { profile[7] += GetSystemCycle() - pairResultStart; ++profile[14]; }
#endif
            }
            if (changed) active = true;
            // One outstanding Apply per worker. Its acknowledgment releases
            // the B consumer; the previous R remains live for deferred Q in
            // the alternate epoch slot.
            if (pendingApply) {
#if SVD_PROFILE_STAGE3
                waitStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                const bool applyReady = signals.Wait(signals.ApplyAck(worker), pendingApply);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) { profile[3] += GetSystemCycle() - waitStart; ++profile[13]; }
#endif
                if (!applyReady) return active;
            }
#if SVD_PROFILE_STAGE3
            const int64_t publishStart = profileEnabled ? GetSystemCycle() : 0;
#endif
            signals.Publish(signals.ApplyRequest(worker), changed ? token : -token);
#if SVD_PROFILE_STAGE3
            if (profileEnabled) { profile[8] += GetSystemCycle() - publishStart; ++profile[15]; }
#endif
            pendingApply = token;
        }
        // Pairings change at the next round. Its rows can become ready on
        // other workers before this worker's last B Apply has consumed R.
        // Drain the B mailbox before reusing any per-job R slot.
        // Q remains deferred and uses the alternate epoch slot.
        if (pendingApply) {
#if SVD_PROFILE_STAGE3
            const int64_t waitStart = profileEnabled ? GetSystemCycle() : 0;
#endif
            const bool applyReady = signals.Wait(signals.ApplyAck(worker), pendingApply);
#if SVD_PROFILE_STAGE3
            if (profileEnabled) { profile[3] += GetSystemCycle() - waitStart; ++profile[13]; }
#endif
            if (!applyReady) return active;
        }
        pendingApply = 0;
    }
    signals.RecordSkipCount(worker, sweep, skippedPairs);
#if SVD_PROFILE_STAGE3
    if (profileEnabled) {
        profile[0] = GetSystemCycle() - profileStart;
        profile[9] = profile[0] - profile[1] - profile[2] - profile[3] - profile[4] -
            profile[5] - profile[6] - profile[7] - profile[8];
        signals.StoreProfileRecord(sweep, worker, profile);
    }
#endif
    return active;
}
#elif defined(__DAV_C220_CUBE__)
template<typename Cube>
__aicore__ inline void CubeSweep(Cube& cube, CoreSignals& signals,
    int nb, int jobs, int sweep, int64_t (&servedGram)[2], int64_t (&servedApply)[2],
    bool accumulateR = false, int logicalGroups = 0)
{
    const int group = GetBlockIdx(), groups = logicalGroups ? logicalGroups : GetBlockNum(), np = nb / 2;
#if SVD_PROFILE_STAGE3
    const bool profileEnabled = signals.ProfileStage3Enabled();
    int64_t profile[16] = {};
#endif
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
#if SVD_PROFILE_STAGE3
    const int64_t profileStart = profileEnabled ? GetSystemCycle() : 0;
#endif
    while (completed < static_cast<int64_t>(count) * (nb - 1) || pendingQ[0] || pendingQ[1] || qTasks.Outstanding()) {
#if SVD_PROFILE_STAGE3
        if (profileEnabled) ++profile[5];
#endif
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
                if (gramRequest > 0) {
#if SVD_PROFILE_STAGE3
                    const int64_t gramStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                    cube.GramJob(gramCursor[lane], gramRounds[lane]);
#if SVD_PROFILE_STAGE3
                    if (profileEnabled) { profile[1] += GetSystemCycle() - gramStart; ++profile[6]; }
#endif
                }
                signals.Publish(signals.GramAck(worker), gramToken);
                AdvanceWorkerJob(gramCursor[lane], gramRounds[lane], worker, groups, jobs);
                servedGram[lane] = gramToken;
                lastProgress = GetSystemCycle();
                gramProgress = true;
            }
        }
#if SVD_PROFILE_STAGE3
        if (profileEnabled && accumulateR) ++profile[9];
        const bool qProgress = qTasks.Service(cube, signals, profileEnabled ? profile : nullptr);
        if (qProgress) lastProgress=GetSystemCycle();
#else
        if (qTasks.Service(cube,signals)) lastProgress=GetSystemCycle();
#endif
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
            if (qChanged[lane]) {
#if SVD_PROFILE_STAGE3
                const int64_t qStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                cube.UpdateQJob(job, round, epoch);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) { profile[3] += GetSystemCycle() - qStart; ++profile[8]; }
#endif
            }
            signals.Publish(signals.QVersion(a), epoch + 1);
            signals.Publish(signals.QVersion(b), epoch + 1);
#if SVD_PROFILE_STAGE3
            if (profileEnabled) ++profile[11];
#endif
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
                if (applyRequest > 0) {
#if SVD_PROFILE_STAGE3
                    const int64_t applyStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                    cube.ApplyBJob(job, round, currentEpoch);
#if SVD_PROFILE_STAGE3
                    if (profileEnabled) { profile[2] += GetSystemCycle() - applyStart; ++profile[7]; ++profile[12]; }
#endif
                } else {
#if SVD_PROFILE_STAGE3
                    if (profileEnabled) ++profile[13];
#endif
                }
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
#if SVD_PROFILE_STAGE3
    if (profileEnabled) {
        profile[0] = GetSystemCycle() - profileStart;
        profile[4] = profile[0] - profile[1] - profile[2] - profile[3];
        signals.StoreProfileRecord(sweep, groups * 2 + group, profile);
    }
#endif
}
#endif
}
