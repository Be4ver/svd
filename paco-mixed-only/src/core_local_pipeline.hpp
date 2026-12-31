#pragma once
#include "gram_diagonal_policy.hpp"
#include "band_start.hpp"
#include "pair_version_cache.hpp"
#ifndef SVD_HOST_QUEUE_TEST
#include "core_local_sync.hpp"
#include "q_accumulation_pipeline.hpp"
#endif

namespace blocked_jacobi {
#if defined(__DAV_C220_VEC__) || defined(SVD_HOST_QUEUE_TEST)
// Normal and prefetched requests must agree. A deliberately deferred
// pair still advances the ordinary token and both block versions, but
// never publishes a successful check to the unchanged-pair cache.
__aicore__ inline bool SkipGramRequest(CoreSignals& signals,PairTask task,int epoch,int sweep,
                                      int nb,int phase,bool& cross,int64_t rowA,int64_t rowB)
{
    cross=false;
    if (task.padding || DeferPair(phase,task.round,task.a,task.b)) return true;
    if (phase<0 && !task.round) return false;
    return signals.ShouldSkipPair(task,sweep,nb,epoch,cross,rowA,rowB);
}

template<typename Vector>
__aicore__ inline bool VectorSweep(Vector& vec, CoreSignals& signals,
    int nb, int jobs, int sweep, int localSweeps, float tol, int64_t& sequence,
    bool accumulateR = false, int logicalGroups = 0, PairSchedule schedule = PairSchedule::Static,
    BandStart band = {0,0}, bool anti=kDefaultAnti)
{
    const int worker = GetBlockIdx(), groups = logicalGroups ? logicalGroups : GetBlockNum(), np = nb / 2;
    const bool balanced = schedule == PairSchedule::Balanced;
    const int rounds=band.Rounds(sweep,nb), begin=band.FirstEpoch(sweep,nb);
    const int bandPhase=band.Phase(sweep);
    const bool compact=band.Compact(sweep);
#if SVD_PROFILE_STAGE3
    const bool profileEnabled = signals.ProfileStage3Enabled();
    int64_t profile[16] = {};
    const int64_t profileStart = profileEnabled ? GetSystemCycle() : 0;
#endif
    // A restricted pass cannot certify convergence, even if every
    // visited pair already satisfies the stopping criterion.
    bool active = bandPhase>0;
    int skippedPairs = 0;
    int64_t pendingApply = 0;
    int prefetchedJob = -1;
    bool prefetchedSkip = false;
    bool prefetchedCross = false;
    int64_t prefetchedToken = 0;
    int64_t prefetchedA = 0, prefetchedB = 0;
    PairCursor cursor;
    cursor.Init(worker, groups, jobs, balanced, SweepOffset(balanced?begin:sweep,1,jobs,groups,schedule));
    while (cursor.round < rounds && cursor.job < jobs) {
        const int round = cursor.round;
        do {
            const auto task=CurrentPair(cursor,nb,jobs,balanced,compact,anti);
            const int job=task.job, base=job/np*nb;
            const int a=base+task.a, b=base+task.b;
            const int epoch=begin+round;
#if SVD_PROFILE_STAGE3
            int64_t waitStart = 0;
#endif
            // Successful prefetch already acquired both versions. Until
            // this task publishes Apply no other writer owns either row.
            int64_t rowA=prefetchedA, rowB=prefetchedB;
            if (!SVD_FUSED_SKIP || prefetchedJob != job) {
#if SVD_PROFILE_STAGE3
                waitStart = profileEnabled ? GetSystemCycle() : 0;
                const bool versionAReady = signals.WaitRow(signals.Version(a), epoch, rowA);
                if (profileEnabled) { profile[1] += GetSystemCycle() - waitStart; ++profile[13]; }
                if (!versionAReady) return active;
                waitStart = profileEnabled ? GetSystemCycle() : 0;
                const bool versionBReady = signals.WaitRow(signals.Version(b), epoch, rowB);
                if (profileEnabled) { profile[1] += GetSystemCycle() - waitStart; ++profile[13]; }
                if (!versionBReady) return active;
#else
                if (!signals.WaitRow(signals.Version(a), epoch, rowA)) return active;
                if (!signals.WaitRow(signals.Version(b), epoch, rowB)) return active;
#endif
            }
            int64_t token;
            bool skipPair, cross;
            if (prefetchedJob == job) {
                token = prefetchedToken;
                skipPair = prefetchedSkip;
                cross = prefetchedCross;
            } else {
#if SVD_PROFILE_STAGE3
                const int64_t decisionStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                skipPair = SkipGramRequest(signals,task,epoch,sweep,nb,bandPhase,cross,rowA,rowB);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) profile[5] += GetSystemCycle() - decisionStart;
#endif
                token = ++sequence;
                if (!SVD_FUSED_SKIP || !skipPair) {
#if SVD_PROFILE_STAGE3
                    const int64_t publishStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                    signals.Publish(signals.GramRequest(worker), EncodeGramRequest(token,skipPair,cross));
#if SVD_PROFILE_STAGE3
                    if (profileEnabled) { profile[8] += GetSystemCycle() - publishStart; ++profile[15]; }
#endif
                }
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
            if (!SVD_FUSED_SKIP || !skipPair) {
#if SVD_PROFILE_STAGE3
                waitStart = profileEnabled ? GetSystemCycle() : 0;
                const bool gramReady = signals.Wait(signals.GramAck(worker), token);
                if (profileEnabled) { profile[2] += GetSystemCycle() - waitStart; ++profile[13]; }
                if (!gramReady) return active;
#else
                if (!signals.Wait(signals.GramAck(worker), token)) return active;
#endif
            }
            prefetchedJob = -1;
            // Prefetch only when both versions are already available. In
            // the balanced path the next Gram has a distinct private slot
            // even if it belongs to the following round.
            cursor.Advance(groups, jobs, balanced);
            const bool canPrefetch = cursor.round < rounds && (balanced || cursor.round == round);
            const auto nextTask=canPrefetch ? CurrentPair(cursor,nb,jobs,balanced,compact,anti) : PairTask{};
            const int next=nextTask.job, nextBase=next/np*nb;
            const int nextEpoch=begin+cursor.round;
            const int nextA=nextBase+nextTask.a, nextB=nextBase+nextTask.b;
            // Keep the exact two acquired words. They refer to the next
            // task's endpoint order, which can differ from the current one.
            if (canPrefetch && RowEpoch(prefetchedA=signals.Read(signals.Version(nextA))) == nextEpoch &&
                RowEpoch(prefetchedB=signals.Read(signals.Version(nextB))) == nextEpoch) {
#if SVD_PROFILE_STAGE3
                const int64_t decisionStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                prefetchedSkip = SkipGramRequest(signals,nextTask,nextEpoch,sweep,nb,bandPhase,prefetchedCross,
                                                 prefetchedA,prefetchedB);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) profile[5] += GetSystemCycle() - decisionStart;
#endif
                prefetchedJob = next;
                prefetchedToken = ++sequence;
                if (!SVD_FUSED_SKIP || !prefetchedSkip) {
#if SVD_PROFILE_STAGE3
                    const int64_t publishStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                    signals.Publish(signals.GramRequest(worker),
                                    EncodeGramRequest(prefetchedToken,prefetchedSkip,prefetchedCross));
#if SVD_PROFILE_STAGE3
                    if (profileEnabled) { profile[8] += GetSystemCycle() - publishStart; ++profile[15]; }
#endif
                }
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
            const auto scratch = ScratchFor(balanced, worker, token, job, epoch);
            const bool changed = skipPair ? false :
                vec.ParametersJob(task, RoundLocalSweeps(round, localSweeps), tol, round != 0, epoch, scratch,
                                  cross ? signals.DiagonalPlane() : 0);
#if SVD_PROFILE_STAGE3
            if (profileEnabled && !skipPair) { profile[6] += GetSystemCycle() - parametersStart; ++profile[12]; }
#endif
            if (!skipPair) {
#if SVD_PROFILE_STAGE3
                const int64_t pairResultStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                signals.RecordPairResult(task, nb, epoch, changed);
#if SVD_PROFILE_STAGE3
                if (profileEnabled) { profile[7] += GetSystemCycle() - pairResultStart; ++profile[14]; }
#endif
            }
            if (changed) active = true;
            // One outstanding Apply per worker. Its acknowledgment releases
            // the B consumer. A deferred Q retains the earlier R until the
            // AIC accepts the next Apply on this lane.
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
            signals.Publish(signals.ApplyRequest(worker), ApplyRequestValue(token,changed,skipPair,rowA,rowB));
#if SVD_PROFILE_STAGE3
            if (profileEnabled) { profile[8] += GetSystemCycle() - publishStart; ++profile[15]; }
#endif
            pendingApply = token;
        } while (cursor.round == round);
        // Static per-job slots need an Apply drain at the round boundary.
        // A private ring only needs this at the end of the sweep.
        if (balanced && cursor.round < rounds) continue;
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
#endif
#if defined(__DAV_C220_CUBE__) || defined(SVD_HOST_QUEUE_TEST)
template<typename Cube>
__aicore__ inline void CubeSweep(Cube& cube, CoreSignals& signals,
    int nb, int jobs, int sweep, int64_t (&servedGram)[2], int64_t (&servedApply)[2],
    bool accumulateR = false, int logicalGroups = 0, PairSchedule schedule = PairSchedule::Static,
    BandStart band = {0,0}, bool anti=kDefaultAnti)
{
    const int group = GetBlockIdx(), groups = logicalGroups ? logicalGroups : GetBlockNum(), np = nb / 2;
    const bool balanced = schedule == PairSchedule::Balanced;
#if SVD_PROFILE_STAGE3
    const bool profileEnabled = signals.ProfileStage3Enabled();
    int64_t profile[16] = {};
#endif
    const int rounds=band.Rounds(sweep,nb), begin=band.FirstEpoch(sweep,nb);
    const bool compact=band.Compact(sweep);
    const int offset=SweepOffset(balanced?begin:sweep,1,jobs,groups,schedule);
    const int64_t count = CorePairCount(group, groups, jobs, rounds, balanced, offset);
    PairCursor gramCursor[2], applyCursor[2];
    for (int lane = 0; lane < 2; ++lane) {
        gramCursor[lane].Init(2 * group + lane, groups, jobs, balanced, offset);
        // Initialize independently. Copying a three-int cursor can generate
        // a paired stack load immediately after two separate scalar stores.
        applyCursor[lane].Init(2 * group + lane, groups, jobs, balanced, offset);
    }
    // In sweep mode either lane can be idle. Poll just the active range.
    const int firstLane = gramCursor[0].job < jobs && gramCursor[0].round < rounds ? 0 : 1;
    const int lanes = gramCursor[1].job < jobs && gramCursor[1].round < rounds ? 2 : 1;
    int64_t completed = 0;
    const bool linked=signals.LinkedRows();
    const bool joinQ=JoinShortQ(jobs,groups,cube.ComputesQ(),accumulateR);
    bool pendingQ[2] = {false, false};
    bool qChanged[2] = {false, false};
    // Queue scalar row numbers, not local copies of PairTask and PairScratch.
    // Both versions are indexed across the batch. Keep the owner lane and
    // its servedApply token fixed until the Q store completes.
    int qA[2] = {}, qB[2] = {}, qJob[2] = {}, qEpoch[2] = {};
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
    while (completed < count || pendingQ[0] || pendingQ[1] || qTasks.Outstanding()) {
#if SVD_PROFILE_STAGE3
        if (profileEnabled) ++profile[5];
#endif
        if ((++polls & 1023) == 0) {
            if (signals.Aborted()) return;
            if (GetSystemCycle() - lastProgress > 2000000000LL) { signals.Abort(); return; }
        }
        bool gramProgress = false;
        for (int lane = firstLane; lane < lanes; ++lane) {
            if (gramCursor[lane].round >= rounds || gramCursor[lane].job >= jobs) continue;
            const int worker = group * 2 + lane;
            const int64_t gramRequest = signals.Read(signals.GramRequest(worker));
            const int64_t gramToken = SVD_REUSE_GRAM_DIAGONAL ? GramToken(gramRequest) :
                                      (gramRequest < 0 ? -gramRequest : gramRequest);
            if (gramToken == servedGram[lane] + 1) {
                if (gramRequest > 0) {
#if SVD_PROFILE_STAGE3
                    const int64_t gramStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                    const auto task=CurrentPair(gramCursor[lane],nb,jobs,balanced,compact,anti);
                    // Sweep 0 does not read the cache. Its last round
                    // publishes both blocks of every pair for sweep 1.
                    const int plane = sweep || task.round==rounds-1 ? signals.DiagonalPlane() : 0;
                    cube.GramJob(task, ScratchFor(balanced, worker, gramToken, task.job, 0).index,
                                 plane, SVD_REUSE_GRAM_DIAGONAL && CrossRequest(gramRequest));
#if SVD_PROFILE_STAGE3
                    if (profileEnabled) {
                        profile[1] += GetSystemCycle() - gramStart;
                        ++profile[6];
                        if (SVD_REUSE_GRAM_DIAGONAL && plane) {
                            if (CrossRequest(gramRequest)) ++profile[14];
                            else ++profile[15];
                        }
                    }
#endif
                }
                signals.Publish(signals.GramAck(worker), gramToken);
                gramCursor[lane].Advance(groups, jobs, balanced);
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
        int64_t applyReq[2] = {0, 0}, applyTok[2] = {0, 0};
        bool applyActive[2] = {false, false};
        for (int lane = firstLane; lane < lanes; ++lane) {
            if (applyCursor[lane].round < rounds && applyCursor[lane].job < jobs) {
                applyActive[lane] = true;
                const int worker = group * 2 + lane;
                applyReq[lane] = signals.Read(signals.ApplyRequest(worker));
                applyTok[lane] = ApplyRequestToken(applyReq[lane], linked);
            }
        }
        // Service Q after publishing a new Gram, while the AIV solves it.
        // Also drain when a producer needs to submit another Apply, or has
        // finished this sweep. Never block one lane on another lane's Q.
        for (int lane = firstLane; lane < lanes; ++lane) {
            if (!pendingQ[lane]) continue;
            const int worker = group * 2 + lane;
            const int64_t token = applyActive[lane] ? applyTok[lane] : 0;
            if (!gramProgress && token != servedApply[lane] + 1 &&
                applyCursor[lane].round < rounds && GetSystemCycle() - qEnqueued[lane] < 100) continue;
            const int a=qA[lane], b=qB[lane], epoch=qEpoch[lane];
            // Invalid row ids must never index an unrelated mailbox.
            if (!ValidRowPublication(a,b,epoch,begin,rounds,jobs) ||
                static_cast<unsigned>(qJob[lane])>=static_cast<unsigned>(jobs)) {
                signals.Abort();
                return;
            }
            if (signals.Read(signals.QVersion(a)) != epoch ||
                signals.Read(signals.QVersion(b)) != epoch) continue;
            if (qChanged[lane]) {
#if SVD_PROFILE_STAGE3
                const int64_t qStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                const int job=qJob[lane], base=job/np*nb;
                // Padding has no rotation. An active request always refers
                // to two real endpoints of this matrix in this round.
                const PairTask qTask{job,epoch-begin,a-base,b-base,false};
                cube.UpdateQJob(qTask,ScratchFor(balanced,worker,servedApply[lane],job,epoch));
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
        for (int lane = firstLane; lane < lanes; ++lane) {
            if (pendingQ[lane] || !applyActive[lane]) continue;
            const int worker = group * 2 + lane;
            const int64_t applyRequest = applyReq[lane];
            const int64_t applyToken = applyTok[lane];
            if (applyToken == servedApply[lane] + 1) {
                // For a cache hit there is no Gram buffer to acquire or
                // release. Consume its sequence number here. A prefetched
                // successor (token + 1) cannot run until this point.
                if (SkipsGramMailbox(applyRequest)) {
                    if (servedGram[lane]+1 != applyToken ||
                        gramCursor[lane].round != applyCursor[lane].round ||
                        gramCursor[lane].job != applyCursor[lane].job) {
                        signals.Abort();
                        return;
                    }
                    gramCursor[lane].Advance(groups, jobs, balanced);
                    servedGram[lane] = applyToken;
                }
                const auto task=CurrentPair(applyCursor[lane],nb,jobs,balanced,compact,anti);
                const int job=task.job, round=task.round;
                const int currentEpoch=begin+round;
                const auto scratch = ScratchFor(balanced, worker, applyToken, job, currentEpoch);
                if (joinQ && applyRequest > 0) {
#if SVD_PROFILE_STAGE3
                    const int64_t applyStart = profileEnabled ? GetSystemCycle() : 0;
                    cube.ApplyBJob(task, scratch);
                    if (profileEnabled) { profile[2] += GetSystemCycle() - applyStart; ++profile[7]; ++profile[12]; }
                    const int64_t qStart = profileEnabled ? GetSystemCycle() : 0;
                    cube.UpdateQJob(task, scratch);
                    if (profileEnabled) { profile[3] += GetSystemCycle() - qStart; ++profile[8]; ++profile[11]; }
#else
                    cube.ApplyBQJob(task, scratch);
#endif
                } else {
                    if (applyRequest > 0) {
#if SVD_PROFILE_STAGE3
                        const int64_t applyStart = profileEnabled ? GetSystemCycle() : 0;
#endif
                        cube.ApplyBJob(task, scratch);
#if SVD_PROFILE_STAGE3
                        if (profileEnabled) { profile[2] += GetSystemCycle() - applyStart; ++profile[7]; ++profile[12]; }
#endif
                    } else {
#if SVD_PROFILE_STAGE3
                        if (profileEnabled) ++profile[13];
#endif
                    }
                    // In joint mode both rows' Q and B share one epoch. No
                    // successor can consume this pair before both FIX_S events.
                    // This also advances both versions for identity rotations.
                    if (joinQ) {
#if SVD_PROFILE_STAGE3
                        if (profileEnabled) ++profile[11];
#endif
                    }
                }
                const int base=job/np*nb, epoch=currentEpoch+1;
                // Deferred Q retains its independent version and is
                // ordered separately from the B release below.
                const int firstRow=base+task.a, secondRow=base+task.b;
                if (!ValidRowPublication(firstRow,secondRow,currentEpoch,begin,rounds,jobs)) {
                    signals.Abort();
                    return;
                }
                signals.Publish(signals.Version(firstRow),PublishedRow(epoch,applyRequest,false,linked));
                signals.Publish(signals.Version(secondRow),PublishedRow(epoch,applyRequest,true,linked));
                applyCursor[lane].Advance(groups, jobs, balanced);
                signals.Publish(signals.ApplyAck(worker), applyToken);
                servedApply[lane] = applyToken;
                if (accumulateR) {
                    // R was made visible before ApplyRequest; B FIX_S has
                    // now completed. The Q consumer owns this slot until
                    // its stage release, independently of ApplyAck.
                    signals.Publish(signals.RotationReady(job,round),currentEpoch+1);
                } else if (cube.ComputesQ() && !joinQ) {
                    // Inactive updates still advance Q in dependency order.
                    // Keep them as queued tasks to avoid skipping an epoch.
                    pendingQ[lane] = true;
                    qJob[lane]=job;
                    qA[lane]=firstRow;
                    qB[lane]=secondRow;
                    qEpoch[lane]=currentEpoch;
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
