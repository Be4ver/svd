#include "fused_common.hpp"
#include "fused_vector.hpp"
#include "fused_cube.hpp"
#include "core_local_pipeline.hpp"
#include "rectangular_device.hpp"
#include "rank_output_policy.hpp"
using namespace AscendC;
using namespace blocked_jacobi;

template<typename T>
__aicore__ inline void RunJacobi(
    GM_ADDR input, GM_ADDR matrix, GM_ADDR panels, GM_ADDR gram, GM_ADDR rotations,
    GM_ADDR flags, GM_ADDR scales, GM_ADDR status, GM_ADDR bout, GM_ADDR sigma, GM_ADDR vt, GM_ADDR sync,
    GM_ADDR identity, GM_ADDR q, GM_ADDR qpanels, GM_ADDR qout, GM_ADDR qorder,
    GM_ADDR accum,
    int32_t rows, int32_t cols, int32_t batch, int32_t block, int32_t maxSweeps,
    int32_t localSweeps, float tol, int32_t fixed, int32_t split, int32_t computeU, int32_t gramL0c,
    int32_t rAccumulate, int32_t logicalAic, bool preserveSmallVt = false,
    bool skipUnchangedPairs = false, bool profileStage3 = false, bool mixedStage1Stop = false,
    bool balanceHalf = false, PairSchedule schedule = PairSchedule::Static, bool gramStorage = false,
    bool reuseOutputNorms = false, int taskFlags = 0)
{
    const int workers = logicalAic * 2;
#ifdef __DAV_C220_VEC__
    const bool resident = GetBlockIdx() < workers;
    // Pre/post work uses every AIV endpoint launched by this MIX kernel.
    // The default full-topology launch gives workers == 40.
    const int prepostWorkers = workers;
    const bool prepost = resident;
#else
    const bool resident = GetBlockIdx() < logicalAic;
#endif
    TPipe pipe;
    GlobalTensor<int32_t> state;
    state.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(status) + workers * 8);
    int nb = ((rows + block - 1) / block + 1) / 2 * 2;
    if (nb < 2) nb = 2;
    const int cp = (cols + 31) / 32 * 32;
    const int jobs = batch * (nb / 2);
    CoreSignals signals;
    signals.Init(sync, workers, batch * nb, rAccumulate ? jobs : 0,
                 skipUnchangedPairs, maxSweeps, profileStage3);
    // Explicit pair order is only supported for core-local single solves.
    // Legacy global scheduling and accumulated-Q inverse maps stay paired.
    const bool anti=DecodeAntiOrder(split<0 && !rAccumulate && batch==1 ? taskFlags : 0);
    BandStart band=BandStart::Decode(taskFlags);
    if (!band.Valid(nb,maxSweeps) || !skipUnchangedPairs || sizeof(T)!=4 ||
        fixed || split>=0 || batch!=1 || rAccumulate || !gramL0c) band={0,0};
    int diagonalPlane=0;
    if (gramStorage && batch==1 && split<0 && gramL0c && !rAccumulate &&
        UseGramDiagonal(skipUnchangedPairs,sizeof(T)!=4,block,cp,nb)) {
        const int count=PairScratchCount(jobs,logicalAic,schedule==PairSchedule::Balanced);
        diagonalPlane=count*4*block*block;
    }
#ifdef __DAV_C220_VEC__
    FusedVector<T> vec;
    if (prepost) vec.Init(&pipe, input, matrix, panels, gram, rotations, flags, scales, status,
             bout, sigma, vt, identity, q, qpanels, qout, qorder, rows, cols, batch, block,
             computeU != 0, rAccumulate != 0, workers, prepostWorkers, preserveSmallVt, balanceHalf,
             reuseOutputNorms);
    if (prepost) vec.InitializeScalePartials();
    int64_t sequence = 0;
    if (resident && split < 0) {
        for (int line = GetBlockIdx(); line < signals.InitializeLines(); line += workers)
            signals.Publish(line, 0);
    }
#else
    FusedCube<T> cube;
    if (resident) cube.Init(&pipe, matrix, panels, gram, rotations, q, qpanels, block, nb, cp, computeU != 0, gramL0c != 0,
              accum, rAccumulate != 0, logicalAic, balanceHalf);
    int64_t servedGram[2] = {0, 0}, servedApply[2] = {0, 0};
#endif
    // Phase INIT_SCALE_PARTIALS: all launched AIC/AIV endpoints publish or
    // arrive; this fixed mix-wide barrier makes every AIV partial visible.
    DeviceBarrier();
#ifdef __DAV_C220_VEC__
    if (prepost) vec.Initialize();
#endif
    DeviceBarrier();
    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
        // A deferred pair cannot refill a changed diagonal. Enable reuse
        // only after the first unrestricted round visits every row block.
        if (sweep==band.passes) signals.SetDiagonalPlane(diagonalPlane);
#ifdef __DAV_C220_VEC__
        bool active = false;
        if(resident) vec.BeginMixedStage1Sweep(mixedStage1Stop);
#endif
        if (split < 0) {
#ifdef __DAV_C220_VEC__
            if (resident) active = VectorSweep(vec, signals, nb, jobs, sweep, localSweeps, tol, sequence,
                                               rAccumulate != 0, logicalAic, schedule,band,anti);
#else
            if (resident) CubeSweep(cube, signals, nb, jobs, sweep, servedGram, servedApply,
                                    rAccumulate != 0, logicalAic, schedule,band,anti);
#endif
        } else for (int round = 0; round < nb - 1; ++round) {
#ifdef __DAV_C220_VEC__
            if (resident) vec.Pack(round);
#endif
            DeviceBarrier();
#ifdef __DAV_C220_CUBE__
            if (resident) cube.Gram(0, split > 0 ? split : jobs);
#endif
            DeviceBarrier();
            // A and B are disjoint block-pair groups in this round. Both core
            // types execute useful work between the same two global barriers.
            if (split > 0) {
#ifdef __DAV_C220_CUBE__
                if (resident) cube.Gram(split, jobs);
#else
                if (resident && vec.Parameters(0, split, RoundLocalSweeps(round, localSweeps), tol, round != 0)) active = true;
#endif
                DeviceBarrier();
#ifdef __DAV_C220_CUBE__
                if (resident) cube.Apply(0, split, round);
#else
                if (resident && vec.Parameters(split, jobs, RoundLocalSweeps(round, localSweeps), tol, round != 0)) active = true;
#endif
                DeviceBarrier();
#ifdef __DAV_C220_CUBE__
                if (resident) cube.Apply(split, jobs, round);
#endif
            } else {
#ifdef __DAV_C220_VEC__
                if (resident && vec.Parameters(0, jobs, RoundLocalSweeps(round, localSweeps), tol, round != 0)) active = true;
#endif
                DeviceBarrier();
#ifdef __DAV_C220_CUBE__
                if (resident) cube.Apply(0, jobs, round);
#endif
            }
            // Every row is complete before the next round changes pairings.
            DeviceBarrier();
        }
#ifdef __DAV_C220_VEC__
        if (resident) vec.PublishActive(active,sweep+1);
#endif
#ifdef __DAV_C220_VEC__
        if (resident) vec.ReduceConvergence(sweep + 1);
#endif
        DeviceBarrier();
#ifdef __DAV_C220_VEC__
        bool converged;
        if (resident) converged = vec.Converged() || vec.MixedStage1Stopped();
        else {
            DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(state[0]);
            converged = state.GetValue(1) != 0 || (mixedStage1Stop && state.GetValue(5)!=0);
        }
#else
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(state[0]);
        const bool converged = state.GetValue(1) != 0 || (mixedStage1Stop && state.GetValue(5)!=0);
#endif
        if (split < 0 && signals.Aborted()) break;
        if (!fixed && converged) break;
    }
#ifdef __DAV_C220_VEC__
    if (resident && rAccumulate) vec.SelectAccumulatedQ(vec.CompletedSweeps());
    const bool finalize = split >= 0 || !signals.Aborted();
    if (resident && finalize) vec.FinalizeNorms();
#endif
    // FINALIZE_NORMS: all launched AIC/AIV endpoints arrive. AIV row norms
    // become visible in the temporary prefix of Bout before sort owners read.
    DeviceBarrier();
#ifdef __DAV_C220_VEC__
    if (resident && finalize) vec.FinalizeSort();
#endif
    // FINALIZE_SORT: one AIV per matrix publishes qorder and the largest norm;
    // all AIV output ranges wait until both records are visible.
    DeviceBarrier();
#ifdef __DAV_C220_VEC__
    if (resident && finalize) vec.FinalizeOutputs((taskFlags & kSkipRotatedOutput)!=0);
#endif
    // FINALIZE_OUTPUTS: drain parallel Vt/Bout/Qout and completion publication.
    DeviceBarrier();
}

extern "C" __global__ __aicore__ void blocked_jacobi_fused(
    GM_ADDR input, GM_ADDR matrix, GM_ADDR panels, GM_ADDR gram, GM_ADDR rotations,
    GM_ADDR flags, GM_ADDR scales, GM_ADDR status, GM_ADDR bout, GM_ADDR sigma, GM_ADDR vt, GM_ADDR sync,
    GM_ADDR identity, GM_ADDR q, GM_ADDR qpanels, GM_ADDR qout, GM_ADDR qorder, GM_ADDR accum,
    int32_t rows, int32_t cols, int32_t batch, int32_t block, int32_t maxSweeps,
    int32_t localSweeps, float tol, int32_t fixed, int32_t split, int32_t computeU, int32_t gramL0c,
    int32_t rAccumulate, int32_t precision, GM_ADDR rectangular, int32_t logicalAic)
{
    // ABI-compatible initQ: a non-null identity is FP32 row-major Q0 for
    // RunJacobi<float>. Null preserves identity initialization; half ignores it.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR jacobiInput=input;
    if (rectangular) {
        const __gm__ RectangularArgs* r=reinterpret_cast<__gm__ RectangularArgs*>(rectangular);
        if(r->reserved & kRectangularNativeQr) { PrepareNativeQr(r); return; }
        const uint32_t rectangularMode=RectangularMode(r->reserved);
        if(rectangularMode==3) { PrepareMixedQr2(r); return; }
        if(rectangularMode != 2) {
            // Aligned tall R is already compact row-major; consume it in place.
            if(r->m>=r->n && r->n%64==0) jacobiInput=(GM_ADDR)r->work;
            PrepareRectangular(r,jacobiInput);
            if(r->reserved & kRectangularPrepareOnly) return;
        }
    }
    const bool skipUnchangedPairs=(precision & 4) != 0;
    const PairSchedule schedule = rAccumulate || split >= 0 ? PairSchedule::Static :
        (precision & kBalancedPairs) ? PairSchedule::Balanced :
        (precision & kSweepPairs) ? PairSchedule::Sweep : PairSchedule::Static;
    const bool profileStage3 = Stage3ProfileRequested(precision);
    const int precisionMode=precision & 3;
    const bool reuseOutputNorms=ReuseOutputNorms(precision,batch,split,rectangular!=nullptr,rAccumulate!=0);
    if (precisionMode == 1)
        RunJacobi<half>(jacobiInput,matrix,panels,gram,rotations,flags,scales,status,bout,sigma,vt,sync,
            identity,q,qpanels,qout,qorder,accum,rows,cols,batch,block,maxSweeps,
            localSweeps,tol,fixed,split,computeU,gramL0c,rAccumulate,logicalAic,false,false,profileStage3,
            (precision & 16)!=0, (precision & 32)!=0 && split < 0, schedule,false,reuseOutputNorms,
            precision & (kSkipRotatedOutput | (rectangular ? 0 : kTogglePairOrder)));
    else
        RunJacobi<float>(jacobiInput,matrix,panels,gram,rotations,flags,scales,status,bout,sigma,vt,sync,
            identity,q,qpanels,qout,qorder,accum,rows,cols,batch,block,maxSweeps,
            localSweeps,tol,fixed,split,computeU,gramL0c,rAccumulate,logicalAic,precisionMode==2,
            skipUnchangedPairs,profileStage3,false,false,schedule,(precision & kGramDiagonalStorage)!=0,
            reuseOutputNorms,precisionMode==2 && !rectangular ? precision : (precision & kSkipRotatedOutput));
    if (rectangular && RectangularMode(
            reinterpret_cast<__gm__ RectangularArgs*>(rectangular)->reserved) != 1)
        FinishRectangular(reinterpret_cast<__gm__ RectangularArgs*>(rectangular),
            bout,sigma,vt,qout,qorder);
}
