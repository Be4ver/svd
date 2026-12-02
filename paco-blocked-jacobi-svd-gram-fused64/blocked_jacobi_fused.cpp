#include "fused_common.hpp"
#include "fused_vector.hpp"
#include "fused_cube.hpp"
#include "core_local_pipeline.hpp"
#include "rectangular_device.hpp"
using namespace AscendC;
using namespace blocked_jacobi;

__aicore__ inline void RunJacobi(
    GM_ADDR input, GM_ADDR matrix, GM_ADDR panels, GM_ADDR gram, GM_ADDR rotations,
    GM_ADDR flags, GM_ADDR scales, GM_ADDR status, GM_ADDR bout, GM_ADDR sigma, GM_ADDR vt, GM_ADDR sync,
    GM_ADDR identity, GM_ADDR q, GM_ADDR qpanels, GM_ADDR qout, GM_ADDR qorder,
    GM_ADDR accum,
    int32_t rows, int32_t cols, int32_t batch, int32_t block, int32_t maxSweeps,
    int32_t localSweeps, float tol, int32_t fixed, int32_t split, int32_t computeU, int32_t gramL0c,
    int32_t rAccumulate, int32_t logicalAic)
{
    const int workers = logicalAic * 2;
#ifdef __DAV_C220_VEC__
    const bool resident = GetBlockIdx() < workers;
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
    signals.Init(sync, workers, batch * nb, rAccumulate ? jobs : 0);
#ifdef __DAV_C220_VEC__
    FusedVector vec;
    if (resident) vec.Init(&pipe, input, matrix, panels, gram, rotations, flags, scales, status,
             bout, sigma, vt, identity, q, qpanels, qout, qorder, rows, cols, batch, block, computeU != 0, rAccumulate != 0, workers);
    if (resident) vec.Initialize();
    int64_t sequence = 0;
    if (resident && split < 0) {
        for (int line = GetBlockIdx(); line < signals.TotalLines(batch * nb); line += workers)
            signals.Publish(line, 0);
    }
#else
    FusedCube cube;
    if (resident) cube.Init(&pipe, matrix, panels, gram, rotations, q, qpanels, block, nb, cp, computeU != 0, gramL0c != 0,
              accum, rAccumulate != 0, logicalAic);
    int64_t servedGram[2] = {0, 0}, servedApply[2] = {0, 0};
#endif
    DeviceBarrier();
    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
#ifdef __DAV_C220_VEC__
        bool active = false;
#endif
        if (split < 0) {
#ifdef __DAV_C220_VEC__
            if (resident) active = VectorSweep(vec, signals, nb, jobs, sweep, localSweeps, tol, sequence, rAccumulate != 0, logicalAic);
#else
            if (resident) CubeSweep(cube, signals, nb, jobs, sweep, servedGram, servedApply, rAccumulate != 0, logicalAic);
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
                if (resident && vec.Parameters(0, split, localSweeps, tol, round != 0)) active = true;
#endif
                DeviceBarrier();
#ifdef __DAV_C220_CUBE__
                if (resident) cube.Apply(0, split, round);
#else
                if (resident && vec.Parameters(split, jobs, localSweeps, tol, round != 0)) active = true;
#endif
                DeviceBarrier();
#ifdef __DAV_C220_CUBE__
                if (resident) cube.Apply(split, jobs, round);
#endif
            } else {
#ifdef __DAV_C220_VEC__
                if (resident && vec.Parameters(0, jobs, localSweeps, tol, round != 0)) active = true;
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
        if (resident) converged = vec.Converged();
        else {
            DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(state[0]);
            converged = state.GetValue(1) != 0;
        }
#else
        DataCacheCleanAndInvalid<int32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(state[0]);
        const bool converged = state.GetValue(1) != 0;
#endif
        if (split < 0 && signals.Aborted()) break;
        if (!fixed && converged) break;
    }
#ifdef __DAV_C220_VEC__
    if (resident && rAccumulate) vec.SelectAccumulatedQ(vec.CompletedSweeps());
    if (resident && (split >= 0 || !signals.Aborted())) vec.Finalize();
#endif
    DeviceBarrier();
}

extern "C" __global__ __aicore__ void blocked_jacobi_fused(
    GM_ADDR input, GM_ADDR matrix, GM_ADDR panels, GM_ADDR gram, GM_ADDR rotations,
    GM_ADDR flags, GM_ADDR scales, GM_ADDR status, GM_ADDR bout, GM_ADDR sigma, GM_ADDR vt, GM_ADDR sync,
    GM_ADDR identity, GM_ADDR q, GM_ADDR qpanels, GM_ADDR qout, GM_ADDR qorder, GM_ADDR accum,
    int32_t rows, int32_t cols, int32_t batch, int32_t block, int32_t maxSweeps,
    int32_t localSweeps, float tol, int32_t fixed, int32_t split, int32_t computeU, int32_t gramL0c,
    int32_t rAccumulate, GM_ADDR rectangular, int32_t logicalAic)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    GM_ADDR jacobiInput=input;
    if (rectangular) {
        const __gm__ RectangularArgs* r=reinterpret_cast<__gm__ RectangularArgs*>(rectangular);
        // Aligned tall R is already compact row-major; consume it in place.
        if(r->m>=r->n && r->n%64==0) jacobiInput=(GM_ADDR)r->work;
        PrepareRectangular(r,jacobiInput);
    }
    RunJacobi(jacobiInput,matrix,panels,gram,rotations,flags,scales,status,bout,sigma,vt,sync,
        identity,q,qpanels,qout,qorder,accum,rows,cols,batch,block,maxSweeps,
        localSweeps,tol,fixed,split,computeU,gramL0c,rAccumulate,logicalAic);
    if (rectangular) FinishRectangular(reinterpret_cast<__gm__ RectangularArgs*>(rectangular),
        bout,sigma,vt,qout,qorder);
}
