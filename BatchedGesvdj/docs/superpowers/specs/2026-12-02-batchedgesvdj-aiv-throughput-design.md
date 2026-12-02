# BatchedGesvdj AIV Throughput Optimization Design

**Date:** 2026-12-02

**Target:** Ascend 910B3, CANN 8.2.RC1 (`8.2.0.0.201`), mixed AIC/AIV kernel

**Scope:** `1 <= m,n <= 32`, with priority on Gram orders 16 and 32.

## Goal and baseline

Increase throughput for 16x16 and 32x32 batches by issuing longer AIV vector operations over independent pivot directions and matrices, while reducing redundant AIC/AIV queue handoffs and preserving accuracy and output behavior. Keep the current 3/4/5 Gram-prelude policy for orders 8/16/32, active-pivot thresholding, per-matrix convergence, `max-sweeps`, optional Q, host sorting, and compact outputs.

The existing CANN 8.2.RC1 results establish the comparison points. For 16x16, batch 4096, kappa=1e8, the NPU takes 14.956 ms versus 5.330 ms on GPU; both results pass the recorded accuracy status. For 32x32 batch 16, kappa=1e8, the NPU takes 6.210 ms versus 0.456 ms on GPU for the valid default-tolerance case. The 32x32 batch-4096 GPU rows are marked `BAD_RESIDUAL`; they are retained for diagnosis but are not treated as accuracy-qualified performance targets. Inputs and test metadata are in `artifacts/fixed-prelude-20261202` and `artifacts/selected-ok-default-20261202`.

## Current dataflow and limiting work

AIV0/AIV1 initialize disjoint matrices and publish per-worker initialization tokens. Each AIC waits for its two local AIV endpoints, computes `B*B^T` into per-slot GM Gram buffers using Cube and FixPipe, and publishes queue descriptors. The paired AIV loads up to K Grams into UB, computes the 3/4/5 cyclic Jacobi prelude, accumulates a composite R, and publishes it through GM. AIC applies R to B and optional Q. AIV then loads B/Q into resident UB, performs one-sided Jacobi sweeps, and finalizes sigma, Vt, and optional Q output.

The 32-order Gram UB batch width is K=8, but the expanded cosine/sine coefficient workspace is 2048 FP32 values per plane. One 32-order matrix needs 512 values per plane, so the current repeat group is four matrices and each K=8 round is split into two groups. Each Gram round performs angle gathers plus full-matrix permutation gathers for Gram and R. The resident tail loops through all i<j pairs serially; order 32 therefore executes 496 pair iterations per sweep, each with three `WholeReduceSum` operations over the matrix batch. The queue reader also invalidates and synchronizes the same ready descriptor once for its state and again in `ReadQueueEntry`.

Prior experiments do not support simply moving more fixed sweeps or the entire one-sided solver to resident AIV. The fixed-10 prelude was 7–34% slower than the current hybrid on recorded 16/32 cases. The all-resident one-sided path was about even with the hybrid on 32x32 and failed to converge within 100 sweeps for one 16x16 case.

## Recommended design

### 1. Measure each engine and queue phase

Add an opt-in profiling result for per-worker cycles spent in AIV Gram rotations, AIV resident tail, queue polling/publication, AIC Gram generation, and AIC rotation application. Keep the normal output semantics unchanged and ensure the profile path is disabled for ordinary timing runs. Use `GetSystemCycle`, which is already used by the queue timeout path, and publish counters through a dedicated aligned workspace or reserved profiling output so AIC and AIV writers never overlap. Report maximum and median worker cycles as well as ACL event time.

This first measurement determines whether the resident pair loop, Gram gather/update, or GM mailbox polling dominates each shape. It also provides a before/after signal for later stages rather than relying on total kernel time alone.

### 2. Use the full K=8 Gram batch for order 32

Give each cosine and sine plane `K*d*d/2` FP32 slots. Reuse the existing `rNext` workset during the lifetime in which it holds expanded rotation coefficients; each plane occupies `worksetFloats/2`, so both planes exactly fit in `rNext` for all supported orders:

- order 8, K=32: 1024 floats per plane;
- order 16, K=16: 2048 floats per plane;
- order 32, K=8: 4096 floats per plane.

For order 32, pack the per-chunk rotation temporary into `tmp_` as `[K, chunkWidth]`; its maximum live footprint is `8*64=512` FP32 values. Use different repeat strides for this compact scratch, the matrix-major source/destination, and the expanded coefficient plane. Broadcast coefficients for the complete K group, then execute each vector repeat over all eight matrices. `RotateRowsBatch` must not write into `rNext` while coefficients are live. After a rotation consumes its coefficients, `GatherGramBatch` may reuse the full `rNext` workset for batched index construction; rebroadcast the coefficient planes before the next rotation. This is a temporal alias: the coefficient and gather-index ranges are never live simultaneously. Orders 8 and 16 retain their currently measured rotation scratch path. Preserve the current matrix-major Gram layout and gather maps.

The UB allocation remains 184 KiB. Add compile-time range assertions for both coefficient planes, compact rotation temporary, index scratch, maps, and parameter storage. Every plane starts at an eight-FP32 boundary; all AIV stores and repeat strides remain 32-byte aligned. AIV is the sole owner of these UB ranges.

### 3. Batch independent resident-tail rotations

Replace the resident tail's lexicographic scalar pair loop with a cyclic round-robin matching: each of d-1 rounds contains d/2 disjoint pivot pairs, and every unordered pair appears once per sweep. Pack one round's row pairs into a pair-major UB view so pair and matrix are the repeat dimensions of the dot-product reductions and row rotations. Keep B and optional Q in the resident UB path and apply the same coefficients to both. Keep each matrix's active mask and completed-sweep count independent; a converged matrix remains masked while other matrices in its vector batch continue.

Reuse the existing `trans` and `rNext` worksets for pair staging and inverse placement, with no new GM round trip. After a forward Gather consumes its 8192 byte-offset indices, `rNext[0..4096)` may hold one 4096-float product panel at a time (`u*u`, then `v*v`, then `u*v`); rebuild the required inverse Gather indices in `rNext` after the product reductions have consumed the scratch. The 512-float `tmp_` scratch cannot hold a full panel. Before adopting this path, compare its gather calls and bytes against the existing resident path. Keep it only when AIV cycle measurements show that the longer pair-by-matrix vector operations outweigh the packing cost. If packing does not win, retain the current tail and ship the full-width Gram and queue improvements independently.

The total sweep count remains tolerance-driven, capped by `max-sweeps`; no fixed sweep count is introduced as a convergence condition. The `--fixed-sweeps` mode retains its existing semantics.

### 4. Remove a redundant mailbox invalidation

When an AIV observes a ready queue head, read the descriptor payload from the same aligned 64-byte line after the first `DataCacheCleanAndInvalid` and `DataSyncBarrier<MemDsbT::DDR>`. Do not call the current `ReadQueueEntry` path that repeats the state-line invalidation. The AIC and AIV continue to use the existing GM descriptor ownership, DCCI, and DDR ordering. No new cross-core synchronization or unverified local barrier is added.

## Ownership and synchronization contract

| Buffer / phase | Producer and consumer | Layout and valid range | Completion rule |
|---|---|---|---|
| `matrix` GM | AIV initialization -> local AIC Cube; after apply, AIC -> local AIV | `[batch,d,32]`, valid input rows/columns only | AIV init token; queue descriptor after AIC FixPipe completion |
| `gram` GM slot | local AIC Cube -> its lane AIV | `[d,d]` FP32 at `slot*d*d`; only active 16/32-order slots | AIC FixPipe completion, descriptor ticket/state publication |
| `G`, `R`, `trans` UB | lane AIV owns through Gram solve | matrix-major `[K,d,d]`; count <= K | AIV vector/MTE events already used by current solver |
| `rNext` UB | lane AIV owns; coefficient plane alias or gather-index scratch, by phase | `[K*d*d]` FP32 / uint32; cosine `[0,K*d*d/2)`, sine `[K*d*d/2,K*d*d)` | Rotation reads finish before Gather writes indices; Gather finishes before the next coefficient broadcast |
| queue descriptor GM | AIC publishes work/result ownership; matching AIV consumes | one 64-byte cache line per slot, with ticket, matrix, sweep, lane, active count, state | existing DCCI + DDR barrier ordering; state line is read once per ownership transfer |
| `rotations` GM slot | lane AIV -> local AIC | `[d,d]` FP32 composite R | AIV MTE3 completion before result-state publication |
| optional `q` GM | AIV init -> AIC apply -> AIV finalize | `[batch,d,d]` FP32 | same local queue phase ownership as B; no concurrent writer |

The launch remains 20 AIC endpoints and 40 AIV endpoints. Each AIC synchronizes only with its paired AIV0/AIV1 through existing local queue/mailbox lines. There is no device-wide or cross-core barrier. Instrumentation must use separate output slots for AIC and each AIV; it must not introduce a new shared counter writer.

## Tests and acceptance

Add contract tests before production edits for: full coefficient repeat widths (32/16/8), coefficient/index alias range boundaries, all pairings appearing once in each cyclic sweep, odd queue tails, partial K batches, mixed per-matrix convergence, `max-sweeps`, and alignment/range invariants. Run the existing contract suite on the host.

On the CANN 8.2.RC1 server, rebuild and test 8/16/32 Gram orders, including 16x16 and 32x32 square and rectangular batches, batch tails, optional Q, sorted/unsorted outputs, zero/rank-deficient matrices, and matrices with different convergence times in one AIV batch. Validate each case against an independent FP64 SVD and the existing reconstruction/orthogonality checks.

Benchmark the same input hashes, batch, tolerance, sweep cap, sort/Q options, warmups, and event samples as the saved baseline. Report GPU and NPU times on the same row only when the GPU result status is OK and tolerance is default; include GPU/NPU speedup, AIV batch width, sweeps, FP64 error, and engine/queue cycle breakdown. A stage is accepted only if it preserves accuracy and reduces measured 16/32 NPU time without regressing 8x8 beyond measurement noise.

## Risks and fallback

The full-width rotation alias is sensitive to the live range of `rNext`; compile-time buffer assertions and NPU tests must exercise every order and partial batch. Pair-major resident staging could add more permutation cost than it removes; profile it independently and retain the current resident tail if it loses. The stable coefficient formula and active masks remain unchanged in the first implementation pass so that performance conclusions are not confounded by a numerical-method change.