# BatchedGesvdj AIV Throughput Optimization Implementation Plan

> **For agentic workers:** Execute the tasks in order. Each task uses TDD and commits its own verified changes.

**Goal:** Improve Ascend 910B3 throughput for 16x16 and 32x32 batched SVD by widening AIV Gram repeats, batching independent resident Jacobi pivots across matrices, and reducing duplicate queue synchronization.

**Architecture:** Preserve the current mixed AIC/AIV design and 3/4/5 Gram prelude. For order 32, place full-K cosine/sine coefficient planes in the otherwise-live `rNext` workset, rebroadcasting after its use as Gather index scratch, and use packed per-chunk scratch so AIV vectors cover all K=8 matrices. For the resident order-32 tail, process cyclic disjoint pivot matchings by staging pair rows in `trans`, computing all pair/matrix angles in one repeated-vector batch, applying the coefficients to B and optional Q, and gathering rows back. Keep the order-16 path unchanged unless measured data supports a separate change.

**Tech Stack:** Ascend C / CANN 8.2.RC1; C++17 host contract tests; Python benchmark and NumPy FP64 validation; 910B3 mixed AIC/AIV kernel.

**Spec:** `BatchedGesvdj/docs/superpowers/specs/2026-12-02-batchedgesvdj-aiv-throughput-design.md`

## Global Constraints

- Support only `1 <= m,n <= 32`; preserve compact output, optional Q, host sorting, tolerance, and max-sweeps semantics.
- Keep 20 AIC and 40 AIV endpoints; do not add cross-core synchronization.
- Preserve 3/4/5 AIC/AIV prelude sweeps for Gram orders 8/16/32 and active-threshold behavior.
- Keep UB allocation at 184 KiB, every vector/Gather workspace 32-byte aligned, and every alias range nonoverlapping while live.
- Verify on server CANN 8.2.RC1 (`8.2.0.0.201`) and report only accuracy-qualified GPU comparisons as wins/losses.

---

### Task 1: Add host-checkable layout and cyclic matching contracts

**Files:**
- Modify: `BatchedGesvdj/small_path_contract.hpp`
- Modify: `BatchedGesvdj/tests/small_contract_cli.cpp`
- Test: `BatchedGesvdj/tests/test_small_contract.py`

- [ ] Add constexpr helpers for the full Gram rotate repeat width, coefficient plane length, compact order-32 chunk scratch length, and cyclic pivot pair `(round,pair) -> (row0,row1)`. Expected widths are 32, 16, and 8 for Gram orders 8, 16, and 32. The order-32 coefficient planes each contain 4096 FP32 values and exactly occupy its 8192-float `rNext` workset together.
- [ ] Add literal tests: all unordered row pairs occur exactly once over `d-1` rounds; each round contains `d/2` disjoint pairs; invalid orders/rounds/pair indices are rejected; the order-32 compact vector scratch is 512 floats; pair maps for a partial resident count remain independent of tail count.
- [ ] Run the host contract suite before production edits and verify that the expected repeat-width/pair-contract assertions fail against the old implementation.
- [ ] Implement only the constexpr helpers needed by Tasks 2 and 4, then rerun the host contract test.
- [ ] Commit as `test: define batched Jacobi scheduling contracts`.

### Task 2: Run all eight order-32 Grams in one AIV vector repeat

**Files:**
- Modify: `BatchedGesvdj/small_rotation.hpp`
- Modify: `BatchedGesvdj/small_path_contract.hpp`
- Test: `BatchedGesvdj/tests/small_contract_cli.cpp`

- [ ] Change order-32 repeat group size from four to the full K=8 and add host-checked range calculations for the coefficient planes and compact scratch.
- [ ] For order 32, alias cosine and sine planes into `rNext` at `[0,4096)` and `[4096,8192)`. Before each Gram/R row rotation, rebroadcast the coefficient planes because the preceding `GatherGramBatch` uses all of `rNext` as its index array.
- [ ] Change order-32 `RotateRowsBatch` to use `tmp_` as `[K,chunkWidth]` scratch, at most 512 floats. Set the scratch output repeat stride to `chunkWidth/8`, while retaining matrix-major source/destination strides and coefficient-plane source stride. Do not write `rNext` until the vector operation has consumed the coefficient plane.
- [ ] Keep order 8 and 16 rotations unchanged. Add compile-time assertions for all live UB ranges and alignment.
- [ ] Run host contract tests, compile on CANN, run 16/32 NPU Gram cases, and compare FP64 residuals against the pre-change inputs.
- [ ] Commit as `perf: use full AIV batch for order-32 Gram rotations`.

### Task 3: Read each ready queue descriptor line once

**Files:**
- Modify: `BatchedGesvdj/queue_protocol.hpp`
- Modify: `BatchedGesvdj/small_task_queue.hpp`
- Modify: `BatchedGesvdj/small_vector.hpp`
- Modify: `BatchedGesvdj/main.cpp`
- Modify: `BatchedGesvdj/tests/npu_edge_cases.py`
- Modify: `BatchedGesvdj/tests/small_contract_cli.cpp`

- [ ] Add a host-testable descriptor decoder for words 0..7 and verify each field against literal values. Add `ReadQueueHead` to invalidate/synchronize a 64-byte descriptor line once, return its mailbox state, and decode payload words 1..7 from that same observation.
- [ ] In AIV polling, keep the selected head payload with its ready state. Pass it to `ReadQueueBatch`, which skips re-invalidating/re-reading slot 0 and only invalidates the remaining batch descriptors. Preserve state/ticket validation, per-lane ownership, DCCI direction, DDR barriers, and queue publication format.
- [ ] Export the existing host-checked `completed_matrices` and per-worker completed counts in `metrics.json`; have the NPU edge runner assert their sum equals batch and record `validated_matrices=batch` plus individual event samples. Compile and run repeated queue-tail and mixed-convergence cases; confirm every matrix output passes FP64 validation.
- [ ] Commit as `perf: remove duplicate queue descriptor invalidation`.

### Task 4: Batch order-32 resident tail pivots across rows and matrices

**Files:**
- Modify: `BatchedGesvdj/small_rotation.hpp`
- Modify: `BatchedGesvdj/small_path_contract.hpp`
- Modify: `BatchedGesvdj/tests/small_contract_cli.cpp`

- [ ] Add a dedicated order-32 resident solver branch; leave order 8 and 16 code intact. For each sweep use the tested cyclic `d-1` matching schedule. In a round, pack the `d` paired rows into `[u pairs][v pairs][Kpad][32]` in `trans` using byte-offset Gather indices in `rNext`.
- [ ] Compute `u*u`, `v*v`, and `u*v` for all `d/2 * Kpad` rows, then issue three repeated `WholeReduceSum` operations. After forward Gather has consumed the 8192 byte-offset indices, reuse `rNext[0..4096)` as product scratch for one full pair/matrix/column panel at a time; each of `u*u`, `v*v`, and `u*v` occupies 4096 floats. `tmp_` is only 512 floats and cannot hold this panel. Before each inverse Gather, rebuild all required indices in `rNext`. Use the existing 2048-float parameter range as 16 fields of 128 pair/matrix values; run angle instructions as two 64-element vector repeats. Mask padded tail matrices and preserve a distinct active accumulator per pair/matrix across the sweep.
- [ ] Apply each pair's already-computed coefficients to all Kpad matrices using one vector repeat per paired-row set, then repeat the same rotation for Q when enabled. Gather B and Q back to their original resident row layouts. Do not transfer B/Q through GM between rounds.
- [ ] Add a constexpr resident-lane participation helper and contract tests for padded K lanes and completed matrices, in addition to the existing cyclic pair coverage; run the suite before implementation and confirm it catches a duplicate/missing pair or padding participation.
- [ ] Build and run order-32 cases with batch counts 1, 7, 8, 9, 17, and 321; include optional Q, zero/rank-deficient members, different convergence times, max-sweeps, and rectangular input. Validate B/Q, sigma and Vt with independent FP64 SVD.
- [ ] Compare AIV event time and Gather calls/bytes against the old resident tail on identical input. Keep the batched branch only if it is accurate and improves measured order-32 time; otherwise revert this task alone and retain Tasks 2 and 3.
- [ ] Commit as `perf: batch order-32 resident Jacobi pivots` if it wins.

### Task 5: Instrument phases, benchmark, and document results

**Files:**
- Modify: `BatchedGesvdj/main.cpp`
- Modify: `BatchedGesvdj/small_kernel.hpp`
- Modify: `BatchedGesvdj/small_vector.hpp`
- Modify: `BatchedGesvdj/queue_protocol.hpp`
- Modify: `BatchedGesvdj/README.md`
- Create: `BatchedGesvdj/artifacts/aiv-throughput-20261202/`

- [ ] Add separate aligned per-endpoint counters for AIC Gram, AIC apply, AIV Gram, AIV resident tail, and empty queue polling. Each AIC/AIV writes only its own counter line; use `GetSystemCycle` around existing phases and the current DDR publication protocol. Do not add barriers or shared atomic updates.
- [ ] Export counters in `metrics.json` and keep ACL event timing as the primary kernel measurement. Report median/max endpoint cycles without enabling debug logging in the timed loop.
- [ ] On the server, build with CANN 8.2.RC1 and run the 8/16/32 boundary and rectangular NPU suite plus independent FP64 validation. Re-run the fixed-prelude and all `status=OK`, `tol=default`, `gesvdjBatched` result.csv cases using the saved input hashes where available.
- [ ] Record batch, UB width, sweeps, GPU/NPU time, GPU/NPU speedup, convergence, max FP64 error, and phase cycle breakdown; mark GPU `BAD_RESIDUAL` rows as non-comparable.
- [ ] Commit as `perf: report BatchedGesvdj engine phase timings`.


### Task 6: Precompute resident Gather lane templates before the device timer

**Files:**
- Modify: `BatchedGesvdj/small_path_contract.hpp`
- Modify: `BatchedGesvdj/tests/small_contract_cli.cpp`
- Modify: `BatchedGesvdj/main.cpp`
- Modify: `BatchedGesvdj/small_kernel.hpp`
- Modify: `BatchedGesvdj/small_vector.hpp`
- Modify: `BatchedGesvdj/small_rotation.hpp`

- [ ] Add a host/device constexpr byte-offset helper for `[lane][column]`, where lanes `>= residentCount` map safely to source lane 0. Add literal tests for resident counts 1, 7, and 8, including first/last columns and padded lanes; run host RED before production edits.
- [ ] In `main.cpp`, construct eight fixed `[8,32]` uint32 templates (one per `tailCount=1..8`) and upload the 8-KiB table before recording any ACL timing events. Include schedule bytes and layout in `metrics.json`.
- [ ] Pass the immutable template GM address through the existing launch argument chain. Only the AIV reads it; AIC does not access it. At the start of each order-32 resident chunk, use one aligned 1-KiB MTE2 copy into `broadcast_[256..512)` and its existing `MTE2_V` completion event. This range does not overlap the resident coefficients in `broadcast_[0..136)` or `RotateResidentRows` scratch.
- [ ] Remove the per-round 256 scalar `SetValue` base-template loop; retain only vector `Adds` that apply each cyclic pair's row base. Do not transfer the full 8192-entry index map on every round.
- [ ] Build with CANN 8.2.RC1 and compare same-input baseline, Task 4, and host-template candidate for batch 321 mixed convergence and batches 1/7/8/9/17. Verify event timers start after the template H2D upload, worker completion counts sum to batch, all FP64 outputs remain valid, and speed improves or stays within noise relative to Task 4. Revert this task alone if the extra MTE2 setup loses.
- [ ] Commit as `perf: preload resident gather index templates` if it wins.

## Dependency notes

- Task 1 precedes Tasks 2 and 4 because it owns their host-side scheduling and memory-range contracts.
- Task 2 and Task 3 touch separate production files and can be implemented independently after Task 1.
- Task 4 is an isolated order-32 branch; failure or regression must not roll back Tasks 2 or 3.
- Task 5 depends on the final kernel schedule and records a fresh same-server comparison.
- Task 6 depends on Task 4 and changes the kernel argument chain; it must complete before Task 5 records final phase timing.