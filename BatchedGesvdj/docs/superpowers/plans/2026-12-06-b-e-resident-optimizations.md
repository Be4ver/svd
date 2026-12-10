# BatchedGesvdj Resident Optimizations B–E Implementation Plan

> **For agentic workers:** Execute this plan inline in the current task, one milestone at a time, with the B-to-E order and validation gates below. Use checkbox steps to track progress.

**Goal:** Continue the validated pure-AIV resident path with full-panel rotation fusion, cheaper Jacobi norm updates, direct UB initialization, and lower-sweep/short-tail execution while preserving `B_rot = Q * A` accuracy for all supported shapes and batches.

**Architecture:** Keep the 20-core/40-AIV launch and existing AIC queue protocol for nonresident work. Make resident-only changes in `SmallRotation` and `SmallVector`, with explicit UB ranges for B panels, Q panels, coefficients, angle fields, and scratch. Each algorithmic milestone remains independently buildable and must pass functional, high-condition, and benchmark checks before the next milestone starts.

**Tech Stack:** Ascend C / CANN 8.2.RC1, Ascend 910B3, device 0, C++17 host contract tests, Python NPU validation and benchmark tools.

**Spec:** User-provided request pasted in the task on 2026-12-06, sections B–E and the validation criteria.

## Global Constraints

- Keep all SSH operations serialized; load `set_env.sh` and prepend the three specified driver library directories before each build or device run.
- Preserve `/tmp/batched_gesvdj_step0_main`, `/tmp/batched_gesvdj_step2_main`, `/tmp/BatchedGesvdj_backup_20261204.tar.gz`, and the phase3 binary created for Task A.
- Preserve full-panel vector repeats; do not introduce per-pair short-repeat rotations or unrefined `Rsqrt` angle calculations.
- Keep `1 <= m,n <= 32`, `batch >= 1`, the current CLI, `sigma < 5e-5`, all other maximum errors `< 2e-4`, and 100% convergence at `κ=1e6..1e8`.
- After each milestone, build on `server`, run `python3 -m unittest discover -s tests -p 'test_*.py'`, run all 28 edge cases, compare the same 18 cases against phase3 and step2, run the 8 high-κ cases, and record the six GPU batch points for 8×8/16×16/24×24/32×32.

## Task B: Fuse Full-Panel Rotations and Double-Buffer Order32 Q

**Files:**
- Modify: `small_rotation.hpp`
- Modify: `small_path_contract.hpp` only if a constexpr UB-range contract is needed
- Test: `tests/small_contract_cli.cpp` and `tests/test_small_contract.py`

- [x] Add a failing UB contract test proving that Order32 Q has two disjoint 8,192-float panel buffers and that all live ranges fit within the 184 KiB allocation.
- [x] Verify the installed CANN 8.2.RC1 `MulAddDst` signature and use the already-compiled repository patterns to establish its destination-accumulate semantics.
- [x] Replace each resident B/Q `Mul + Mul + Sub/Add` pair with full-panel `Mul + MulAddDst`, using the already-broadcast coefficient vectors and an explicit safe source/destination schedule.
- [x] For square panels, compute both positive-sine V updates before negating the shared sine coefficients once, then compute both U updates; for rectangular panels, preserve separate B and Q coefficient widths and re-broadcast at the required boundary.
- [x] Add the second Order32 Q panel in a resident-only UB region, move resident angle metadata to a disjoint region if needed, alternate panel ownership without a full `CopyRotationBuffer` inside each round, and preserve compact row-major Q at finalization.
- [x] Remove `rotTmp_` only after every resident use is replaced; retain nonresident Gram index preparation only for paths that actually execute it.
- [x] Run the full milestone validation suite and compare instruction/workset ranges and timings against the Task A binary.

## Task C: Incremental Norm-Squared Updates with Cancellation Fallback

**Files:**
- Modify: `small_rotation.hpp` and `rotation_angles.hpp` only if a reusable exact-refresh helper is needed
- Test: `tests/small_contract_cli.cpp`, `tests/test_small_contract.py`, and `tests/validate_high_kappa.py`

- [ ] Add a failing contract test for norm-state initialization, pivot-pair rotation updates, and cancellation fallback thresholds.
- [ ] At the beginning of each resident sweep, compute exact squared row norms for every active pivot row and retain `u·v` as the only per-round dot product.
- [ ] Update the two squared norms using the rotation recurrence; refresh both norms exactly when either updated norm is negative or falls below one quarter of its previous value.
- [ ] Keep the existing `Sqrt + Div` angle path and refresh exact norms at every new sweep.
- [ ] Run all eight κ cases and all edge cases; reject the optimization if any `sigma` or orthogonality/Q bound regresses.
- [x] Measure mean and maximum sweep counts and latency against the preceding B binary.`r`n`r`n**Outcome (2026-12-07):** The incremental norm implementation passed host tests, all 28 edge cases, and all eight high-κ cases, but it was rejected on performance. Its mean same-input latency was 1.443× phase3 and 1.318× step2; the 24 GPU comparison points averaged 1.257× the Task B latency with unchanged mean sweeps. The experiment and results are archived under `artifacts/taskC-norm-cache-20261206/`; Task C changes were removed before proceeding.

## Task D: Direct AIV UB Initialization and Resident Finalization

**Files:**
- Modify: `small_vector.hpp`, `small_rotation.hpp`, `small_kernel.hpp`, and `main.cpp` only where resident-only buffers or launch work are removed
- Test: `tests/npu_edge_cases.py` and a focused direct-resident initialization test

- [x] Add a failing test for the resident-path buffer contract: input is loaded into UB, normalized there, row-permuted there, packed directly into cyclic B panels, and Q=P is constructed in the matching panel layout.
- [x] Preserve AIC/AIV synchronization for prelude sweeps; for orders with zero prelude sweeps, let AIC exit without queue turnover and let AIVs claim resident matrix chunks using one verified static partition or atomic-counter variant.
- [ ] Compare static chunk assignment with an atomic counter on `batch=1,16,256,1024,4096,65536`; keep the faster variant only if completion counts remain exact.
- [x] Store scale data in UB through finalization, write outputs directly from UB, and remove only GM staging buffers/uploads proven unused on every nonresident path.
- [x] Validate odd batch tails, rectangular `colsPad`, Q/no-Q, sort/no-sort, repeated launches, and the entire edge suite.
- [x] Record preparation, resident compute, finalization, and total launch latency separately for small and large batches.

**Implementation notes (2026-12-07):** The direct AIV path uses a statically verified 40-worker partition and UB scales; the final E-default build passed 29 edge cases including Order16 `16x32` with an odd tail, 8 high-κ cases, and 18 same-input comparisons against both phase3 and step2. The profile records preparation, resident, and finalization cycles separately. With E defaults, the 18-point geometric mean latency ratio was `1.007x` against phase3 and `0.897x` against step2. All 24 requested GPU comparison points completed; the NPU is faster on every 8x8 point and on 16x16 at batches 256 and above. The 16x16 points at batches 1 and 16 and all 24x24/32x32 points are slower. The static partition produced exact completion counts at all six requested batches. A direct comparison with a GM atomic-counter implementation was not run because no verified integer work-claim primitive was found in the installed CANN headers.

## Task E: Sweep Reduction and Long-Tail Lane Compression

**Files:**
- Modify: `small_rotation.hpp`, `small_vector.hpp`, and `small_path_contract.hpp`
- Test: `tests/validate_high_kappa.py`, `tests/npu_edge_cases.py`, and focused row-order/lane-state contract tests

- [x] Add contract coverage for supported early-sweep reorder points and retain the existing row/Q mapping checks.
- [x] Implement optional Sort32 reordering after the first or second sweep, applying the same permutation to B and Q.
- [x] Compare no-reorder, first-sweep reorder, and second-sweep reorder on 24×24 and 32×32 at κ=1e6 and κ=1e8; retain only variants that improve average/max sweeps without accuracy loss.
- [x] Test long-tail lane compaction and remove the prototype after it increased sweeps and failed to improve latency.
- [x] Run all eight high-κ cases, all 29 edge cases (the original 28 plus the Order16 rectangular scale-boundary case), all 18 same-input comparisons against each of phase3 and step2, and all 24 requested GPU shape/batch points; record mean/max sweeps and kernel latency.

**Experiment notes (2026-12-07):** Early `Sort32` reordering preserves each matrix's row/Q permutation and passed the eight high-κ cases. On batch 320, after-sweep-1 reorder reduced Order24 average/max sweeps from `12.41/16` to `2.59/5` at κ=1e6 and `13.33/16` to `3.33/5` at κ=1e8. After-sweep-2 was slightly better for Order24 (`2.45/5`, `3.24/5`). For Order32, after-sweep-1 was better than after-sweep-2: `3.80/5` and `3.19/5` versus `3.88/5` and `3.72/5`. The defaults are sweep 2 for Order24 and sweep 1 for Order32. Both retained variants passed FP64 accuracy checks. The final implementation uses the sweep-level reorder; it does not conditionally swap rows within every activated pair. A lane-compaction prototype was tested and removed: although outputs matched to below `6e-8`, it increased Order32 average sweeps to `13.76` and `15.01`, compared with `3.80` and `3.19` without compaction, and did not improve event time. Final device build, six host tests, 29 edge cases, eight high-κ cases, both 18-case same-input comparisons, and all 24 GPU points completed with the selected defaults.

