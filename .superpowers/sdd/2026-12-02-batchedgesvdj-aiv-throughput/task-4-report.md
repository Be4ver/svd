# Task 4 report

## Implementation

The order-32 resident tail now has a dedicated cyclic-pair branch. It gathers paired B rows once per round for batched pair-by-matrix dot products, computes thresholds and Givens coefficients for 128 pair/matrix values in two 64-lane repeats, and rotates the original resident B and optional Q rows directly. Order 8 and 16 stay on the existing resident solver. Resident-lane participation contracts cover valid lanes, padded lanes, completed matrices, and invalid lane indices.

The candidate uses 31 full-panel Gather operations per sweep, one for each cyclic round. Each gathers 8192 FP32 values, or 32 KiB. The prior resident tail used no Gather operations. The candidate removes the former Gather round-trips by updating resident B/Q directly after each round's coefficients are available.

## Host RED/GREEN

- RED: the new literal lane-participation assertions failed to compile because `SmallResidentLaneParticipates` was not defined.
- GREEN: `python -m unittest discover -s BatchedGesvdj/tests -p 'test_*.py'` passed (`Ran 1 test`, `OK`).
- `git diff --check` passed.

## CANN and NPU evidence

The parent session built the candidate successfully with CANN 8.2.RC1 and validated outputs against independent FP64 SVD. All timing pairs below use identical input per baseline/candidate pair, Q enabled, sorting enabled, default tolerance, and four post-warmup samples from five total runs.

| Batch / case | Baseline ms | Candidate ms | Baseline / candidate sweeps | Maximum FP64 error |
|---|---:|---:|---:|---:|
| 1 | 1.66843 | 1.47869 | 8 / 9 | 5.51e-6 |
| 7 | 2.15267 | 1.76328 | 9 / 10 | 6.26e-6 |
| 8 | 2.58887 | 1.75815 | 10 / 10 | 6.35e-6 |
| 9 | 2.12898 | 1.47749 | 9 / 9 | 6.39e-6 |
| 17 | 2.58152 | 1.76142 | 10 / 10 | 5.88e-6 |
| 321 mixed convergence | 6.72861 | 4.79417 | 10 / 11 | 6.47e-6 |

The full edge suite also passed with these candidate measurements and maximum errors. Raw completion counts, four post-warmup samples, and FP64 metrics are in `BatchedGesvdj/artifacts/aiv-tail-batched-20261202/npu-edge-results.json`. Three repeated mixed batch-321 runs are in `BatchedGesvdj/artifacts/aiv-tail-batched-20261202/repeated-mixed-batch321.json`. 8x8 batch 1281, 0.991 ms and 3.49e-6; 5x7 batch 1281, 0.814 ms and 1.86e-6; 11x15 batch 641, 1.820 ms and 1.94e-6; 16x16 batch 81, 0.696 ms and 4.02e-6; 32x32 mixed batch 321, 4.781 ms and 6.36e-6; 19x31 unsorted batch 321, 4.751 ms and 3.32e-6.

The no-Q batch-7 case passed FP64 validation with maximum error 1.33e-6 at 9 sweeps and a 1.3237 ms median across four post-warmup samples. The max-sweeps=6 batch-8 case completed exactly 8 matrices in exactly 6 sweeps and reported `converged=false`; its raw `stream_ms` values were `[1.35039997, 0.575860023, 0.561680019]`, where the first is the warmup.

The candidate improves same-input kernel time for every reported batch count while passing FP64 validation. Gather tradeoff is one 32-KiB paired-row panel per cyclic round, 31 times per resident sweep, versus no Gather in the prior resident tail.


## Boundary timing data

| Batch | Baseline ms | Candidate ms | Speedup | FP64 validation |
|---:|---:|---:|---:|---|
| 1 | 1.66843 | 1.47869 | 1.13x | passed, max error 5.51e-6 |
| 7 | 2.15267 | 1.76328 | 1.22x | passed, max error 6.26e-6 |
| 8 | 2.58887 | 1.75815 | 1.47x | passed, max error 6.35e-6 |
| 9 | 2.12898 | 1.47749 | 1.44x | passed, max error 6.39e-6 |
| 17 | 2.58152 | 1.76142 | 1.47x | passed, max error 5.88e-6 |
| 321 mixed | 6.72861 | 4.79417 | 1.40x | passed, max error 6.47e-6 |

The source revision was `13fc5fffa5305eabb553225c554dd2fbca6da693`; its local and server file hashes match: `small_rotation.hpp` `f347333b6d3f20b079692dfe9041b8be2464c98319f348f7937e820f66217810`, `small_path_contract.hpp` `a70a4e2d1d0890e56f26a55c476285a4931a6e3786aa6e62c1b39dc62cf71ae8`, and `small_contract_cli.cpp` `b0460bd45d08df20bdcb79385a519c81d028a878f818e3c3cb36c9525fb3f782`. The executable hashes and exact batch-321 input hash are recorded in `BatchedGesvdj/artifacts/aiv-tail-batched-20261202/batch321-comparison-provenance.json`. The timing comparison command used the task's identical mixed input at `/home/zhushengrui/project/BatchedGesvdj/artifacts/task3-metrics-repeat-20261202/mixed_32x32_convergence_r1/input/A_batch.bin`; its SHA-256 begins `845de7af`. The baseline executable was saved at `/tmp/batchedgesvdj-task4-queuebase-20261202` before copying the candidate.


## Provenance and boundary-mode evidence

The server/local source hashes and baseline/candidate executable hashes are recorded in `BatchedGesvdj/artifacts/aiv-tail-batched-20261202/batch321-comparison-provenance.json`. The complete batch-321 baseline/candidate samples and errors are in `batch321-baseline-candidate-comparison.json`. No-Q and max-sweeps completion records are in `no-q-and-max-sweeps-validation.json`. The no-Q case has `completed_matrices=7`, `validated_matrices=7`, nine sweeps, and four post-warmup values after dropping the first of five total runs. The `max_sweeps=6` case has `completed_matrices=8`, six sweeps, `converged=false`, and `validated_matrices=0`, because the run intentionally stopped at the sweep cap. Its raw `stream_ms` has a first-run value and two post-warmup samples.
