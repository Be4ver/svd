# Task 3 report

Implementation commit: `1e1833cfd53088ca33c15665ec265155a9991644` (`perf: remove duplicate queue descriptor invalidation`).

## RED / GREEN

- RED: `python -m unittest BatchedGesvdj.tests.test_small_contract` failed while compiling the host CLI because `SmallQueueDescriptor` was not declared. This was the intended failure from the new literal descriptor decode assertions.
- GREEN: `python -m unittest discover -s BatchedGesvdj/tests -p 'test_*.py'` passed (`Ran 1 test`, `OK`).
- `git diff --check` passed.

## Server build and NPU validation

Not run in this Windows worker environment. `ASCEND_HOME_PATH` is unset, and the CMake configure probe failed because `/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake` is unavailable. No `ssh` executable is installed. CANN 8.2.RC1 build and repeated queue-tail/mixed-convergence NPU results are pending the parent session's server run.

## Follow-up refinement

- Follow-up commit: `3d09b46893639912a48d0ff384b194d9bc6a9461` (`perf: skip unused queue descriptor reads`). `ReadQueueHead` now loads mailbox word 0 first and reads payload words 1–7 only for `kQueueReady`. Cached `ReadQueueBatch` returns for an empty batch and skips the DDR barrier for a one-item batch because it invalidates no additional descriptors.
- Re-ran `python -m unittest discover -s BatchedGesvdj/tests -p 'test_*.py'`: `Ran 1 test`, `OK`.

## Parent-session server verification

- Server toolchain: CANN `8.2.0.0.201` / `8.2.RC1`, Ascend 910B3, device 1.
- `cmake --build build -j8` completed with `[100%] Built target batched_gesvdj_main`; both AIC/AIV device objects were rebuilt.
- `python3 -m unittest discover -s tests -p 'test_*.py' -v` passed (1 test).
- `python3 tests/npu_edge_cases.py --candidate build/batched_gesvdj_main --artifacts artifacts/task3-queue-single-read-20261202 --device 1` completed six cases. All converged and passed independent NumPy FP64 checks for sigma, B/Vt/Q orthogonality, `Q*A`, and reconstruction.

| Case | Batch | UB width | Sweeps | Kernel ms | Max FP64 error | Sort / Q |
|---|---:|---:|---:|---:|---:|---|
| 8x8 square | 1281 | 32 | 7 | 0.987 | 3.49e-6 | sorted / Q |
| 5x7 rectangular | 1281 | 32 | 6 | 0.824 | 1.86e-6 | sorted / Q |
| 11x15 rectangular | 641 | 16 | 10 | 1.815 | 1.94e-6 | sorted / Q |
| 16x16 queue-tail | 81 | 16 | 8 | 0.703 | 4.02e-6 | sorted / Q |
| 32x32 mixed-convergence | 321 | 8 | 10 | 6.704 | 6.47e-6 | sorted / Q |
| 19x31 rectangular | 321 | 8 | 10 | 5.675 | 3.31e-6 | unsorted / Q |

Raw per-metric output is stored at `BatchedGesvdj/artifacts/queue-single-read-20261202/npu-edge-results.json`. These timings include Task 2's Gram change; they are not an isolated timing claim for the queue-only change.

## Repeated queue-tail stress runs

To address the review evidence request, the 16x16 queue-tail (`batch=81`) and 32x32 mixed-convergence (`batch=321`) inputs were each run as three independent process invocations on device 1. Each invocation used `--repeat 5`, producing five total runs and four post-warmup ACL event samples from `stream_ms[1:]` after dropping index 0. Every invocation executed the binary's full-batch completion-count check and passed per-matrix NumPy FP64 validation including Q, B/Vt orthogonality and reconstruction.

| Case | Runs | Kernel ms (runs) | Sweeps | Max FP64 error | Outcome |
|---|---:|---|---:|---:|---|
| 16x16 queue-tail, batch=81, UB width=16 | 3 | 0.6957, 0.6967, 0.7042 | 8 | 4.02e-6 | all converged; all output validations passed |
| 32x32 mixed-convergence, batch=321, UB width=8 | 3 | 6.7047, 6.6983, 6.7075 | 10 | 6.47e-6 | all converged; all output validations passed |

The detailed per-run measurements are in `BatchedGesvdj/artifacts/queue-single-read-20261202/repeat-results.json`. `RunQueue` verifies `completedMatrices == batch` before emitting outputs; the per-matrix validation independently checks that output rows correspond to each input matrix.

## Completion metrics follow-up

- Commit: `172a71ffbd6b70f58857930c00ca39b2d4af66ea` (`test: record queue completion metrics`). `metrics.json` now exports the already-checked `completed_matrices` total and all 40 `worker_completed_counts` from `status[worker*8+2]`. `npu_edge_cases.run` verifies both completion totals equal the batch and records the counts, `validated_matrices=batch`, and individual post-warmup event samples from `stream_ms[1:]` after NumPy FP64 validation succeeds.
- Exact host test command: `python -m unittest discover -s BatchedGesvdj/tests -p 'test_*.py'`
- Output:
  ```text
  .
  ----------------------------------------------------------------------
  Ran 1 test in 0.336s

  OK
  ```
- Exact syntax check: `python -m py_compile BatchedGesvdj/tests/npu_edge_cases.py` completed with exit code 0 and no output.
- `git diff --check` completed with exit code 0. No CANN build or NPU tests were run locally, per task instructions.

## Auditable completion metrics rerun

After the completion-metrics follow-up, the 6-case edge suite and all 6 repeated 16x16/32x32 process runs were rerun on the CANN 8.2.RC1 server. For every run the emitted metrics contain `completed_matrices`, exactly 40 `worker_completed_counts`, `validated_matrices`, and all post-warmup `stream_ms` samples. An offline audit asserted both `completed_matrices == batch` and `sum(worker_completed_counts) == batch`, and checked `validated_matrices == batch` for all 12 records.

The 16x16 tail repetitions each report worker counts `[3,2,...,2]` (sum 81), and the 32x32 mixed-convergence repetitions report `[9,8,...,8]` (sum 321). All event samples and per-check FP64 metrics are stored in:

- `BatchedGesvdj/artifacts/queue-single-read-20261202/metrics-npu-results.json`
- `BatchedGesvdj/artifacts/queue-single-read-20261202/metrics-repeat-results.json`

Final CANN build after exporting metrics completed with `[100%] Built target batched_gesvdj_main`; the server contract suite passed. The six-case and repeated NPU validation both converged with FP64 checks passing.


## Sample-count wording correction

- Corrected the repeated-run evidence to state that `--repeat 5` produces five total event runs and four post-warmup samples from `stream_ms[1:]`. No NPU rerun was needed.
