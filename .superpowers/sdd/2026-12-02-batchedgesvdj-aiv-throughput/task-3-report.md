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

To address the review evidence request, the 16x16 queue-tail (`batch=81`) and 32x32 mixed-convergence (`batch=321`) inputs were each run as three independent process invocations on device 1. Each invocation used five measured ACL event samples after one dropped warmup, executed the binary's full-batch completion-count check, and passed per-matrix NumPy FP64 validation including Q, B/Vt orthogonality and reconstruction.

| Case | Runs | Kernel ms (runs) | Sweeps | Max FP64 error | Outcome |
|---|---:|---|---:|---:|---|
| 16x16 queue-tail, batch=81, UB width=16 | 3 | 0.6957, 0.6967, 0.7042 | 8 | 4.02e-6 | all converged; all output validations passed |
| 32x32 mixed-convergence, batch=321, UB width=8 | 3 | 6.7047, 6.6983, 6.7075 | 10 | 6.47e-6 | all converged; all output validations passed |

The detailed per-run measurements are in `BatchedGesvdj/artifacts/queue-single-read-20261202/repeat-results.json`. `RunQueue` verifies `completedMatrices == batch` before emitting outputs; the per-matrix validation independently checks that output rows correspond to each input matrix.
