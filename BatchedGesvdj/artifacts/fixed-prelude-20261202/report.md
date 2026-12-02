# BatchedGesvdj: fixed prelude and GPU comparison

910B3, CANN 8.2.RC1 (`8.2.0.0.201`), device 1. Each NPU timing is the minimum of 10 event samples after 3 warmups. Inputs are deterministic synthetic FP32 matrices generated from the recorded shape and condition number because `results.csv` does not contain the original GPU tensors; hashes are recorded in `run-manifest.json`. NPU outputs were independently checked in FP64; `max error` is the largest of sigma, B/Vt/Q orthogonality, `Q*A` consistency, and reconstruction errors.

| Shape | Batch | UB width | Fixed AIV prelude | Sweeps | NPU ms | GPU min ms | GPU status | GPU/NPU | Max error |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 8x8, kappa=1e6 | 4096 | 32 | 3 | 9 | 2.869 | 2.939 | OK | 1.024 | 3.99e-6 |
| 16x16, kappa=1e6 | 4096 | 16 | 4 | 14 | 14.296 | 5.371 | BAD_RESIDUAL | 0.376 | 6.83e-6 |
| 24x24, kappa=1e6 | 4096 | 8 | 5 | 18 | 96.221 | 8.441 | BAD_RESIDUAL | 0.088 | 1.49e-5 |
| 32x32, kappa=1e6 | 4096 | 8 | 5 | 19 | 110.958 | 9.187 | BAD_RESIDUAL | 0.083 | 2.38e-5 |
| 8x8, kappa=1e8 | 4096 | 32 | 3 | 9 | 2.902 | 2.887 | OK | 0.995 | 3.43e-6 |
| 16x16, kappa=1e8 | 4096 | 16 | 4 | 15 | 14.956 | 5.330 | OK | 0.356 | 7.02e-6 |
| 24x24, kappa=1e8 | 4096 | 8 | 5 | 18 | 103.966 | 7.077 | BAD_RESIDUAL | 0.068 | 1.34e-5 |
| 32x32, kappa=1e8 | 4096 | 8 | 5 | 20 | 116.772 | 9.181 | BAD_RESIDUAL | 0.079 | 2.54e-5 |

The fixed schedule and resident tail pass the FP64 checks for all eight NPU cases. The 8x8, kappa=1e6 case is 2.4% faster than the GPU result; 8x8, kappa=1e8 is effectively tied. The 16x16, kappa=1e8 NPU case is converged and FP64-accurate but remains slower than the GPU. The 16x16, kappa=1e6 GPU result and all 24x24/32x32 GPU results are marked `BAD_RESIDUAL`, so their raw timing ratios are not valid accuracy-qualified wins or losses. The overall goal of exceeding GPU performance is therefore only met by one of the two valid 8x8 comparisons.

FP64 metrics for every batch=4096 case are in [`fp64-results.json`](fp64-results.json); timing rows and source metadata are in [`comparison_raw.csv`](comparison_raw.csv) and [`run-manifest.json`](run-manifest.json). Queue-tail, rectangular, Q, sorting and order-boundary checks are in [`edge-results.json`](edge-results.json).

The final NPU edge suite covers square and rectangular batches in all three size intervals. All cases include Q and passed the independent FP64 checks; `max error` uses the same six metrics above.

| Shape / case | Batch | UB width | Fixed prelude | Sweeps | Kernel ms | Max error |
|---|---:|---:|---:|---:|---:|---:|
| 8x8 square | 1281 | 32 | 3 | 7 | 0.986 | 3.49e-6 |
| 5x7 rectangular | 1281 | 32 | 3 | 6 | 0.825 | 1.86e-6 |
| 11x15 rectangular | 641 | 16 | 4 | 10 | 1.818 | 1.94e-6 |
| 16x16 square queue-tail | 81 | 16 | 4 | 8 | 0.703 | 4.02e-6 |
| 32x32 mixed-convergence square | 321 | 8 | 5 | 10 | 7.020 | 6.47e-6 |
| 19x31 rectangular, no sort | 321 | 8 | 5 | 10 | 6.034 | 3.31e-6 |
