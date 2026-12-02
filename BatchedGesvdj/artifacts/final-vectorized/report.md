# BatchedGesvdj small-batch comparison

910B3, CANN 8.2.RC1, device 0. Baseline and candidate use the same deterministic inputs, FP32 tolerance 1.1920929e-7, up to 200 sweeps, and five event samples (first dropped). Errors are maxima against independent NumPy FP64 SVD and orthogonality/Q consistency checks.

| Shape / mode | Batch | UB width | Sweeps baseline/candidate | Kernel ms baseline/candidate | Max error |
|---|---:|---:|---:|---:|---:|
| 8x8, no Q | 1281 | 32 | 8 / 8 | 1.535 / 1.424 | 5.03e-07 |
| 8x8, with Q | 1281 | 32 | 8 / 8 | 2.031 / 1.618 | 1.12e-06 |
| 5x7, no Q | 1281 | 32 | 6 / 6 | 1.247 / 1.182 | 4.42e-07 |
| 5x7, with Q | 1281 | 32 | 6 / 6 | 1.716 / 1.355 | 7.22e-07 |
| 16x16, no Q | 641 | 16 | 9 / 10 | 1.735 / 1.988 | 7.42e-07 |
| 16x16, with Q | 641 | 16 | 9 / 10 | 1.992 / 2.220 | 2.33e-06 |
| 11x15, no Q | 641 | 16 | 8 / 8 | 1.502 / 1.670 | 5.59e-07 |
| 11x15, with Q | 641 | 16 | 8 / 8 | 1.712 / 1.822 | 1.56e-06 |
| 32x32, no Q | 321 | 8 | 11 / 11 | 3.389 / 4.687 | 1.18e-06 |
| 32x32, with Q | 321 | 8 | 11 / 11 | 3.526 / 5.018 | 4.96e-06 |
| 19x31, no Q | 321 | 8 | 9 / 9 | 2.750 / 4.557 | 7.50e-07 |
| 19x31, with Q | 321 | 8 | 9 / 9 | 2.862 / 4.881 | 2.84e-06 |

Candidate timings include the resident UB tail (widths 16/16/8 for Gram orders 8/16/32). Performance changes are workload-dependent; use the table as a direct same-input comparison.

Detailed samples, input hashes, and per-check errors: [`results.json`](results.json).
