# BatchedGesvdj small-batch comparison

910B3, CANN 8.2.RC1, device 0. Baseline and candidate use the same deterministic inputs, FP32 tolerance 1.1920929e-7, up to 200 sweeps, and five event samples (first dropped). Errors are maxima against independent NumPy FP64 SVD and orthogonality/Q consistency checks.

| Shape / mode | Batch | UB width baseline/candidate | Sweeps baseline/candidate | Kernel ms baseline/candidate | Max error |
|---|---:|---:|---:|---:|---:|
| 8x8, no Q | 1281 | 32 / 32 | 8 / 8 | 0.377 / 0.335 | 8.38e-07 |
| 8x8, with Q | 1281 | 32 / 32 | 8 / 8 | 0.421 / 0.380 | 3.36e-06 |
| 5x7, no Q | 1281 | 32 / 32 | 6 / 6 | 0.366 / 0.320 | 6.06e-07 |
| 5x7, with Q | 1281 | 32 / 32 | 6 / 6 | 0.406 / 0.356 | 2.15e-06 |
| 16x16, no Q | 641 | 16 / 16 | 8 / 9 | 0.687 / 0.580 | 1.62e-06 |
| 16x16, with Q | 641 | 16 / 16 | 8 / 9 | 0.783 / 0.652 | 9.71e-06 |
| 11x15, no Q | 641 | 16 / 16 | 8 / 8 | 0.692 / 0.588 | 1.25e-06 |
| 11x15, with Q | 641 | 16 / 16 | 8 / 8 | 0.787 / 0.675 | 5.30e-06 |
| 24x24, no Q | 321 | 8 / 8 | 9 / 9 | 1.316 / 1.074 | 2.57e-06 |
| 24x24, with Q | 321 | 8 / 8 | 9 / 9 | 1.573 / 1.277 | 1.79e-05 |
| 24x15, no Q | 321 | 8 / 8 | 12 / 12 | 1.756 / 1.305 | 2.41e-06 |
| 24x15, with Q | 321 | 8 / 8 | 12 / 12 | 2.107 / 1.626 | 1.80e-05 |
| 32x17, no Q | 321 | 8 / 8 | 14 / 13 | 1.913 / 1.733 | 3.24e-06 |
| 32x17, with Q | 321 | 8 / 8 | 14 / 13 | 2.289 / 2.325 | 2.72e-05 |
| 32x32, no Q | 321 | 8 / 8 | 11 / 11 | 1.313 / 1.388 | 3.15e-06 |
| 32x32, with Q | 321 | 8 / 8 | 11 / 11 | 1.574 / 1.714 | 2.70e-05 |
| 19x31, no Q | 321 | 8 / 8 | 9 / 9 | 1.068 / 1.125 | 1.99e-06 |
| 19x31, with Q | 321 | 8 / 8 | 9 / 9 | 1.281 / 1.354 | 1.22e-05 |

Candidate timings include the resident UB tail (widths 16/16/8/8 for Gram orders 8/16/24/32). Performance changes are workload-dependent; use the table as a direct same-input comparison.

Detailed samples, input hashes, and per-check errors: [`results.json`](results.json).
