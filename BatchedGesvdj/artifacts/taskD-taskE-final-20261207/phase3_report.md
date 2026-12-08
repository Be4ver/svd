# BatchedGesvdj small-batch comparison

910B3, CANN 8.2.RC1, device 0. Baseline and candidate use the same deterministic inputs, FP32 tolerance 1.1920929e-7, up to 200 sweeps, and five event samples (first dropped). Errors are maxima against independent NumPy FP64 SVD and orthogonality/Q consistency checks.

| Shape / mode | Batch | UB width baseline/candidate | Sweeps baseline/candidate | Kernel ms baseline/candidate | Max error |
|---|---:|---:|---:|---:|---:|
| 8x8, no Q | 1281 | 32 / 32 | 8 / 8 | 0.348 / 0.352 | 8.38e-07 |
| 8x8, with Q | 1281 | 32 / 32 | 8 / 8 | 0.392 / 0.383 | 3.36e-06 |
| 5x7, no Q | 1281 | 32 / 32 | 6 / 6 | 0.331 / 0.321 | 6.06e-07 |
| 5x7, with Q | 1281 | 32 / 32 | 6 / 6 | 0.363 / 0.353 | 2.15e-06 |
| 16x16, no Q | 641 | 16 / 16 | 9 / 9 | 0.616 / 0.589 | 1.62e-06 |
| 16x16, with Q | 641 | 16 / 16 | 9 / 9 | 0.711 / 0.652 | 9.71e-06 |
| 11x15, no Q | 641 | 16 / 16 | 8 / 8 | 0.588 / 0.587 | 1.25e-06 |
| 11x15, with Q | 641 | 16 / 16 | 8 / 8 | 0.680 / 0.666 | 5.30e-06 |
| 24x24, no Q | 321 | 12 / 8 | 9 / 9 | 1.056 / 1.072 | 2.57e-06 |
| 24x24, with Q | 321 | 12 / 8 | 9 / 9 | 1.224 / 1.277 | 1.79e-05 |
| 24x15, no Q | 321 | 12 / 8 | 14 / 12 | 1.332 / 1.304 | 2.41e-06 |
| 24x15, with Q | 321 | 12 / 8 | 14 / 12 | 1.613 / 1.614 | 1.80e-05 |
| 32x17, no Q | 321 | 8 / 8 | 14 / 13 | 1.780 / 1.726 | 3.24e-06 |
| 32x17, with Q | 321 | 8 / 8 | 14 / 13 | 2.282 / 2.324 | 2.72e-05 |
| 32x32, no Q | 321 | 8 / 8 | 11 / 11 | 1.310 / 1.386 | 3.15e-06 |
| 32x32, with Q | 321 | 8 / 8 | 11 / 11 | 1.666 / 1.722 | 2.70e-05 |
| 19x31, no Q | 321 | 12 / 8 | 9 / 9 | 1.008 / 1.123 | 1.99e-06 |
| 19x31, with Q | 321 | 12 / 8 | 9 / 9 | 1.209 / 1.369 | 1.22e-05 |

Candidate timings include the resident UB tail (widths 16/16/8/8 for Gram orders 8/16/24/32). Performance changes are workload-dependent; use the table as a direct same-input comparison.

Detailed samples, input hashes, and per-check errors: [`results.json`](results.json).
