# Historical experiment: fixed 10-sweep AIV/AIC prelude

This experiment was reverted; the active implementation is back on the 3/4/5-sweep hybrid path documented in `../fixed-prelude-20261202/report.md`.

910B3, CANN 8.2.RC1 (`8.2.0.0.201`), device 1. For orders 16/32, the Gram prelude executes a fixed 10 cyclic sweeps per matrix (unless capped by `max-sweeps`), computes a Givens rotation for every pivot without active-threshold comparison or active-count reduction, accumulates one composite R, then hands the matrix to resident AIV. Timings are minimums of 10 event samples after 3 warmups. Compared inputs have matching hashes with the prior hybrid run.

| Shape | Kappa | Batch | UB width | Total sweeps | Prior hybrid ms | Fixed-10 ms | Change | GPU ms | GPU status | Max FP64 error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 16x16 | 1e6 | 4096 | 16 | 18 | 14.296 | 18.441 | +29.0% | 5.371 | BAD_RESIDUAL | 5.05e-6 |
| 16x16 | 1e8 | 4096 | 16 | 20 | 14.956 | 20.034 | +33.9% | 5.330 | OK | 6.65e-6 |
| 32x32 | 1e6 | 4096 | 8 | 22 | 110.958 | 118.727 | +7.0% | 9.187 | BAD_RESIDUAL | 1.36e-5 |
| 32x32 | 1e8 | 4096 | 8 | 24 | 116.772 | 135.710 | +16.2% | 9.181 | BAD_RESIDUAL | 1.87e-5 |

All four NPU cases converged and passed the independent FP64 checks. The fixed/no-active-check variant did **not** improve runtime over the prior 4/5-sweep active-gated hybrid: 16x16 became 29–34% slower, and 32x32 became 7–16% slower. The GPU 16x16 kappa=1e6 and both 32x32 rows are marked `BAD_RESIDUAL`, so their GPU timings are not accuracy-qualified comparisons. The valid 16x16 kappa=1e8 comparison remains slower on NPU.

Raw timings and input hashes: [`comparison_raw.csv`](comparison_raw.csv), [`run-manifest.json`](run-manifest.json). Independent FP64 metrics: [`fp64-results.json`](fp64-results.json). Queue-tail, rectangular, sort-option and boundary tests: [`edge-results.json`](edge-results.json).
