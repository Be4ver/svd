# 16x16 / 32x32 full-resident experiment

The experiment starts every matrix in the AIV resident path, runs the fixed 4/5-sweep prelude there, then continues one-sided Jacobi in UB. It uses the same deterministic inputs as the final hybrid run; all four input hashes match. Timings are the minimum of 10 event samples after 3 warmups on device 1, CANN 8.2.RC1.

| Shape | Batch | Kappa | GPU ms | Hybrid AIC/AIV ms | All-resident AIV ms | Hybrid sweeps | All-resident sweeps | All-resident converged | GPU status |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 16x16 | 4096 | 1e6 | 5.371 | 14.296 | 21.394 | 14 | 100 | No | BAD_RESIDUAL |
| 16x16 | 4096 | 1e8 | 5.330 | 14.956 | 14.309 | 15 | 14 | Yes | OK |
| 32x32 | 4096 | 1e6 | 9.187 | 110.958 | 110.714 | 19 | 18 | Yes | BAD_RESIDUAL |
| 32x32 | 4096 | 1e8 | 9.181 | 116.772 | 118.429 | 20 | 19 | Yes | BAD_RESIDUAL |

Moving the whole 16/32 path to resident AIV does not materially improve 32x32 and fails to converge for the 16x16, kappa=1e6 case at 100 sweeps. It is about 4.3% faster for the 16x16, kappa=1e8 sample, but remains well behind the GPU. The hybrid route is retained because it is more reliable and has similar performance for these cases. GPU timings marked `BAD_RESIDUAL` are not accuracy-qualified comparisons.

Raw all-resident results: [`comparison_raw.csv`](comparison_raw.csv), [`run-manifest.json`](run-manifest.json). The hybrid comparison and FP64 checks are in [`../fixed-prelude-20261202/report.md`](../fixed-prelude-20261202/report.md).
