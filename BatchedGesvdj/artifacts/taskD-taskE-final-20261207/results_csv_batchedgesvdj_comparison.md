# `results.csv` BatchedGesvdj performance comparison

Compared the final Ascend 910B3 candidate against the `gesvdjBatched` rows in `results.csv`. Matched FP32, default tolerance, κ=1e8, sort=1, computeQ=1, square orders 8/16/24/32, and batch 1/16/256/1024/4096/65536. Speedup is `GPU min_ms / NPU min_ms`; values below 1 mean NPU is slower. Ratios are rounded to two decimals from the final GPU comparison run.

| Shape | batch 1 | 16 | 256 | 1024 | 4096 | 65536 |
|---|---:|---:|---:|---:|---:|---:|
| 8×8 | 1.49 | 1.68 | 1.91 | 2.17 | 2.44 | 2.70 |
| 16×16 | 0.62 | 0.70 | 1.29 | 1.10 | 1.22 | 1.24† |
| 24×24 | 0.36 | 0.37 | 0.59 | 0.42† | 0.47† | 0.48† |
| 32×32 | 0.53 | 0.55 | 0.35† | 0.26† | 0.29† | 0.29† |

Across the 16 GPU rows marked `OK`, the geometric-mean speedup is **1.01×**. Eight GPU rows are marked `BAD_RESIDUAL` (†); their ratios are timing-only and are excluded from this accuracy-qualified aggregate.

| Shape | GPU min ms by batch 1 / 16 / 256 / 1024 / 4096 / 65536 | NPU sweeps by batch |
|---|---|---|
| 8×8 | 0.181 / 0.223 / 0.307 / 0.784 / 2.887 / 44.898 | 6 / 8 / 9 / 9 / 14 / 14 |
| 16×16 | 0.220 / 0.276 / 0.550 / 1.442 / 5.330 / 83.083 | 11 / 12 / 12 / 12 / 12 / 12 |
| 24×24 | 0.348 / 0.377 / 0.711 / 1.901 / 7.077 / 110.366 | 13 / 14 / 15 / 15 / 15 / 17 |
| 32×32 | 0.354 / 0.456 / 0.872 / 2.480 / 9.181 / 143.158 | 14 / 17 / 17 / 18 / 18 / 18 |

† `results.csv` status is `BAD_RESIDUAL`; speedup is shown for context but is not an accuracy-qualified GPU comparison.

Per-case rows and source case IDs: [`results_csv_batchedgesvdj_comparison.csv`](results_csv_batchedgesvdj_comparison.csv).
