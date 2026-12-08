# BatchedGesvdj D/E measurements

Target: Ascend 910B3, 20 AIC / 40 AIV, CANN 8.2.RC1, device 0.

## Task D

The direct resident path statically assigns matrix chunks to the 40 AIV endpoints, initializes normalized and row-permuted B plus matching Q in UB, retains scales in UB, and lets AIC exit after the zero-prelude initialization handoff. Host contracts prove exact, disjoint worker coverage for batches 1, 16, 256, 1024, 4096, and 65536. A competing global atomic work claim was not implemented because the installed CANN headers did not expose a verified integer fetch-add/claim primitive.

Validation before the final E change passed 29 device edge cases, 8 high-κ cases, and 18 same-input cases against each of phase3 and step2. The phase3 comparison's mean candidate/base latency ratio was 0.999; against step2 the geometric mean ratio was 0.887. The six-batch GPU comparison ran all 24 shape/batch points. NPU beat GPU on the measured 8x8 points from batch 16 through 65536, and on 16x16 from batch 256 through 65536; 16x16 batch 16 was slower. Larger 24x24 and 32x32 points were slower. GPU source rows marked `BAD_RESIDUAL` remain labeled invalid in the raw comparison and are not treated as accuracy-qualified wins.

The profile now reports AIV preparation, resident computation, and finalization cycles separately. For 32x32, κ=1e8, the maximum per-worker phase cycles and kernel event time were:

| Batch | Preparation | Resident | Finalization | Kernel event |
|---:|---:|---:|---:|---:|
| 16 | 286 | 37,226 | 120 | 0.765 ms |
| 4096 | 20,948 | 1,456,472 | 10,662 | 29.83 ms |

For batch 16 most workers have no matrix task, so phase medians are zero; the maxima show the busy-worker cost.

## Task E

An optional early resident `Sort32` reorder keeps B and Q under the same row permutation. The final defaults are after sweep 2 for Order24 and after sweep 1 for Order32, based on the sweep and accuracy comparison below. Batch-320, Q-enabled high-κ results:

| Order / κ | Phase3 avg/max sweeps | Reorder avg/max sweeps | Reorder sweep | Candidate event time |
|---|---:|---:|---:|---:|
| 24 / 1e6 | 12.41 / 16 | 2.45 / 5 | 2 | 1.18 ms |
| 24 / 1e8 | 13.33 / 16 | 3.24 / 5 | 2 | 1.23 ms |
| 32 / 1e6 | 13.94 / 16 | 3.80 / 5 | 1 | 2.58 ms |
| 32 / 1e8 | 15.18 / 18 | 3.19 / 5 | 1 | 2.56 ms |

Both reorder variants passed the FP64 checks; worst observed Q orthogonality error was below `4e-5`. At batch 320, Order24 latency stayed close to phase3. Order32's per-sweep reorder overhead outweighed its reduced sweeps at κ=1e6; at κ=1e8 its event time was effectively unchanged.

A long-tail compaction prototype was rejected and removed. It kept outputs within `6e-8` absolute of the non-compacted run, but increased Order32 average sweeps from `3.80` / `3.19` to `13.76` / `15.01` for κ=1e6 / 1e8 and did not improve event latency.

## Final verification with E defaults

The server was reachable again and the final source hashes matched. The final device build completed, all six host tests passed, and the full 29-case edge suite passed with the E defaults. All eight `batch=16` high-κ cases converged; the maximum sigma error was `2.32e-6` and the maximum reported error was `3.54e-5`. The default sweep-reorder settings were reported in metrics as 0/2/1/1 for orders 8/16/24/32.

Both same-input comparisons completed 18 cases each. Candidate/phase3 geometric-mean latency ratio was `1.007` (about 0.7% slower overall), with 9 cases faster and 14/18 having equal sweep counts. Candidate/step2 geometric-mean latency ratio was `0.897` (about 10.3% faster), with 13 cases faster and 14/18 having equal sweep counts. The maximum FP64 validation error in either comparison was `2.73e-5`.

Final GPU comparison at κ=1e8, Q enabled, sort enabled, matched directly to the 24 `gesvdjBatched` cases in `results.csv`. Each cell is `GPU_ms / NPU_ms`; `†` marks a source GPU result reported as `BAD_RESIDUAL`, so its ratio is timing-only and not an accuracy-qualified comparison.

| Shape | batch 1 | 16 | 256 | 1024 | 4096 | 65536 |
|---|---:|---:|---:|---:|---:|---:|
| 8×8 | 1.49 | 1.68 | 1.91 | 2.17 | 2.44 | 2.70 |
| 16×16 | 0.62 | 0.70 | 1.29 | 1.10 | 1.22 | 1.24† |
| 24×24 | 0.36 | 0.37 | 0.59 | 0.42† | 0.47† | 0.48† |
| 32×32 | 0.53 | 0.55 | 0.35† | 0.26† | 0.29† | 0.29† |

The 24×24/32×32 NPU sweep counts across batches 1, 16, 256, 1024, 4096, 65536 were `[13,14,15,15,15,17]` and `[14,17,17,18,18,18]`, respectively. Source GPU results marked `BAD_RESIDUAL` were retained in the table with † rather than treated as valid speedups.

The geometric-mean speedup over the 16 GPU rows marked `OK` is `1.01×`. The per-case source IDs, exact GPU `min_ms`, GPU status, NPU sweep count, and rounded speedup are in [results_csv_batchedgesvdj_comparison.csv](</C:/Users/dell/Desktop/svd/BatchedGesvdj/artifacts/taskD-taskE-final-20261207/results_csv_batchedgesvdj_comparison.csv>); the readable summary is [results_csv_batchedgesvdj_comparison.md](</C:/Users/dell/Desktop/svd/BatchedGesvdj/artifacts/taskD-taskE-final-20261207/results_csv_batchedgesvdj_comparison.md>).

The static 40-worker partition was verified for exact, duplicate-free coverage at all six requested batch sizes and used for D. The static-versus-atomic timing comparison remains unrun because the installed CANN headers provided no verified global integer work-claim API. No atomic path was introduced without a documented primitive.
