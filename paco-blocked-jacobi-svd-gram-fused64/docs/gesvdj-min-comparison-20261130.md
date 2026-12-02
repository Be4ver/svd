# NPU blocked-Jacobi vs GPU gesvdj minimum-time comparison

The paired CSV is `artifacts/gesvdj-compare-20261130-v3/blocked_vs_gesvdj_min.csv`.
It has one GPU row and one NPU row for each of the 72 `api=gesvdj` cases in the
source `results.csv`. The GPU value is copied from that file's `min_ms`. The NPU
value is the minimum ACL kernel event after the per-case warmup count. Speedup is
`GPU min_ms / NPU min_ms`, so values above 1 favor NPU.

The NPU used the production `build-fused64/jacobi_svd_main` binary
(`691b5ecbd3b31dedc5a9662b14bff32a34598ca071588c638c2f5e88a0c85b38`), logical
device 1 / physical device 7 on Ascend 910B3. It selected blocksize automatically
from M and computed Q to match the economy SVD mode.

The original GPU input matrices were not included in `results.csv`. NPU inputs
are reproducible, seeded, dense FP32 matrices with the same shape, geometric
singular-value spectrum, effective condition number, and case seed. A small
rounding-scale perturbation keeps unit-condition cases from becoming exact
Hadamard matrices. These are condition-matched comparisons, not bitwise-identical
input comparisons. The generator and every NPU command/input hash are recorded
in `run-manifest.json`.

Of 72 cases, 55 were supported and measured. Seventeen have blank NPU time because
either a dimension exceeds the current 8192 limit or tolerance is below the CLI's
1e-8 minimum. Sixteen measured NPU runs reached the CSV sweep cap with the device
still active. Their observed NPU times remain visible, but speedup is blank so a
truncated run is not counted as a completed decomposition. `validation.json`
records the comparison summary and output hash.
