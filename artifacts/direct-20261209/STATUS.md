# 2026-12-09 direct-path optimization evidence

## Current state

Production now runs the validated Task3 + Order8 Single/pad4 selection
(binary SHA256
`294684aac55f4a751af1159c7d5c88e2e2f428cd0b37cfefb7ab5e7b6558fd5f`).
The combined Task3 + Order8 Single/pad4 candidate passed 134 Order8 edge
configurations and 80 accuracy configurations (both policies 0 and 3).
Three paired timing rounds show all 40 batch1..128 configurations faster in
all rounds, with batch group geometric ratios 1.073..1.316. Large batches
are effectively unchanged. See `order8-task3-audit.json` and
`order8-task3-gate/` for exact input/output/sweep hashes and raw records.

The ordinary production host has been installed without the persistent ACL
experiment entry point. It rejects tail32 policies4..7. The measured device
headers are unchanged; only the ordinary host was relinked against the
verified device library. All 20 local and remote unit tests, 29 NPU edges,
90 compact edges and 8 high-kappa cases pass. Maximum sigma is 3.43661e-6;
maximum FP64 metric is 3.45054e-5. All 45 source/test/document/helper files
match between local, candidate and production. The final 240-case CSV refresh
is complete: 480/480 modes converged with 10 valid timing samples each.
All source/unsupported CSV cells are preserved; 130 step0 modes match input
SHA256. Original-CSV/final geometric ratios are 1.28147 withU and 1.27566 noU.
The final CSV SHA256 is
`19241068ae8c365eee968386a8f26d335aa62d33b08edd0b67353bf15733124b`.
See `FINAL_REPORT.md`, `csv-before-after.md`, `csv-group-summary.csv`,
`csv-audit.json` and `final-order8-verification.json` for the deliverables.
The preceding Task3 CSV and reports are preserved in
`intermediate-task3-selected/`.

Accepted: dynamic narrowing (Order16/32 stop at width2, Order24 at width1),
last-round norm-cache skip, Order16/24 norm parameter mapping, Order8 direct
execution with minSweeps3, and Order8 Single/pad4.
Rejected: de Rijk, early thresholds, approximate Rsqrt/reciprocal, incremental
Single norms, unconditional batched initialization, and tail32. Tail32
produced nonfinite sigma/Vt at batch680 and is blocked by the final host.
The immutable step0 baseline and every previous backup remain untouched.

The production tree before installation is preserved at
`/home/zhushengrui/project/BatchedGesvdj_before_order8_final_20261210T115157Z.tar.gz`
(SHA256 `d459ef80a443cec312bcf722acaace8a3fa6227ad89142305e6d1078fe29b265`).
All serial SSH/SCP work is complete; no NPU jobs remain from this run.

The following notes are chronological history. Their interim status and
candidate identifiers are superseded by this section.

## Chronological investigation notes

Server: Ascend 910B3, CANN 8.2.RC1, device 0, 20 AIC / 40 AIV.
The selected local and remote source trees matched all 36 SHA256 entries in
`../order32-gram-20261209/task3-selected-source-sha256.json` before testing.
The older server project, including its executable, was saved to
`/home/zhushengrui/project/BatchedGesvdj_before_20261209_refresh_20261209T052228912313Z.tar.gz`
(SHA256 `b6c3d2c5fc122630cd81d0f4eb6278c1be1b5a86b4cf2ed49c4e712c3f45f56f`).
The selected executable and immutable `/tmp/batched_gesvdj_20261209_base_main`
both have SHA256 `3d128b6e9d42a0c819ffd9790d9b25b487ddf9e8b84ca147f92fbdd67185e01e`.

## Baseline

`baseline-table.csv` contains 128 requested measurements and both modes for
the additional Order8 batch 2048 case. `baseline-results.json` retains all
10 post-warmup samples and phase/endpoint cycles. Inputs were regenerated from
each CSV row's shape, condition and seed; equality to the GPU's original input
bytes has not been established. Full inputs and outputs remain at
`/tmp/bgesvdj_direct_20261209_baseline`.

The Order16/batch1/kappa100/noU baseline sample was unusually slow (minimum
0.65398 ms, median 0.73499 ms). A separate run on the identical input measured
0.13136 ms minimum, with the same eight sweeps and comparable resident cycles
(5579 versus 5662); `baseline-case2172-noU-recheck.json` preserves the rerun.
The original result remains in the baseline table rather than being overwritten.

Order8/kappa1e8, batch 1024/2048/4096: with-U min milliseconds were
0.35496/0.66616/1.14590; no-U were 0.31816/0.59618/1.02754. Maximum sweeps
were 9/9/11, so the prior timing inversion did not reproduce in this run.

## Task 1 investigation

An isolated diagnostic build at `/tmp/bgesvdj_direct_20261209_task1` writes
per-matrix sweeps in an extended status buffer. At Order32/batch256/kappa1e8,
its B, Q, sigma, Vt and Q-order outputs exactly matched the immutable baseline,
and its 256 sweep counts matched the original total and maximum. Maximum FP64
error was `3.7406e-5`, sigma error `2.6247e-6`. Diagnostic writes alter timing,
so this build must not be used as the timing candidate.

For the exact Order32/kappa1e8 inputs and the current 40-worker chunking,
theoretical lane-sweep savings from instantaneous, free 8/4/2/1 narrowing are
6.89%, 5.48% and 5.83% at batches 256, 1024 and 4096 respectively. These are
not measured speedups: vector instruction cost is nonlinear in width, and
packing, synchronization and Single-path differences are not included. The
per-matrix arrays are `order32-b*-k8-sweeps.bin`.

No dynamic narrowing implementation or performance claim has been completed.

## Continuation: diagnostic fence and first prototype

The diagnostic-only `small_vector.hpp` now waits for the last MTE3 transfer
before reusing the output control buffer on the next group. The rebuilt,
fenced diagnostic executable is `/tmp/bgesvdj_direct_20261209_task1_fenced_main`
(SHA256 `257b948654e90d996a64e21dfc52e5a70f8c2a69b6c3444880e43f2753ef0b29`).
The Order32/batch256/kappa1e8 check again produced 3923 total sweeps and a
maximum of 18; B, sigma, Vt, Q and Q-order outputs matched the immutable
baseline byte for byte. Its source and main identities are respectively
`36b7ecc292ecc683c48e2daa80b6199e6bc016beb9b21d7d4351b1fcb126251e`
and `f701fb06fa42dcabd9eb240f7c9cc29992cd1d23fc255474f66abd4901add739`.

`prototype_narrow32.py` generates an experimental 8-to-4 transition in the
isolated task-1 tree. Its generated `small_rotation.hpp` has SHA256
`ff532ba58e41958fbd2152473a1f2e57cf9adbe9d5d5a76fc0714bb7e919bcb3`.
The diagnostic candidate compiled with executable SHA256
`2a245fc40e39e35560bf2fb5e0899d09a8a1f10ecbb4cd1c1c9e92e28b47f6d5`.
At Order32, batches 256, 1024, and 4096, kappa 1e2 and 1e8, and both Q
modes, every matrix had the same sweep count as the fenced diagnostic
baseline, and all FP64 error metrics matched. For batches 1024 and 4096, all
output files also matched byte for byte. Evidence is retained in
`narrow32-b256-diagnostic.jsonl` and `narrow32-b1024-b4096-diagnostic.jsonl`.
These checks establish neither performance nor the full required coverage.

The diagnostic candidate is saved as
`/tmp/bgesvdj_direct_20261209_task1_narrow32_diag_main`. The uninstrumented
candidate is `/tmp/bgesvdj_direct_20261209_task1_narrow32_uninstrumented_main`
(SHA256 `de7e597a7f4c85c0ca627b4011b937da82bfe86dcc3480559687c2e534c4a5e9`).
Three alternating paired timing rounds are in `narrow32-timing.jsonl`: for
Order32, batches 256/1024/4096, both modes and kappa 1e2/1e8, the median of
each round's baseline/candidate minimum-time ratio ranges from 1.017 to 1.030.
This comparison uses different binaries and may include compilation/layout
effects; it does not isolate the narrowing branch's benefit.

A further experimental switch maps `--order32-tail pad2` to narrowing on and
`pad4` to off. Only batches 256 and 4096 are selected for this control: their
workers have six or seven tail matrices, so both policies otherwise choose
the same initial width. This switch is not a production interface or an
accepted change. Three same-binary paired rounds completed (24 records in
`narrow32-switch-timing.jsonl`), with identical output hashes and aggregate
sweeps in each pair. Median off/on minimum-time ratios ranged from 1.0075 to
1.0309 across the eight combinations. High-kappa batch 4096 was 1.0226 noU
and 1.0269 withU. This is a measured first-stage gain, not the 15–25% estimate
and not evidence for other sizes or modes.

The isolated 4-to-2 extension compiled as diagnostic binary SHA256
`725363e2234987e467ddb23e8329ba3500e31dae6fc45d4c6db396a5948c2878`
(source SHA256 `f2605a69506c3acf19f36e472b8125404b2d997ce6524233829e62f8efd7db34`).
All 12 Order32 cases at batches 256/1024/4096, kappa 1e2/1e8, both Q modes
matched the fenced baseline on each matrix's sweep count, FP64 error, and
output bytes; `narrow32-4to2-diagnostic.jsonl` contains the detailed results.
An uninstrumented same-binary switch comparing 8-to-4 alone versus 8-to-4-to-2
is being built and timed on batch 256/4096 high-kappa inputs. The pad4/pad2
switch is only an experimental control, and both choices have the same initial
width on these specific batches. Three rounds completed; results are in
`narrow32-4to2-timing.jsonl`. At batch 4096 the median of per-round median
time ratios was 1.0042 noU and 1.0065 withU. At batch 256 it was 1.0049 noU
and 0.9960 withU, with two of three withU rounds slower. Thus 4-to-2 is not
yet an accepted unconditional change.
Neither full task 1 nor tasks 2–4 have been completed or accepted.

## Unified task-1 experiment

The unified Order32/24/16 experiment compiled successfully (executable SHA256
`8e5b3eab9ecb90ec3458600a100540137d38167fc887710c4bfa54a3c42b172a`).
All 12 smoke combinations (batch256, kappa1e2/1e8, both Q modes) passed FP64
checks and exact per-matrix sweep equality for off/4/2/1 policies. Every narrow
width was exercised. The previous staged 2-to-1 experiment also confirmed 27
matrices entered width1 at Order32/b4096/kappa1e8; its marker is diagnostic-only.

`task1_campaign.py` now uses an experiment-only persistent host entry point
to reuse one ACL context while running every kernel serially. It still creates
fresh buffers for each configuration, warms up timing kernels three times, and
disables diagnostic writes during timing. The host addition is not a production
change. A new full campaign root records the new executable identity separately
from the original smoke evidence. Production selected sources remain unchanged.

## Task 1 completed evidence and selected policy

The full campaign contains 96 configurations and 288 paired comparisons:
Order16/24/32, batches256/1024/4096/16384, kappa1e2/1e4/1e6/1e8, Q/noQ.
Every candidate output was byte-identical to off, and every individual matrix
sweep count matched exactly. Maximum sigma error was 3.5761484773864346e-6;
maximum FP64 error was 4.204761234628154e-5. An additional 384 paired edge
configurations also matched output bytes and per-matrix sweeps.

Three alternating rounds of same-binary timing used 13 repetitions, dropping
the first three, with diagnostics disabled. Geometric mean speedups for
policies4 / 2 / 1 were Order16: 1.02134 / 1.02809 / 1.02866;
Order24: 1.01443 / 1.02420 / 1.02845;
Order32: 1.02118 / 1.03123 / 1.03265.
The incremental width1 benefit was positive for all 32 Order24 combinations,
but noisy for Order16/32. The selected defaults therefore stop at width2 for
Order16/32 and permit width1 for Order24. Explicit experimental controls remain
available to reproduce all policies. The four required task1 validation suites
also passed with the more aggressive width1 setting: 19 unit tests, NPU edge
cases, 90 compact-edge configurations, and the high-kappa suite. Candidate
executable SHA256: ce71a75367bc3963360cd1c28409730c4651feb09860a7c8478c5bd8d45e0aa7.

Records are in bgesvdj_direct_20261209_task1_campaign_full/timing/edges.
The performance host used only for experiments has SHA256
e63ad0592845dbab0ca207828db2e0b0f0208e1597c7c065a46b686b3fc028d9.
Its persistent ACL context is not a production source change.

Task2 is now being compiled in a separate /tmp/bgesvdj_direct_20261209_task2
tree; no task2 strategy has yet been accepted. Local production is unchanged.
