# Direct-path ablation completion plan

The user's pasted request is the approved specification. Continue serially in
this chat; SSH/SCP connections remain strictly serial. All work below is
complete. Existing artifacts and the frozen baseline executable are preserved.

- [x] Finish and audit the in-flight CSV refresh. Preserve it as an intermediate
  result if subsequent candidates are accepted.
- [x] Retrieve existing task3/task4 logs and JSONs in one serial SSH call. Record
  actual failures, rather than interpreting absent records as rejected ideas.
- [x] Independently test task3 policy bits 2, 4, 8, 16, 32 and 64 in the existing
  experiment executable. Gate approximate instructions on high-kappa FP64
  accuracy first. Compare same-input hashes and per-matrix sweeps for changes
  expected to be arithmetically identical. Time valid candidates in alternating
  rounds of 3 warmups plus 10 event samples; use the median paired speed ratio.
- [x] Correctly prototype Order8 Single/pad4 independently of queue removal.
  Pad4 requires a valid cyclic norm map; Single requires eight padded angle
  entries, independent Q ping-pong buffers and a nonzero Brcb repeat.
- [x] Evaluate Order8 tail32 only for colsPad=8. Use two 64-lane angle repeats,
  disjoint full-width B/Q panels, independent dot scratch and scale storage.
  Keep colsPad>8 at tail16. Verify every live UB range against 47104 floats.
- [x] Add/run host contract checks before retaining changed width/layout
  behavior. Validate Order8 odd rows/columns, tails 1..32, Q/noQ, no-sort,
  fixed sweeps, tolerance, zero/rank-deficient/extreme scales and high kappa.
- [x] Retain only reproducible gains without accuracy regressions. Run all
  four required suites for each accepted task before production selection.
- [x] Verify local/candidate/production hashes, preserve the previous production
  tree, install the selected candidate and refresh the full CSV again if needed.
  Source synchronization, backed-up installation and the final CSV are complete.
- [x] Publish 240 before/after rows, shape/batch/cond aggregates, baseline
  comparison, raw evidence and a report that distinguishes accepted, rejected
  and inconclusive experiments.

Order8 selected live solve ranges (floats, half-open): B A [22832,26928),
B B [26928,31024), Q A [31024,33072), Q B [33072,35120),
dot scratch [35120,39216), Q cosine [39216,40240), Q sine [40240,41264),
scales [41264,41296). Resident row-major Q stays [4096,6144); this avoids
tmp/params while supporting both colsPad8/tail32 and colsPad32/tail16.
Initialization Sort32 scratch may reuse dead B panels and must complete before
solve packing. Local pipeline fences retain their existing producer/consumer
semantics; there is no new AIC or cross-core handoff.

Final selection: dynamic narrowing stops at width2 for Order16/32 and width1
for Order24; micro bit2 is enabled and bit4 is enabled for Order16/24;
Order8 direct retains minSweeps3 and exact8x8 enables Single/pad4 policy3.
Tail32 failed at tail17/batch680 and the ordinary host rejects policies4..7.
The final device headers exactly match the measured combination; the host
has no persistent experimental ACL entry point.

Final binary SHA256:
294684aac55f4a751af1159c7d5c88e2e2f428cd0b37cfefb7ab5e7b6558fd5f.
45 files match locally, in the candidate and in production. Validation is
20 unit tests + 29 NPU edges + 90 compact edges + 8 high-kappa cases.
All 240 refreshed CSV cases / 480 modes converge and have 10 timing samples;
all 130 step0 modes match input SHA256. See FINAL_REPORT.md for measured
accepted/rejected results, caveats, backup identities and all output links.
