# Gram refinement fusion contract

Independent candidate copied from baseline-refined's 79-file manifest. The
original fastest binary and the c45d7510 all-block refined binary remain intact.

Scope: native core-local block16/32, crossOnly, non-R-accumulate. Block64 and
other paths retain the legacy post-solve refinement. The topology remains
20 AIC / 40 AIV; no queue, owner, round, launch interface or shared descriptor changes.

The existing AIC publishes Gram for matching block versions. AIV loads it once
and computes CrossActive's original threshold and absolute cross entries. Before
initializing R, the refiner consumes those resident tensors, preserving the
maximum ratio (1,4] and <=8 selected entries policy. AccurateRowDot is unchanged.
Symmetric corrected entries remain in resident G; GM is also updated for debug
and evidence. AIV reruns CrossActive after any change, then solves/stores R once.
ApplyRequest is published only after the existing ReleaseOutputs completion.

UB lifetime: resident G is [0,d*d); absolute cross uses R at float4096, threshold
uses tmp at16384, activity residual uses trans at8192, reduction scratch24576.
Candidate indices are collected before dot scratch overwrites threshold.
AccurateRowDot scratch [16384,28672) is dead coefficient scratch before R init.
Maps and activeMask (block16 float29760, block32 float33856) are untouched.
S_V orders corrected scalar G stores before the second CrossActive/vector work.
All Version/GramAck/ApplyAck/QVersion and R slot rules remain unchanged.

Optional diagnostic build uses the six unused words in each AIV's existing
32-byte status publication: screen calls, dot count, refinement ticks (inclusive
of dots), dot ticks, solver calls, solver ticks (exclusive of refiner). Saturation
to UINT32_MAX flags overflow. Per-core times overlap and must not be summed as
kernel latency. Profiling builds are excluded from ABBA performance comparison.

Tests: captured false-active and true-active fixtures; same-input output/sweep
comparison against c45d7510; random/tail/batch/rank/scale/Q regressions; ABBA
512/1024/4096 block16/32 and full FP64 posterior validation. Strict posterior
stopping is reported separately and is not claimed by this optimization.
