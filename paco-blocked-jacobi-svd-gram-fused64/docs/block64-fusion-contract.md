# Block64 fusion and automatic block selection

This candidate preserves the prior 87-file gram-fused source snapshot and its
binary. Environment remains CANN/Ascend C 8.2.RC1, mixed AIC/AIV, 910B3,
20 AIC / 40 AIV, logical device 1 (physical device 7).

Default block selection uses the requested input M, before optional QR:
M < 1024:16; 1024 <= M < 4096:32; M >= 4096:64. `--block auto` explicitly
requests this policy; an explicit 16/32/64 overrides it. This first policy does
not use N, batch, padded dimensions, or the reduced QR dimension.

## Block64 UB lifetime, float offsets

G occupies [0,16384), and R occupies [16384,32768). Before R initialization,
reuse R[0,4096) for the complete cross threshold and R[4096,8192) for absolute
cross values. CrossActive residuals occupy tmp [32768,36864); ReduceMax uses
tmp2 at36864. RunLoaded uses [24576,...) for ratio reduction, then collects
at most eight pivot indices before AccurateRowDot reuses [16384,28672).
All scratch is disjoint from G and the maps/masks above float41984.

After correction, S_V orders scalar G stores before CrossActive vector reads.
Recheck activity using the original threshold arithmetic; only then initialize
R and execute the existing 64 pivot rounds. AccurateRowDot, its 1024-lane
Dekker/TwoSum order, ratio eligibility (1,4], <=8 pivots, and cp>=1024
eligibility for block64 stay unchanged. Small blocks retain their prior code.

## Data and synchronization contract

| Phase | Producer/owner | Consumer | Completion |
|---|---|---|---|
| Gram | Existing AIC owner | Assigned AIV | Exact source versions and GramAck |
| Screen/refine | Same assigned AIV | Resident G and debug GM Gram | Existing local events; matching source B versions remain held |
| R | Same assigned AIV | Existing AIC owner | Existing ReleaseOutputs before ApplyRequest |
| Apply B/Q | Existing AIC owner | Later pair tasks | Existing ApplyAck, block Version, QVersion and R slot lifetime |

No owner, pair ordering, queue, global barrier, participant count or early return
changes. All launched endpoints still execute the original synchronization.
Profile builds use the existing six per-AIV counters and are excluded from
formal kernel event timing. Counts and overlapping cycles do not measure AIC
wait time; final whole-kernel event timing is reported separately.

Validation: automatic/explicit boundary tests, last cross pivot fixtures,
short-row exclusion, nonaligned row tails, bitwise comparison against prior
gram-fused, Q off/on, repeated ABBA 4096/8192, and FP64 posterior checks.
