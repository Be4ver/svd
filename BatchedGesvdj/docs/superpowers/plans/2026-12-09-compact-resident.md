# Compact Resident stages 2 and 3

Continue the user's prescribed sequence after the full Task 1 validation.
Keep every stage binary, source snapshot and measurement separate.

Task 2: add Order32 compact widths 4 and experimental 2; preserve Single for
one matrix and width 8 for larger tails. Scale all angle/reduction/broadcast
lengths together. Build a byte-offset norm permutation once per solve and
use Gather when sub-8 lanes cannot satisfy 32-byte Copy strides. Reuse the
dead Gram angle-map region, retaining all Resident UB ranges. Compare direct
Resident with the four-sweep queue on the same inputs; select routing from
end-to-end measurements. Both AIC and AIV must use the same route predicate.

Task 3: extend compact widths to Order16/24, including actual width-1 B/Q
panels and padded angle fields (8 for Order16, 16 for Order24). Preserve
ping-pong ownership, cyclic permutations and all public sweep controls.
Compare Order24 reductions before selecting any replacement.

For each task: host contracts, build on server/device 0, smoke and compact
tail boundaries, existing edge/compatibility suites, identical-input baseline
regression, all four condition numbers for all orders, then the complete
132-row CSV-aligned table. Record misses against GPU targets explicitly.

No new cross-engine handoffs or round-local scalar synchronization. Each AIV
owns its UB. Direct mode AIVs publish initialization tokens and solve disjoint
matrix groups; AICs consume the same tokens and exit. Queue mode retains the
existing ticket/slot/epoch protocol unchanged.

Task 2 measurements (64 configurations): direct beats queue on all 24
matching route comparisons, geometric mean 1.3986; pad2 wins all eight count2
comparisons. Selected host defaults are direct and pad2. Full validation is
in progress; Task 3 implementation waits for that stage to finish.

Task 3 reviewed details: a single-matrix solver should refresh both norms
with vector reductions each round, as the working Order32 Single does;
maintaining and copying a norm cache costs more instructions at these sizes.
Use independent B/Q ping-pong buffers already assigned for each order.
Order16 uses B at28208/0, Q at8192/36400, coefficients40496/16384.
Order24 uses B at12288/0, Q atsortScratch/residentQ, existing rNext coefficient
planes. Round arithmetic stays in Vector; scalar reads occur only per sweep.
Order24's 12 pivots use 16-element angle fields and aligned map planes, not
an unaligned map offset at12 floats. For compact24 width4, use48 valid pivots
in64-element fields; pad norm-map planes to the angle field width.

Order24 reduction experiment: retain WholeReduceSum as control. For compact
width4/fullwidth8 with colsPad24, BlockReduceSum can first produce three sums
per row in dead r_ [6144,12288). Three persistent maps in nextTransposeIdx_
select chunk0/1/2 and two vector Adds combine them. Those maps do not alias
padded norm permutation maps in transposeIdx_. Compare end-to-end, including
mapping setup, for both Q modes and two conditions before selecting it.
Single uses WholeReduceSum, avoiding padding extra B/Q rows for the probe.

Reviewed Order24 float intervals: B0 [0,6144), reduction scratch [6144,12288),
B1 [12288,18432), product/coefficient workset [18432,24576), norm scratch
[24576,25600), broadcast29696, params30208, maps32640, next map33664,
sort/Q-A35792, Q-B41936..46544. Map planes and Q panel ownership remain
separate. The block-reduction option introduces no AIC work or handoff.

Task3 Single phase ownership (all addresses are float offsets in each AIV UB):
Load/pack reads compact row-major B/Q, writes independent cyclic B/Q panels.
Order16 starts B at28208 and Q at36400; Order24 starts B at12288 and Q at35792.
Every rotation reads the current panels and writes the opposite buffers; the
B/Q ownership bits flip together after a complete round. Coefficients and
products share dead worksets with explicit sequential vector dependencies.
At sweep end only, V_S exposes active counters to scalar completion logic.
Final unpack writes into the opposite panel before copying to the designated
B/Q output region when necessary. No GM or cross-endpoint sharing is added.
Single rows keep ordinary WholeReduceSum. The block experiment is restricted
to Order24 compact/full panels with24 columns, where each row has exactly
three8-float chunks; padded32-column rectangles keep the existing reducer.
