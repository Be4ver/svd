# BatchedGesvdj

FP32 batched SVD for Ascend 910B3, supporting `1 <= m,n <= 32` and arbitrary positive batch sizes. The implementation targets CANN 8.2.RC1. Default outputs include singular values, `Vt` and the rotated matrix. Use `--compute-q` for the left transformation and `Q_order`. Use `--values-only` for singular values alone. This option omits the final right-vector normalization and the transfers for `Vt` and the rotated matrix. It cannot be combined with `--compute-q` or `--compute-u`.

## Build and validate

Run on the 910B3 server with device 0:

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH
cmake -S BatchedGesvdj -B BatchedGesvdj/build -DCMAKE_BUILD_TYPE=Release
cmake --build BatchedGesvdj/build --parallel 8
python3 -m unittest discover -s BatchedGesvdj/tests -p 'test_*.py'
python3 BatchedGesvdj/tests/square_validation.py --candidate BatchedGesvdj/build/batched_gesvdj_main --artifacts /tmp/bgesvdj_square --device 0
python3 BatchedGesvdj/tests/npu_edge_cases.py --candidate BatchedGesvdj/build/batched_gesvdj_main --artifacts /tmp/bgesvdj_edge_check --device 0
python3 BatchedGesvdj/tests/validate_high_kappa.py --candidate BatchedGesvdj/build/batched_gesvdj_main --artifacts /tmp/bgesvdj_highk --device 0 --batch 16
```

## Checking the values-only option

[The paired test](tests/check_values_only.py) runs on logical device 1 (physical 7) with a separate idle check. Pass `--binary`, `--csv`, `--generator`, `--guard` and `--out`. Add `--with-u` to include the left transformation. It checks the singular values against the default output and FP64 references for the actual FP32 input. Each case uses a temporary directory. Timing covers the device work between ACL events. The historical noU measurement includes right-vector work.

## Checking all rows of the right factor

The output reports `vt_normalization=positive_norm` when it writes Vt.
Rows of the rotated matrix are scaled by their own positive computed
norms, including norms below 1e-6 times the largest one. A zero norm uses
a zero scale with a safe denominator. Its Vt row stays zero. The routine
does not construct a basis for an exact null space. With `--values-only`
the field is `off`. This change affects the final normalization only.
An FP32 norm can still underflow, and positive norms may already contain
errors from QR and the rotations.

For square inputs [right_vectors.py](tests/right_vectors.py) checks the
number of missing positive rows, unit lengths and the full Frobenius error
of Vt times its transpose, divided by the square root of the order. It
also compares the rotated rows in Q_order with sigma times Vt. The older
active-row check can miss lost directions below 1e-5 of the largest value.

The following runs CAModel without an NPU. Source the CANN environment,
build the Release executable above, and run from the repository root.
Use a fresh output directory for each build. Each case contains three
permuted diagonal matrices at different scales, a rank-deficient matrix
and a zero matrix. Add `--full-rank` to check just the three invertible
matrices. The simulator does not report device timings.

```bash
(
  cd BatchedGesvdj
  bash tests/build_camodel_tail.sh build panelprobe
)
out=$(mktemp -d)
for route in resident queue; do
  orders="8 16 24 32"
  if [ "$route" = queue ]; then orders=32; fi
  PYTHONPATH=paco-mixed-fast/tests python3 BatchedGesvdj/tests/check_vt_model.py \
    --binary BatchedGesvdj/panelprobe --out "$out" --route "$route" \
    --orders $orders --corrected
done
```

## GPU comparison CSV

The repository-root `svd_cases_filled.csv` includes the GPU timings and four BatchedGesvdj columns for supported FP32 cases: NPU time and GPU/NPU speedup with and without U. The root `benchmark_batchedgesvdj_csv.py` runs these cases on `server` using `gen_matrix_batch.py` and the selected remote executable. It uses three warmups and ten timed samples, records the minimum event time, and updates the CSV only after all supported cases finish.

```bash
python benchmark_batchedgesvdj_csv.py --dry-run
python benchmark_batchedgesvdj_csv.py --candidate /path/to/batched_gesvdj_main
```

The recorded inputs are regenerated from each row's dimensions, batch size, condition number, and seed. They match the GPU case metadata but are not guaranteed to be the exact GPU input tensors. Float32 quantization can also move the realized condition number for `cond=1e8`.

## Resident paths and diagnostic controls

Exact 16×16, 24×24 and 32×32 inputs default to the FP32 `square_aiv` kernel.
Each of 40 AIVs owns up to 16 matrices at order 16, or up to eight at
orders 24 and 32. A wavefront Givens QR
preconditions the input in UB, applying the same transformations to optional
Q. Each row then holds B followed by Q when requested. The 16- and 32-column
paths use the actual panel width. Multi-matrix 24-column panels round up to an
even width to align reductions.

Dense Jacobi sweeps use a cyclic schedule ordered by QR row anti-diagonals.
Near convergence the kernel can check all cyclic distances, rotate disjoint
active pairs, then check the updated rows again. At order 16, panels wider
than eight stay on the dense schedule. Each sparse round and the
final zero-rotation check count toward the sweep budget. Busy panels return
to the dense schedule and may narrow as lanes finish. QR is included in
device time and excluded from the Jacobi sweep count. The fixed-sweep
diagnostic remains on the general path.

Use `--legacy-square` for a comparison with the general kernel. Fixed sweeps,
row reordering between sweeps, alternate angle policies, nondefault reduction
or tail policies, and explicit queue execution also use the general kernel.
For rectangular inputs the original padding rules apply. The general Order16
and Order24 paths pad two to four matrices to width 4. Order32 uses width 2
for a pair by default. The 8×8 path is unchanged. See the
[QR comparison](../artifacts/batchedgesvdj-qr-20261215/REPORT.md)
and [previous square measurements](../artifacts/batchedgesvdj-square-20261213/REPORT.md).

`--order32-route direct|queue|auto` compares direct execution with the Gram/Cube
queue. The `auto` policy selects direct execution through batch128. Explicit `queue`
uses the four-sweep Gram panel implementation. `--order32-tail pad2|pad4|single`
compares the two-matrix tail policies. The `single` policy runs two consecutive Singles.
`--order24-reduce whole|block` selects the diagnostic reduction implementation.
the default is `block`, and rectangles with padded columns other than24 retain
WholeReduceSum in either mode.

The compact device checks can be run separately:

```bash
python3 BatchedGesvdj/tests/compact_small_validation.py edges --exe BatchedGesvdj/build/batched_gesvdj_main --root /tmp/bgesvdj_compact_edges
```

## Selected direct-path defaults (December 2026)

Order8 runs directly in AIV resident UB with no Gram/queue prelude and keeps
its three-sweep minimum. Exact 8x8 defaults to Single for a one-matrix tail
and pad4 for two to four matrices. Larger tails retain width8/16.
`--order8-policy 0..3` independently enables Single (bit1) and pad4 (bit2);
zero restores the wider panels. The experimental tail32 mode is disabled
in the production host after a nonfinite-output failure.

Dynamic narrowing defaults to width2 for Order16/32 and width1 for Order24;
it preserves active matrix identities, sweep counters and completed outputs.
`--dynamic-narrow off|4|2|1` selects an ablation endpoint. Fixed-sweep runs
keep their original width. Accepted instruction changes skip the redundant
last-round norm update and directly map Order16/24 norm parameters.
Approximate reciprocal/square-root variants, early thresholds, de Rijk
ordering, Single incremental norms and batched initialization remain
experimental controls; none is enabled by the selected defaults.

The same-input paired measurements and full validation results are recorded
under the repository's `artifacts/direct-20261209/` directory.
