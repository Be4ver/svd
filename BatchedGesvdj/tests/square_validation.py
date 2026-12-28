#!/usr/bin/env python3
"""Validate the 16/24/32 AIV solver and its compatibility routes against FP64."""
import argparse
import filecmp
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmark_comparison import validate


def cases(n):
    rng = np.random.default_rng(20261213 + n)
    # Include every compact panel width and tails across a full set of 40 panels.
    batches = (1, 2, 39, 41, 79, 81, 127, 161, 201, 241, 319, 361)
    if n == 16:
        batches += (64, 401, 441, 481, 521, 561, 639, 641)
    for batch in batches:
        data = rng.standard_normal((batch, n, n)).astype(np.float32)
        yield f"b{batch}", data, (), True

    # Repeated singular values, empty QR pivots, the fixed ring vertex,
    # and rotations confined to just two rows of an otherwise idle panel.
    pairs = np.tile(np.eye(n, dtype=np.float32), (281, 1, 1))
    for k, matrix in enumerate(pairs):
        i, j = k % n, (k + 1 + k // n) % n
        if k % 3 == 0:
            matrix[:, i] = 0
        matrix[j, i] = (1e-4, 0.5, -0.25)[k % 3]
        if k % 5 == 0:
            matrix[[i, n - 1]] = matrix[[n - 1, i]]
    yield "sparse_pairs", pairs, ("--no-row-permutation",), True

    special = rng.standard_normal((41, n, n)).astype(np.float32)
    special[0] = 0
    special[1] *= 1e-25
    special[2] *= 1e25
    special[3, -1] = special[3, 0]
    special[4, -1] = special[4, 0] + 1e-6 * special[4, 1]
    yield "special", special, ("--no-sort", "--no-row-permutation"), True

    # Exercise a late peak in both a pair and a Single. At 24/32, offset
    # 512 catches overlap between the input to WholeReduceMax and its output.
    peak = np.zeros_like(special)
    peak.reshape(41, -1)[:, min(512, n * n - 1)] = np.linspace(0.5, 2., 41)
    yield "peak", peak, (), True

    # Each AIV gets four diagonal, two dense and two high-condition matrices
    # in one panel. Worker zero gets one extra matrix in the same panel
    # at order 16 or in a second, single-matrix panel at orders 24 and 32.
    mixed = rng.standard_normal((321, n, n)).astype(np.float32)
    mixed[:160] = np.eye(n)
    for start, kappa in ((240, 1e6), (280, 1e8)):
        u, _ = np.linalg.qr(rng.standard_normal((40, n, n)))
        v, _ = np.linalg.qr(rng.standard_normal((40, n, n)))
        mixed[start:start + 40] = (u * np.geomspace(1, 1 / kappa, n)) @ v.transpose(0, 2, 1)
    yield "mixed", mixed, ("--sweep-diagnostics",), True
    yield "mixed_repeat", mixed, (), True
    yield "no_narrow", mixed, ("--dynamic-narrow", "off"), True
    dense = mixed[160:201]
    yield "fixed", dense, ("--fixed-sweeps", "--max-sweeps", "20"), False
    # A one-column tail fits the padded QR panel on all three orders.
    # An explicit permutation still selects the general rectangle path.
    yield "rectangle", dense[:, :, :-1], (), True
    yield "rectangle_manual", dense[:, :, :-1], ("--row-permutation",), False


def run(args, name, data, compute_q, extra, square):
    batch, rows, cols = data.shape
    case = args.artifacts / name
    inp, out = case / "input", case / "output"
    inp.mkdir(parents=True, exist_ok=True)
    data.tofile(inp / "A_batch.bin")
    cmd = [str(args.candidate), str(rows), str(cols), str(batch), "--device", str(args.device),
           "--input-dir", str(inp), "--output-dir", str(out), "--repeat", "3", *extra]
    if compute_q:
        cmd.append("--compute-q")
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    (case / "run.log").write_text(proc.stdout + proc.stderr)
    if proc.returncode:
        raise RuntimeError(f"{name}: {proc.stdout}{proc.stderr}")

    m = json.loads((out / "metrics.json").read_text())
    route = ("square_aiv" if square else "resident_aiv", 0, 40)
    assert m["kernel_launches"] == 1, name
    assert (m["schedule"], m["launch_aic"], m["launch_aiv"]) == route, name
    assert m["compute_q"] == compute_q and m["sort_enabled"] == ("--no-sort" not in extra), name
    assert m["converged"] and m["completed_matrices"] == batch, name
    assert sorted(m["worker_completed_counts"]) == [(batch + i) // 40 for i in range(40)], name
    assert len(m["stream_ms"]) == 3 and all(np.isfinite(t) and t > 0 for t in m["stream_ms"]), name
    if "--fixed-sweeps" in extra:
        assert m["sweeps"] == 20 and m["total_sweeps"] == 20 * batch, name
    if "--sweep-diagnostics" in extra:
        counts = np.fromfile(out / "matrix_sweeps.bin", np.int32)
        stages = np.fromfile(out / "matrix_narrow_stages.bin", np.int32)
        assert counts.size == batch and np.all(counts > 0) and counts.sum() == m["total_sweeps"], name
        assert stages.size == batch and np.all(stages >= 0) and np.any(stages > 0), name
    if compute_q:
        assert np.isfinite(np.fromfile(out / "Q.bin", np.float32)).all(), name
        order = np.fromfile(out / "Q_order.bin", np.int32)
        assert np.all((order >= 0) & (order < rows)), name
    errors = validate(data, out, compute_q, sorted_output="--no-sort" not in extra)
    return dict(case=name, shape=data.shape, compute_q=compute_q, schedule=m["schedule"],
                sweeps=m["sweeps"], converged=m["converged"], errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    args.candidate = args.candidate.resolve()
    results = []
    for n in (16, 24, 32):
        for label, data, extra, square in cases(n):
            for q in (False, True):
                name = f"n{n}_{label}_q{int(q)}"
                result = run(args, name, data, q, extra, square)
                if label == "mixed_repeat":
                    first = args.artifacts / f"n{n}_mixed_q{int(q)}" / "output"
                    second = args.artifacts / name / "output"
                    files = ["sigma", "B_rot", "Vt"] + (["Q", "Q_order"] if q else [])
                    for key in files:
                        assert filecmp.cmp(first / (key + ".bin"), second / (key + ".bin"),
                                          shallow=False), (name, key)
                results.append(result)
                print(json.dumps(result), flush=True)
    (args.artifacts / "results.json").write_text(json.dumps(results, indent=2))
    print(f"Passed {len(results)} configurations")


if __name__ == "__main__":
    main()
