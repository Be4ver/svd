#!/usr/bin/env python3
"""Exercise mixed per-matrix convergence and unsorted rectangular output."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmark_comparison import validate


def run(exe, root, name, data, compute_q, no_sort, device):
    batch, rows, cols = data.shape
    case = root / name
    input_dir, output = case / "input", case / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    data.tofile(input_dir / "A_batch.bin")
    command = [str(exe), str(rows), str(cols), str(batch), "--device", str(device),
        "--block", "16", "--max-sweeps", "200", "--tol", "1.1920929e-7",
        "--repeat", "5", "--input-dir", str(input_dir), "--output-dir", str(output)]
    if compute_q:
        command.append("--compute-q")
    if no_sort:
        command.append("--no-sort")
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    log = completed.stdout + completed.stderr
    (case / "run.log").write_text(log)
    if completed.returncode:
        raise RuntimeError(log)
    metrics = json.loads((output / "metrics.json").read_text())
    worker_counts = [int(count) for count in metrics["worker_completed_counts"]]
    completed_matrices = int(metrics["completed_matrices"])
    if len(worker_counts) != 40 or any(count < 0 for count in worker_counts):
        raise RuntimeError(f"invalid AIV worker completion counts: {worker_counts}")
    if completed_matrices != batch or sum(worker_counts) != batch:
        raise RuntimeError(
            f"AIV completion count mismatch: completed={completed_matrices}, "
            f"workers={sum(worker_counts)}, batch={batch}")
    errors = validate(data, output, compute_q, sorted_output=not no_sort)
    must_converge = {
        "order16_batch17_tail1_q", "order16_batch281_tail7_q",
        "order16_batch360_tail9_q", "order32_batch1_q", "order32_batch7_q",
        "order16_rect_16x32_batch17_q",
        "order32_batch8_q", "order32_batch9_q", "order32_batch320_full_no_q",
        "order24_batch1_q", "order24_batch7_q", "order24_batch8_q",
        "order24_batch9_q", "order24_batch1_no_q", "order24_batch320_q",
        "order24_rect_17x24_q",
        "order24_rect_24x15_q", "order24_rect_24x32_q",
        "order32_rect_32x17_batch1_q", "order32_rect_32x17_batch41_q",
    }
    if name in must_converge and not metrics["converged"]:
        raise RuntimeError(f"resident tail did not converge for {name}")
    plan = metrics["l2_plan"]
    stream_samples = [float(sample) for sample in metrics["stream_ms"][1:]]
    result = {
        "case": name,
        "shape": [batch, rows, cols],
        "batch": batch,
        "completed_matrices": completed_matrices,
        "worker_completed_counts": worker_counts,
        "validated_matrices": batch,
        "stream_ms": stream_samples,
        "ub_batch_width": plan["small_ub_batch_matrices"],
        "aiv_prelude_sweeps": plan["aiv_prelude_sweeps"],
        "sweeps": max(metrics["group_sweeps"]),
        "kernel_ms": float(np.median(stream_samples)),
        "errors": errors,
        "converged": metrics["converged"],
        "sort_enabled": not no_sort,
        "compute_q": compute_q,
    }
    print(json.dumps(result), flush=True)
    return result


def extreme_scale_case():
    data = np.random.default_rng(202612056).standard_normal((2, 5, 7),
        dtype=np.float32)
    data[0] *= np.float32(1e-25)
    data[1] *= np.float32(1e25)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/edge-cases"))
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--scale-only", action="store_true",
        help="run only the extreme-magnitude normalization regression")
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)

    scale_data = extreme_scale_case()
    if args.scale_only:
        result = run(args.candidate.resolve(), args.artifacts,
            "rect_5x7_extreme_scale_q", scale_data, True, False, args.device)
        (args.artifacts / "results.json").write_text(json.dumps([result], indent=2))
        return

    # Half the matrices are diagonal and converge immediately; the other half
    # are dense random matrices, sharing AIV lanes and partial panels.
    rng = np.random.default_rng(202612021)
    mixed = rng.standard_normal((321, 32, 32), dtype=np.float32)
    for k in range(160):
        mixed[k].fill(0)
        np.fill_diagonal(mixed[k], np.geomspace(1.0, 1e-2, 32).astype(np.float32))
    # Include a few zero and rank-deficient members to cover final row handling.
    mixed[0].fill(0)
    mixed[1, 8:, :] = 0
    small_square = np.random.default_rng(202612024).standard_normal((1281, 8, 8),
        dtype=np.float32)
    results = [run(args.candidate.resolve(), args.artifacts, "square_8x8_q",
        small_square, True, False, args.device)]
    for height, width in ((3, 1), (32, 1), (32, 8), (17, 9), (31, 16), (32, 24)):
        tall = rng.standard_normal((41, height, width), dtype=np.float32)
        tall[0] = 0
        tall[1, 1:] = 0
        if width > 1:
            tall[2, :, -1] = tall[2, :, 0]
        for compute_q in ([False, True] if width == 1 else [False]):
            results.append(run(args.candidate.resolve(), args.artifacts,
                f"tall_{height}x{width}_q{int(compute_q)}", tall, compute_q, False, args.device))
    small_rect = np.random.default_rng(202612025).standard_normal((1281, 5, 7),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts, "rect_5x7_q",
        small_rect, True, False, args.device))

    medium_rect = np.random.default_rng(202612026).standard_normal((641, 11, 15),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts, "rect_11x15_q",
        medium_rect, True, False, args.device))

    # Batch=81 gives one AIV three simultaneous 16x16 Grams and leaves a
    # partial tail on other lanes, covering batched UB rotations and stores.
    medium = np.random.default_rng(202612023).standard_normal((81, 16, 16),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts, "medium_16x16_q",
        medium, True, False, args.device))

    medium_short = np.random.default_rng(202612029).standard_normal((17, 16, 16),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order16_batch17_tail1_q", medium_short, True, False, args.device))
    medium_partial = np.random.default_rng(202612030).standard_normal((281, 16, 16),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order16_batch281_tail7_q", medium_partial, True, False, args.device))
    medium_nine = np.random.default_rng(202612031).standard_normal((360, 16, 16),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order16_batch360_tail9_q", medium_nine, True, False, args.device))

    # Zero-prelude Order16 uses direct resident initialization. The widest
    # padded panel exercises the full B-coefficient region next to UB scales.
    direct_rect = np.random.default_rng(202612032).standard_normal(
        (17, 16, 32), dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order16_rect_16x32_batch17_q", direct_rect, True, False, args.device))

    for batch in (1, 7, 8, 9):
        order24 = np.random.default_rng(202612060 + batch).standard_normal(
            (batch, 24, 24), dtype=np.float32)
        results.append(run(args.candidate.resolve(), args.artifacts,
            f"order24_batch{batch}_q", order24, True, False, args.device))

    order24_no_q = np.random.default_rng(202612061).standard_normal(
        (1, 24, 24), dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order24_batch1_no_q", order24_no_q, False, False, args.device))

    full_order24 = np.random.default_rng(202612070).standard_normal(
        (320, 24, 24), dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order24_batch320_q", full_order24, True, False, args.device))

    rect_order24 = np.random.default_rng(202612071).standard_normal(
        (41, 17, 24), dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order24_rect_17x24_q", rect_order24, True, False, args.device))

    rect_order24_narrow = np.random.default_rng(202612073).standard_normal(
        (41, 24, 15), dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order24_rect_24x15_q", rect_order24_narrow, True, False, args.device))

    rect_order24_wide = np.random.default_rng(202612072).standard_normal(
        (41, 24, 32), dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order24_rect_24x32_q", rect_order24_wide, True, False, args.device))

    for batch in (1, 41):
        rect_order32 = np.random.default_rng(202612080 + batch).standard_normal(
            (batch, 32, 17), dtype=np.float32)
        results.append(run(args.candidate.resolve(), args.artifacts,
            f"order32_rect_32x17_batch{batch}_q", rect_order32,
            True, False, args.device))

    results.append(run(args.candidate.resolve(), args.artifacts, "mixed_32x32_q", mixed,
        True, False, args.device))

    for batch in (1, 7, 8, 9):
        tiny_order32 = np.random.default_rng(202612040 + batch).standard_normal(
            (batch, 32, 32), dtype=np.float32)
        results.append(run(args.candidate.resolve(), args.artifacts,
            f"order32_batch{batch}_q", tiny_order32, True, False, args.device))

    full_order32 = np.random.default_rng(202612050).standard_normal((320, 32, 32),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order32_batch320_full_no_q", full_order32, False, False, args.device))

    # Exercise resident Gather-map tail widths 1 (one active matrix) and 7
    # (partial K chunk) in addition to the width-8/full batch in mixed above.
    short_batch = np.random.default_rng(202612027).standard_normal((17, 32, 32),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order32_batch17_tail1_q", short_batch, True, False, args.device))
    partial_batch = np.random.default_rng(202612028).standard_normal((281, 32, 32),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts,
        "order32_batch281_tail7_q", partial_batch, True, False, args.device))

    rect = np.random.default_rng(202612022).standard_normal((321, 19, 31), dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts, "rect_19x31_no_sort_q",
        rect, True, True, args.device))
    results.append(run(args.candidate.resolve(), args.artifacts,
        "rect_5x7_extreme_scale_q", scale_data, True, False, args.device))
    # Exercise output elision on A^T and the full orthogonal extension.
    for m, n in [(32, 1), (32, 2), (32, 8), (17, 12), (32, 24), (25, 24)]:
        data = np.random.default_rng(4242 + n).standard_normal((41, m, n), dtype=np.float32)
        data[0] = 0
        if n > 1:
            data[1, :, -1] = data[1, :, 0]
            data[2] *= np.geomspace(1., 1e-15, n)
            data[3] = data[3, :, :1]
        for q in (True, False):
            name = f"tall_{m}x{n}_q{int(q)}"
            result = run(args.candidate.resolve(), args.artifacts, name, data, q, False, args.device)
            if not result["converged"]:
                raise RuntimeError(f"tall solve did not converge for {name}")
            results.append(result)
    (args.artifacts / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
