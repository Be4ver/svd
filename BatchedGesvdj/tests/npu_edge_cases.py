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
            f"queue completion count mismatch: completed={completed_matrices}, "
            f"workers={sum(worker_counts)}, batch={batch}")
    errors = validate(data, output, compute_q, sorted_output=not no_sort)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/edge-cases"))
    parser.add_argument("--device", type=int, default=1)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)

    # Half the matrices are diagonal and converge immediately; the other half
    # are dense random matrices, sharing queue lanes and resident-tail batches.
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
    small_rect = np.random.default_rng(202612025).standard_normal((1281, 5, 7),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts, "rect_5x7_q",
        small_rect, True, False, args.device))

    medium_rect = np.random.default_rng(202612026).standard_normal((641, 11, 15),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts, "rect_11x15_q",
        medium_rect, True, False, args.device))

    # Batch=81 gives one AIV three simultaneous 16x16 Grams and leaves a
    # partial tail on other lanes, covering batched UB rotations and queues.
    medium = np.random.default_rng(202612023).standard_normal((81, 16, 16),
        dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts, "medium_16x16_q",
        medium, True, False, args.device))

    results.append(run(args.candidate.resolve(), args.artifacts, "mixed_32x32_q", mixed,
        True, False, args.device))

    rect = np.random.default_rng(202612022).standard_normal((321, 19, 31), dtype=np.float32)
    results.append(run(args.candidate.resolve(), args.artifacts, "rect_19x31_no_sort_q",
        rect, True, True, args.device))
    (args.artifacts / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
