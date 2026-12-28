#!/usr/bin/env python3
"""Exercise odd shapes, partial panels, and legacy CLI modes on 910B3."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmark_comparison import validate


CASES = (
    (3, 5, 1, True),
    (7, 9, 17, False),
    (13, 17, 39, True),
    (19, 23, 40, False),
    (24, 24, 41, True),
    (25, 29, 39, False),
    (32, 17, 41, True),
)


def make_input(rows, cols, batch, seed):
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((batch, rows, cols), dtype=np.float32)
    data[0, 0, :] = 0.0
    if batch > 1:
        data[1, rows - 1, :] = 0.0
    if batch > 2:
        data[2, :, :] = 0.0
    return data


def run(exe, root, rows, cols, batch, want_q, device, *, fixed=False,
        no_sort=False):
    name = f"{rows}x{cols}_b{batch}_q{int(want_q)}"
    if fixed:
        name += "_fixed"
    if no_sort:
        name += "_no_sort"
    case = root / name
    input_dir, output_dir = case / "input", case / "output"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    data = make_input(rows, cols, batch, 202612060 + rows * 101 + cols * 7 + batch)
    data.tofile(input_dir / "A_batch.bin")
    sweeps = 20 if fixed else 200
    command = [str(exe), str(rows), str(cols), str(batch), "--device", str(device),
        "--block", "16", "--max-sweeps", str(sweeps), "--tol", "1.1920929e-7",
        "--repeat", "3", "--input-dir", str(input_dir), "--output-dir",
        str(output_dir)]
    if want_q:
        command.append("--compute-q")
    if fixed:
        command.append("--fixed-sweeps")
    if no_sort:
        command.append("--no-sort")
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    log = completed.stdout + completed.stderr
    (case / "run.log").write_text(log, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"{name}: {log}")
    metrics = json.loads((output_dir / "metrics.json").read_text(encoding="utf-8"))
    errors = validate(data, output_dir, want_q=want_q, sorted_output=not no_sort)
    if metrics["completed_matrices"] != batch or not metrics["converged"]:
        raise RuntimeError(f"{name}: incomplete/nonconverged metrics {metrics}")
    if fixed and (metrics["sweeps"] != sweeps or
            abs(metrics["average_sweeps"] - sweeps) > 1e-6):
        raise RuntimeError(f"{name}: fixed sweep count mismatch {metrics}")
    result = {
        "case": name,
        "shape": [batch, rows, cols],
        "compute_q": want_q,
        "fixed_sweeps": fixed,
        "no_sort": no_sort,
        "converged": metrics["converged"],
        "sweeps": metrics["sweeps"],
        "average_sweeps": metrics["average_sweeps"],
        "row_permutation_enabled": metrics["row_permutation_enabled"],
        "errors": errors,
    }
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    exe = args.candidate.resolve()

    results = [run(exe, args.artifacts, rows, cols, batch, want_q,
        args.device, no_sort=(rows, cols) == (7, 9))
        for rows, cols, batch, want_q in CASES]
    results.append(run(exe, args.artifacts, 24, 24, 41, True,
        args.device, fixed=True))
    (args.artifacts / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps({"cases": len(results), "all_passed": True}))


if __name__ == "__main__":
    main()
