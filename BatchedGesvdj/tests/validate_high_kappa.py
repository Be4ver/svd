#!/usr/bin/env python3
"""Validate high-condition-number row-preordered SVD outputs against FP64."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from benchmark_batched_gesvdj import BASE_COUNT, build_base, seed_from_case, write_batch
from benchmark_comparison import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--orders", type=int, nargs="+", default=(8, 16, 24, 32))
    parser.add_argument("--no-row-permutation", action="store_true")
    parser.add_argument("--resident-row-reorder", type=int, default=None)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)

    results = []
    for rows in args.orders:
        for kappa in (1e6, 1e8):
            cols = rows
            case_id = (f"t5-f32-{rows}x{cols}-b{args.batch}-k{int(kappa)}-"
                "s20261127-gesvdjBatched-econ-sort1-toldefault-sw100")
            seed = seed_from_case(case_id)
            bases = np.stack([
                build_base(rows, cols, kappa, seed + 997 * i)
                for i in range(BASE_COUNT)
            ])
            input_seed = (seed + rows * 1009 + cols * 101 +
                int(round(np.log10(kappa) * 1000)))
            case_dir = args.artifacts / f"{rows}x{cols}_k{int(kappa)}"
            input_dir, output_dir = case_dir / "input", case_dir / "output"
            input_dir.mkdir(parents=True, exist_ok=True)
            output_dir.mkdir(parents=True, exist_ok=True)
            input_path = input_dir / "A_batch.bin"
            write_batch(input_path, rows, cols, args.batch, bases, input_seed)
            data = np.fromfile(input_path, dtype=np.float32).reshape(
                args.batch, rows, cols)
            command = [str(args.candidate.resolve()), str(rows), str(cols),
                str(args.batch), "--device", str(args.device), "--block", "16",
                "--max-sweeps", "100", "--tol", "1.1920929e-7", "--repeat", "4",
                "--compute-q", "--input-dir", str(input_dir), "--output-dir",
                str(output_dir)]
            if args.no_row_permutation:
                command.append("--no-row-permutation")
            if args.resident_row_reorder is not None and rows in (24, 32):
                command.extend(["--resident-row-reorder",
                    str(args.resident_row_reorder)])
            completed = subprocess.run(command, capture_output=True, text=True,
                timeout=600)
            log = completed.stdout + completed.stderr
            (case_dir / "run.log").write_text(log, encoding="utf-8")
            if completed.returncode:
                raise RuntimeError(f"{case_id}: {log}")
            metrics = json.loads((output_dir / "metrics.json").read_text())
            if not metrics["converged"] or metrics["completed_matrices"] != args.batch:
                raise RuntimeError(f"{case_id}: incomplete or nonconverged output")
            errors = validate(data, output_dir, want_q=True, sorted_output=True)
            result = {
                "shape": [args.batch, rows, cols],
                "kappa": kappa,
                "row_permutation_enabled": metrics.get("row_permutation_enabled"),
                "converged": metrics["converged"],
                "sweeps": metrics["sweeps"],
                "average_sweeps": metrics["average_sweeps"],
                "resident_row_reorder_sweep": metrics.get("resident_row_reorder_sweep", 0),
                "errors": errors,
            }
            results.append(result)
            print(json.dumps(result), flush=True)

    (args.artifacts / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
