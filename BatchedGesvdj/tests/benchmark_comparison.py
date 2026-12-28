#!/usr/bin/env python3
"""Run same-input small SVD comparisons with an independent FP64 reference."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np


CASES = (
    ("square_1_8", 8, 8, 1281),
    ("rect_1_8", 5, 7, 1281),
    ("square_9_16", 16, 16, 641),
    ("rect_9_16", 11, 15, 641),
    ("square_17_24", 24, 24, 321),
    ("rect_24_15", 24, 15, 321),
    ("rect_32_17", 32, 17, 321),
    ("square_17_32", 32, 32, 321),
    ("rect_17_32", 19, 31, 321),
)


def make_input(case_dir, rows, cols, batch):
    case_dir.mkdir(parents=True, exist_ok=True)
    path = case_dir / "A_batch.bin"
    seed = 20261201 + rows * 1009 + cols * 9176 + batch
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((batch, rows, cols)).astype(np.float32)
    data.tofile(path)
    return data


def validate(data, output, want_q, sorted_output=True):
    batch, rows, cols = data.shape
    rank = min(rows, cols)
    b = np.fromfile(output / "B_rot.bin", np.float32).reshape(batch, rows, cols)
    sigma = np.fromfile(output / "sigma.bin", np.float32).reshape(batch, rank)
    vt = np.fromfile(output / "Vt.bin", np.float32).reshape(batch, rank, cols)
    q = None
    if want_q:
        q = np.fromfile(output / "Q.bin", np.float32).reshape(batch, rows, rows)
        q_order = np.fromfile(output / "Q_order.bin", np.int32).reshape(batch, rank)
    assert all(np.isfinite(x).all() for x in (b, sigma, vt))
    assert np.all(sigma >= 0)
    if sorted_output:
        assert np.all(sigma[:, :-1] >= sigma[:, 1:])

    errors = {"sigma": 0.0, "b_orth": 0.0, "vt_orth": 0.0, "right_eigen": 0.0}
    if want_q:
        errors.update(q_orth=0.0, q_a=0.0, reconstruction=0.0)
    for i in range(batch):
        a64 = data[i].astype(np.float64)
        scale = float(np.max(np.abs(a64))) or 1.0
        aa = a64 / scale
        bb = b[i].astype(np.float64) / scale
        ss = sigma[i].astype(np.float64) / scale
        vv = vt[i].astype(np.float64)
        ref = np.linalg.svd(aa, compute_uv=False)
        spectral = max(float(ref[0]), 1.0)
        errors["sigma"] = max(errors["sigma"],
            float(np.max(np.abs(np.sort(ss)[::-1] - ref)) / spectral))
        gram = bb @ bb.T
        diagonal = np.diag(np.diag(gram))
        errors["b_orth"] = max(errors["b_orth"],
            float(np.linalg.norm(gram - diagonal) / (spectral * spectral)))
        # Full thin Vt includes the orthonormal null-space directions.
        errors["vt_orth"] = max(errors["vt_orth"],
            float(np.linalg.norm(vv @ vv.T - np.eye(rank))))
        # Check the correspondence between Vt and sigma even in the
        # short-side-only orientation, where no left vectors are returned.
        errors["right_eigen"] = max(errors["right_eigen"],
            float(np.linalg.norm(aa.T @ (aa @ vv.T) - vv.T * ss**2) / spectral**2))
        if want_q:
            qq = q[i].astype(np.float64)
            order = q_order[i]
            assert len(set(order.tolist())) == rank
            errors["q_orth"] = max(errors["q_orth"],
                float(np.linalg.norm(qq @ qq.T - np.eye(rows))))
            errors["q_a"] = max(errors["q_a"],
                float(np.linalg.norm(qq @ aa - bb) / (np.linalg.norm(aa) or 1.0)))
            rebuilt = qq[order].T @ (ss[:, None] * vv)
            errors["reconstruction"] = max(errors["reconstruction"],
                float(np.linalg.norm(rebuilt - aa) / (np.linalg.norm(aa) or 1.0)))
    assert errors["sigma"] < 5e-5, errors
    assert max(errors.values()) < 2e-4, errors
    return errors


def run_one(exe, label, case, data, q, args):
    name, rows, cols, batch = case
    case_dir = args.artifacts / name
    input_dir = case_dir / "input"
    output = case_dir / f"{label}_{'q' if q else 'no_q'}"
    command = [str(exe), str(rows), str(cols), str(batch),
        "--device", str(args.device), "--block", "16", "--max-sweeps", str(args.max_sweeps),
        "--tol", "1.1920929e-7", "--repeat", str(args.repeat),
        "--input-dir", str(input_dir), "--output-dir", str(output)]
    if q:
        command.append("--compute-q")
    if args.no_sort:
        command.append("--no-sort")
    completed = subprocess.run(command, capture_output=True, text=True, timeout=600)
    log = completed.stdout + completed.stderr
    (case_dir / f"{label}_{'q' if q else 'no_q'}.log").write_text(log)
    if completed.returncode:
        raise RuntimeError(log)
    metrics = json.loads((output / "metrics.json").read_text())
    errors = validate(data, output, q, sorted_output=not args.no_sort)
    samples = metrics["stream_ms"][1:]
    plan = metrics["l2_plan"]
    return {
        "case": name, "shape": [batch, rows, cols], "version": label,
        "compute_q": q, "batch": batch,
        "sort_enabled": not args.no_sort,
        "ub_batch_width": plan["small_ub_batch_matrices"],
        "sweeps": max(metrics["group_sweeps"]),
        "kernel_ms": statistics.median(samples), "samples_ms": samples,
        "errors": errors,
        "input_sha256": hashlib.sha256((input_dir / "A_batch.bin").read_bytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/compare"))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--max-sweeps", type=int, default=100)
    parser.add_argument("--no-sort", action="store_true")
    args = parser.parse_args()
    if not 2 <= args.repeat <= 100:
        parser.error("--repeat must be in [2, 100] so the first sample can be discarded")
    args.artifacts.mkdir(parents=True, exist_ok=True)
    exes = {"baseline": args.baseline.resolve()}
    if args.candidate:
        exes["candidate"] = args.candidate.resolve()
    results = []
    for case in CASES:
        name, rows, cols, batch = case
        case_dir = args.artifacts / name
        data = make_input(case_dir / "input", rows, cols, batch)
        for q in (False, True):
            for label, exe in exes.items():
                result = run_one(exe, label, case, data, q, args)
                results.append(result)
                print(json.dumps(result), flush=True)
    output = args.artifacts / "results.json"
    output.write_text(json.dumps(results, indent=2))
    labels = list(exes)
    by_key = {(r["case"], r["compute_q"], r["version"]): r for r in results}
    lines = [
        "# BatchedGesvdj small-batch comparison",
        "",
        f"910B3, logical device {args.device}. Baseline and candidate use the same deterministic inputs, "
        f"FP32 tolerance 1.1920929e-7, up to {args.max_sweeps} sweeps, and {args.repeat} event samples (first dropped). "
        "Errors are maxima against independent NumPy FP64 SVD and orthogonality/Q consistency checks.",
        "",
        "| Shape / mode | Batch | UB width baseline/candidate | Sweeps baseline/candidate | Kernel ms baseline/candidate | Max error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case_name, rows, cols, batch in CASES:
        for q in (False, True):
            b = by_key[(case_name, q, labels[0])]
            c = by_key[(case_name, q, labels[-1])]
            err = max(c["errors"].values())
            mode = "with Q" if q else "no Q"
            lines.append(
                f"| {rows}x{cols}, {mode} | {batch} | "
                f"{b['ub_batch_width']} / {c['ub_batch_width']} | "
                f"{b['sweeps']} / {c['sweeps']} | {b['kernel_ms']:.3f} / {c['kernel_ms']:.3f} | {err:.2e} |"
            )
    lines += [
        "",
        "Candidate timings include the resident UB tail (widths 16/16/8/8 for Gram orders 8/16/24/32). "
        "Performance changes are workload-dependent; use the table as a direct same-input comparison.",
        "",
        f"Detailed samples, input hashes, and per-check errors: [`results.json`]({output.name}).",
        "",
    ]
    report = args.artifacts / "report.md"
    report.write_text("\n".join(lines))
    print(f"report={output}")


if __name__ == "__main__":
    main()
