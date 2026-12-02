#!/usr/bin/env python3
"""Run selected results.csv cases once and validate outputs against FP64 SVD."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess

import numpy as np

from benchmark_batched_gesvdj import (
    DEFAULT_TOL, BASE_COUNT, build_base, read_csv, seed_from_case, write_batch,
)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_fp64(data, output, chunk_size=128):
    batch, rows, cols = data.shape
    rank = min(rows, cols)
    b = np.fromfile(output / "B_rot.bin", np.float32).reshape(batch, rows, cols)
    sigma = np.fromfile(output / "sigma.bin", np.float32).reshape(batch, rank)
    vt = np.fromfile(output / "Vt.bin", np.float32).reshape(batch, rank, cols)
    q = np.fromfile(output / "Q.bin", np.float32).reshape(batch, rows, rows)
    order = np.fromfile(output / "Q_order.bin", np.int32).reshape(batch, rank)
    errors = {"sigma": 0.0, "b_orth": 0.0, "vt_orth": 0.0,
        "q_orth": 0.0, "q_a": 0.0, "reconstruction": 0.0}
    eye_rows = np.eye(rows, dtype=np.float64)[None, :, :]
    for begin in range(0, batch, chunk_size):
        end = min(batch, begin + chunk_size)
        a64 = data[begin:end].astype(np.float64)
        scale = np.max(np.abs(a64), axis=(1, 2))
        scale = np.where(scale > 0.0, scale, 1.0)
        aa = a64 / scale[:, None, None]
        bb = b[begin:end].astype(np.float64) / scale[:, None, None]
        ss = sigma[begin:end].astype(np.float64) / scale[:, None]
        vv = vt[begin:end].astype(np.float64)
        qq = q[begin:end].astype(np.float64)
        ref = np.linalg.svd(aa, compute_uv=False)
        spectral = np.maximum(ref[:, 0], 1.0)
        errors["sigma"] = max(errors["sigma"], float(np.max(
            np.max(np.abs(np.sort(ss, axis=1)[:, ::-1] - ref), axis=1) / spectral)))
        gram = bb @ np.swapaxes(bb, 1, 2)
        diagonal = np.zeros_like(gram)
        idx = np.arange(rows)
        diagonal[:, idx, idx] = np.diagonal(gram, axis1=1, axis2=2)
        errors["b_orth"] = max(errors["b_orth"], float(np.max(
            np.linalg.norm(gram - diagonal, axis=(1, 2)) / (spectral * spectral))))
        active = ss > np.max(ss, axis=1)[:, None] * 1e-5
        for local in range(end - begin):
            indices = np.flatnonzero(active[local])
            if indices.size:
                active_v = vv[local, indices]
                vt_error = np.linalg.norm(
                    active_v @ active_v.T - np.eye(indices.size, dtype=np.float64))
                errors["vt_orth"] = max(errors["vt_orth"], float(vt_error))
        errors["q_orth"] = max(errors["q_orth"], float(np.max(
            np.linalg.norm(qq @ np.swapaxes(qq, 1, 2) - eye_rows, axis=(1, 2)))))
        qa = qq @ aa
        errors["q_a"] = max(errors["q_a"], float(np.max(
            np.linalg.norm(qa - bb, axis=(1, 2)) /
            np.maximum(np.linalg.norm(aa, axis=(1, 2)), 1.0))))
        sorted_q = np.take_along_axis(qq, order[begin:end, :, None], axis=1)
        rebuilt = np.swapaxes(sorted_q, 1, 2) @ (ss[:, :, None] * vv)
        errors["reconstruction"] = max(errors["reconstruction"], float(np.max(
            np.linalg.norm(rebuilt - aa, axis=(1, 2)) /
            np.maximum(np.linalg.norm(aa, axis=(1, 2)), 1.0))))
    return errors


def make_case_input(case, input_dir, cache):
    m, n, batch = int(case["m"]), int(case["n"]), int(case["batch"])
    kappa = float(case.get("kappa_eff") or case["kappa_target"])
    seed = seed_from_case(case.get("case_id", ""))
    key = (m, n, kappa, seed)
    if key not in cache:
        cache[key] = np.stack([
            build_base(m, n, kappa, seed + 997 * i) for i in range(BASE_COUNT)
        ])
    input_dir.mkdir(parents=True, exist_ok=True)
    path = input_dir / "A_batch.bin"
    input_seed = seed + m * 1009 + n * 101 + int(round(math.log10(kappa) * 1000))
    write_batch(path, m, n, batch, cache[key], input_seed)
    return np.fromfile(path, np.float32).reshape(batch, m, n), path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-csv", type=Path, required=True)
    parser.add_argument("--timing-csv", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    source_rows = [r for r in read_csv(args.source_csv)
        if r.get("api", "").strip() == "gesvdjBatched" and r.get("sort", "").strip() == "1"]
    by_id = {r["case_id"]: r for r in source_rows}
    timing = {r["case_id"]: r for r in read_csv(args.timing_csv)}
    ids = args.case_id or sorted(timing)
    missing = set(ids) - set(by_id) | (set(ids) - set(timing))
    if missing:
        raise ValueError(f"missing case ids: {sorted(missing)}")

    results, cache = [], {}
    for case_id in ids:
        case = by_id[case_id]
        timing_row = timing[case_id]
        name = case_id[:100]
        root = args.artifacts / name
        input_dir, output_dir = root / "input", root / "output"
        data, input_path = make_case_input(case, input_dir, cache)
        input_hash = digest(input_path)
        if input_hash != timing_row["input_sha256"]:
            raise RuntimeError(f"input hash mismatch for {case_id}")
        m, n, batch = int(case["m"]), int(case["n"]), int(case["batch"])
        command = [str(args.exe.resolve()), str(m), str(n), str(batch),
            "--device", str(args.device), "--block", "16", "--max-sweeps",
            str(int(case.get("max_sweeps") or 100)), "--tol", format(DEFAULT_TOL, ".17g"),
            "--repeat", "1", "--compute-q", "--input-dir", str(input_dir.resolve()),
            "--output-dir", str(output_dir.resolve())]
        proc = subprocess.run(command, capture_output=True, text=True, timeout=args.timeout)
        if proc.returncode:
            raise RuntimeError(proc.stdout + proc.stderr)
        metrics = json.loads((output_dir / "metrics.json").read_text())
        errors = validate_fp64(data, output_dir)
        result = {
            "case_id": case_id, "batch": batch, "shape": f"{m}x{n}",
            "ub_batch_width": metrics["l2_plan"]["small_ub_batch_matrices"],
            "aiv_prelude_sweeps": metrics["l2_plan"]["aiv_prelude_sweeps"],
            "sweeps": metrics["sweeps"], "kernel_ms": metrics["stream_ms"][0],
            "errors": errors, "converged": metrics["converged"],
            "input_sha256": input_hash,
        }
        results.append(result)
        print(json.dumps(result), flush=True)
        shutil.rmtree(input_dir, ignore_errors=True)
        shutil.rmtree(output_dir, ignore_errors=True)
    (args.artifacts / "fp64-results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
