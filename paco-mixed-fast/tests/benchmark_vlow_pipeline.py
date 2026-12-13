#!/usr/bin/env python3
"""Resumable 910B3 comparison of both V_low QR1 modes and the FP32 baseline."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import scipy.linalg as la

from validate_mixed import ROOT, preflight, verify


SPECTRA = ("gaussian", "dct_k100", "kappa1e4", "kappa1e8", "clustered")
MODES = ("qr1_fp16", "qr1_fp32", "pure_fp32")


def check_campaign_identity(base, binary, repeat, sweeps, tol):
    identity = {"binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                "repeat": repeat,"max_sweeps": sweeps,"tol": tol,
                "driver_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest = base / 'manifest.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError('campaign identity changed; use a fresh output directory')
    elif (base / 'results.json').exists():
        raise ValueError('missing campaign identity; use a fresh output directory')
    else:
        manifest.write_text(json.dumps(identity,indent=2))


def spectrum_values(rank, kind):
    if kind == "clustered":
        levels = np.geomspace(1.0, 1e-8, 8)
        return np.repeat(levels, (rank + 7) // 8)[:rank]
    condition = 100.0 if kind == "dct_k100" else float(kind.removeprefix("kappa"))
    return np.geomspace(1.0, 1.0 / condition, rank)


def dct_basis(rows, cols, rng):
    x = np.arange(rows, dtype=np.float64)[:, None]
    k = np.arange(cols, dtype=np.float64)[None, :]
    q = np.cos(np.pi * (x + 0.5) * k / rows) * np.sqrt(2.0 / rows)
    q[:, 0] /= np.sqrt(2.0)
    q = q[:, rng.permutation(cols)]
    q *= rng.choice(np.array([-1.0, 1.0]), size=cols)[None, :]
    return q


def make_matrix(rows, cols, kind, seed):
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return rng.standard_normal((rows, cols), dtype=np.float32)
    rank = min(rows, cols)
    sigmas = spectrum_values(rank, kind)
    left = dct_basis(rows, rank, rng)
    right = dct_basis(cols, rank, rng)
    return np.ascontiguousarray(((left * sigmas) @ right.T).astype(np.float32))


def save_input(directory, rows, cols, kind, seed):
    directory.mkdir(parents=True, exist_ok=True)
    input_file = directory / "A_batch.bin"
    ref_file = directory / "sigma_ref.npy"
    if input_file.exists() and ref_file.exists():
        a = np.fromfile(input_file, np.float32).reshape(rows, cols)
        ref = np.load(ref_file)
        return a, ref
    a = make_matrix(rows, cols, kind, seed)
    # The gate is against the FP64 SVD of the exact FP32 bytes sent to device.
    ref = la.svdvals(a.astype(np.float64), check_finite=False)
    a.tofile(input_file)
    ref.astype(np.float64).tofile(directory / "sigma_ref.bin")
    np.save(ref_file, ref)
    (directory / "shape.txt").write_text(f"{rows} {cols} 1\n")
    return a, ref


def run_one(binary, rows, cols, input_dir, output_dir, mode, repeat, sweeps, tol=None):
    output_dir.mkdir(parents=True, exist_ok=True)
    common = [str(binary), "1", str(rows), str(cols), "1", "40", str(sweeps),
              "--compute-u", "--input-dir", str(input_dir), "--output-dir", str(output_dir),
              "--repeat", str(repeat)]
    if tol is not None:
        common += ["--tol",str(tol)]
    if mode.startswith("qr1_"):
        qr1 = mode.removeprefix("qr1_")
        cmd = common + ["--precision", "mixed-toms25", "--mp-qr1-precision", qr1,
            "--mp-fp16-tol", "0.01", "--mp-fp16-max-sweeps", "40",
            "--mp-stage1-stop", "plateau"]
    else:
        # Keep every nonzero Vt row in the comparison baseline.  The mixed
        # route always enables this policy, and omitting it here makes
        # ill-conditioned spectra look artificially non-orthogonal.
        cmd = common + ["--precision", "fp32", "--qr", "auto",
                        "--preserve-small-vt"]
    with (output_dir / "run.log").open("w", encoding="utf-8") as log:
        log.write("COMMAND " + repr(cmd) + "\n")
        log.flush()
        preflight(log)
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode and not (output_dir / "metrics.json").exists():
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    metrics = json.loads((output_dir / "metrics.json").read_text())
    if proc.returncode:
        metrics['process_returncode'] = proc.returncode
    return metrics


def stage_fields(metrics):
    if metrics.get("precision") == "mixed-toms25":
        return metrics["runs"]
    times = metrics.get("stream_ms", [])
    def at(name, i):
        values = metrics.get(name, [])
        return values[i] if i < len(values) else 0.0
    return [{"stage1_sweeps": 0, "stage2_sweeps": 0,
             "stage3_sweeps": metrics.get("sweeps", 0),
             "stage1_sort_ms": sum(at(key, i) for key in
                 ("qr_row_norm_ms", "qr_sort_ms", "qr_permutation_ms")),
             "stage1_qr1_ms": at("qr_core_ms", i) + at("qr_extract_ms", i),
             "stage1_fp16_ms": 0.0, "stage2_w_ms": 0.0,
             "stage2_qr2_ms": 0.0, "stage2_b_ms": 0.0,
             "stage3_fp32_ms": at("jacobi_ms", i),
             "stage3_finalize_ms": at("recovery_ms", i),
             "total_stream_ms": (times[i] if i < len(times) else 0.0)}
            for i in range(max(1, len(times)))]


def write_report(path, records):
    lines = ["# V_low Mixed Pipeline Comparison", "",
        "Times are warm-run means when repetitions are available (the first run is excluded), in milliseconds. A single nonconverged run has no warm sample and is not a valid speedup measurement. Every mode uses identical FP32 input bytes. Pure FP32 QR preparation appears under sort/QR1 and its Jacobi time under FP32; S1/S2 sweeps are zero. Full cold/warm measurements remain in results.json.", "",
        "| n / spectrum | mode | status | rel_s | recon | orth_u | orth_v | S1/S2/S3 sweeps | sort | QR1 | FP16 | W | QR2 | B | FP32 | finalize | total |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in records:
        a = row.get("accuracy") or {}
        means = row.get("mean_stages") or {}
        fmt = lambda value: "—" if value is None else f"{value:.3g}"
        lines.append("| {n} / {spectrum} | {mode} | {status} | {rel_s} | {recon} | {orth_u} | {orth_v} | {s1}/{s2}/{s3} | {sort} | {qr1} | {fp16} | {w} | {qr2} | {b} | {fp32} | {finalize} | {total} |".format(
            n=row["n"], spectrum=row["spectrum"], mode=row["mode"], status=row["status"],
            rel_s=fmt(a.get("rel_s")), recon=fmt(a.get("recon")), orth_u=fmt(a.get("orth_u")),
            orth_v=fmt(a.get("orth_v")), s1=fmt(row.get("stage1_sweeps")),
            s2=fmt(row.get("stage2_sweeps")), s3=fmt(row.get("stage3_sweeps")),
            sort=fmt(means.get("stage1_sort_ms")), qr1=fmt(means.get("stage1_qr1_ms")),
            fp16=fmt(means.get("stage1_fp16_ms")), w=fmt(means.get("stage2_w_ms")),
            qr2=fmt(means.get("stage2_qr2_ms")), b=fmt(means.get("stage2_b_ms")),
            fp32=fmt(means.get("stage3_fp32_ms")),
            finalize=fmt(means.get("stage3_finalize_ms")), total=fmt(means.get("total_stream_ms"))))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    flat = [{**{k: r.get(k) for k in ("n", "spectrum", "mode", "status",
             "stage1_sweeps", "stage2_sweeps", "stage3_sweeps")},
             **r.get("accuracy", {}), **r.get("mean_stages", {})} for r in records]
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(
            key for row in flat for key in row)))
        writer.writeheader()
        writer.writerows(flat)


def prune_raw_outputs(output_dir):
    """Drop large device payloads after accuracy and phase metrics are saved."""
    for name in ("B_rot.bin", "sigma.bin", "Vt.bin", "Q.bin", "Q_order.bin"):
        (output_dir / name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[1024, 4096, 8192])
    parser.add_argument("--spectra", nargs="+", choices=SPECTRA, default=list(SPECTRA))
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/vlow-campaign")
    parser.add_argument("--binary", type=Path, default=ROOT / "build-vlow/jacobi_svd_main")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--sweeps", type=int, default=200)
    parser.add_argument("--limit", type=float, default=1e-5)
    parser.add_argument("--modes", nargs="+", choices=MODES,default=list(MODES))
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--tol", type=float)
    args = parser.parse_args()
    base = args.output.resolve()
    base.mkdir(parents=True, exist_ok=True)
    check_campaign_identity(base,args.binary.resolve(),args.repeat,args.sweeps,args.tol)
    results_file = base / "results.json"
    results = json.loads(results_file.read_text()) if results_file.exists() else []
    completed = {(r["n"], r["spectrum"], r["mode"]) for r in results}
    for n in args.sizes:
        if n < 1 or n > 8192:
            raise ValueError(f"unsupported n={n}; expected 1..8192")
        for spectrum in args.spectra:
            case_dir = base / f"{spectrum}_{n}"
            input_dir = (args.input_root.resolve() if args.input_root else base) / f"{spectrum}_{n}" / "input"
            a, ref = save_input(input_dir, n, n, spectrum, 0x51A7 + n)
            for mode in args.modes:
                key = (n, spectrum, mode)
                if key in completed:
                    continue
                output_dir = case_dir / mode
                record = {"n": n, "spectrum": spectrum, "mode": mode}
                try:
                    metrics = run_one(args.binary.resolve(), n, n, input_dir,
                                      output_dir, mode, args.repeat, args.sweeps,args.tol)
                    accuracy = verify(a, output_dir, ref, limit=None)
                    stages = stage_fields(metrics)
                    measured = stages[1:] if len(stages) > 1 else stages
                    names = ("stage1_sort_ms", "stage1_qr1_ms", "stage1_fp16_ms",
                             "stage2_w_ms", "stage2_qr2_ms", "stage2_b_ms",
                             "stage3_fp32_ms", "stage3_finalize_ms", "total_stream_ms")
                    passed = all(accuracy.get(k,float('inf')) < args.limit
                                 for k in ("rel_s", "recon", "orth_u", "orth_v"))
                    status = "passed" if passed else "accuracy_failed"
                    if metrics.get('process_returncode') or metrics.get('converged') is False:
                        status = "not_converged"
                    record.update({"status": status,
                        "accuracy": accuracy, "metrics": metrics,
                        "stage1_sweeps": (metrics.get("runs", [{}])[-1].get("stage1_sweeps", 0)
                                          if mode != "pure_fp32" else 0),
                        "stage2_sweeps": 0,
                        "stage3_sweeps": (metrics.get("runs", [{}])[-1].get("stage3_sweeps", 0)
                                          if mode != "pure_fp32" else metrics.get("sweeps", 0)),
                        "timing_runs": len(measured), "warmup_excluded": len(stages) > 1,
                        "mean_stages": {name: float(np.mean([x.get(name, 0.0) for x in measured]))
                                        for name in names}})
                except (AssertionError, subprocess.CalledProcessError, RuntimeError, ValueError, OSError) as error:
                    record.update({"status": "failed", "error": str(error)})
                results.append(record)
                completed.add(key)
                results_file.write_text(json.dumps(results, indent=2))
                write_report(base / "comparison.md", results)
                if (output_dir / "metrics.json").exists() and (output_dir / "accuracy.json").exists():
                    prune_raw_outputs(output_dir)
                print(n, spectrum, mode, record["status"],
                      record.get("accuracy"), flush=True)
    write_report(base / "comparison.md", results)
    selected = [r for r in results if r['n'] in args.sizes and
                r['spectrum'] in args.spectra and r['mode'] in args.modes]
    summary = {status: sum(r['status'] == status for r in selected)
               for status in sorted({r['status'] for r in selected})}
    print(json.dumps({'records': len(selected), 'status': summary}), flush=True)
    return 0 if all(r['status'] == 'passed' for r in selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
