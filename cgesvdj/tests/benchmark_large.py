"""Compare full-output PACO, adaptive-v2 and a candidate on retained square inputs.

Each process performs all repeats. PACO times each solve within one kernel,
whereas cgesvdj records an ACL event interval per solve. Accuracy is checked
on the last output of each process. The report excludes the large matrices.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import tempfile

import numpy as np

from benchmark_compare import accuracy, digest


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def matrix(path, size, dtype):
    if path.stat().st_size != size * size * np.dtype(dtype).itemsize:
        raise ValueError(f"unexpected matrix size: {path}")
    return np.memmap(path, dtype, "r", shape=(size, size))


def check_output(out, a, spectrum, real):
    n = len(a)
    u = matrix(out / ("Q.bin" if real else "U.bin"), n, a.dtype)
    vh = matrix(out / ("Vt.bin" if real else "Vh.bin"), n, a.dtype)
    s = np.fromfile(out / "sigma.bin", np.float32).astype(np.float64)
    if s.shape != (n,):
        raise ValueError("invalid spectrum length")
    quality = accuracy(a, spectrum, u, s, vh, probes=16)
    # Match the full-output acceptance limits in benchmark_compare.measure.
    quality["accuracy_pass"] = (
        quality["finite"] and quality["sorted_nonnegative"]
        and all(quality[k] < 8e-5 for k in (
            "spectrum_relative", "reconstruction_probe", "adjoint_reconstruction_probe",
            "right_triplet_probe", "left_triplet_probe"))
        and all(quality[k] < 5e-4 for k in ("u_isometry_probe", "vh_isometry_probe")))
    return quality


def measure(args, solver, n, condition, case):
    real = solver == "real"
    kind = "real" if real else "complex"
    if condition is None:
        inp = args.gaussian / str(n) / ("real" if real else "input")
    else:
        inp = args.inputs / f"inputs-{n}" / f"{kind}-{n}-cond{condition:g}"
    meta = json.loads((inp / "input.json").read_text())
    path = inp / "A_batch.bin"
    if (meta["size"] != n or meta["kind"] != kind
            or (condition is not None and meta["condition"] != condition)
            or digest(path) != meta["input_sha256"]):
        raise ValueError(f"input metadata or SHA-256 mismatch: {inp}")
    a = matrix(path, n, np.float32 if real else np.complex64)
    spectrum = np.load(inp / "spectrum.npy")
    if spectrum.shape != (n,) or not np.isfinite(spectrum).all() or spectrum[-1] <= 0:
        raise ValueError(f"invalid reference spectrum: {inp}")

    dest = args.output / case / solver
    dest.mkdir(parents=True)
    shutil.copyfile(inp / "input.json", dest / "input.json")
    plan = "adaptive" if real else "adaptive-v2"
    print(f"START {case} {solver}", flush=True)
    with tempfile.TemporaryDirectory(dir=args.output) as tmp:
        out = Path(tmp)
        cmd = [str(getattr(args, solver).resolve()), str(args.device), str(n), str(n),
               str(inp), str(out), "--plan", plan, "--compute-u", "on",
               "--compute-vt" if real else "--compute-vh", "on", "--repeat", str(args.repeat)]
        proc = subprocess.run(cmd, timeout=1800)
        for name in ("metrics.json", "trace.csv", "sweeps.csv"):
            if (out / name).is_file():
                shutil.copyfile(out / name, dest / name)
        proc.check_returncode()
        metrics = json.loads((dest / "metrics.json").read_text())
        runs = metrics["runs"]
        if (metrics["plan"] != plan or not metrics["converged"] or len(runs) != args.repeat
                or not all(r["stage3_converged" if real else "converged"] for r in runs)):
            raise ValueError(f"unexpected plan or failed convergence: {dest}")
        times = metrics["stream_ms"] if real else [r["kernel_ms"] for r in runs]
        if len(times) != args.repeat or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"invalid timings: {dest}")
        quality = check_output(out, a, spectrum, real)
        save_json(dest / "accuracy.json", quality)
    return dict(case=case, size=n, condition=meta["condition"], solver=solver, plan=plan,
                input_sha256=meta["input_sha256"], repeat=args.repeat, median_ms=median(times),
                samples_ms=json.dumps(times), launch_ms_per_solve=metrics["launch_ms"] / args.repeat
                if real else None, **quality)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    solvers = ("real", "v2", "new")
    for solver in solvers:
        p.add_argument(solver, type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[4096, 8192])
    p.add_argument("--conditions", type=float, nargs="+", default=[10000, 100])
    p.add_argument("--solvers", choices=solvers, nargs="+", default=solvers)
    p.add_argument("--gaussian", type=Path, help="append Gaussian cases from DIR/N/{real,input}")
    args = p.parse_args()
    if args.repeat < 1 or any(n < 1 or n > 8192 for n in args.sizes):
        p.error("repeat must be positive and sizes must be in 1..8192")
    hashes = {s: digest(getattr(args, s)) for s in args.solvers}
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "configuration.json", dict(
        device=args.device, repeat=args.repeat, sizes=args.sizes, conditions=args.conditions,
        gaussian=args.gaussian is not None, binary_sha256=hashes, numpy=np.__version__))
    passed = True
    writer = None
    with (args.output / "summary.csv").open("w", newline="") as stream:
        for n in args.sizes:
            for cond in args.conditions + ([None] if args.gaussian else []):
                case = f"{n}-gaussian" if cond is None else f"{n}-cond{cond:g}"
                times = {}
                for solver in solvers:
                    if solver not in args.solvers:
                        continue
                    row = measure(args, solver, n, cond, case)
                    ms = times[solver] = row["median_ms"]
                    row["complex_over_real"] = ms / times["real"] if solver != "real" and "real" in times else None
                    row["v2_over_new"] = times["v2"] / ms if solver == "new" and "v2" in times else None
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                    passed &= row["accuracy_pass"]
                    print(f"{case} {solver} {ms:.3f} ms accuracy={row['accuracy_pass']}", flush=True)
    if not passed:
        raise SystemExit("large-matrix accuracy check failed")


if __name__ == "__main__":
    main()
