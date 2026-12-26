"""Compare native complex and real solvers at matched shapes and spectra.

Large cases use the prescribed spectrum as a construction reference and
independent Gaussian probes. They do not run a cubic CPU reference SVD.
"""
import argparse
import csv
import gc
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import time

import numpy as np


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def bases(size, seed, complex_input=False):
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(2):
        x = rng.standard_normal((size, size))
        if complex_input:
            x = x + 1j * rng.standard_normal((size, size))
        result.append(np.linalg.qr(x)[0])
    return tuple(result)


def controlled_matrix(left, right, condition):
    spectrum = np.geomspace(1.0, 1.0 / condition, left.shape[1])
    exact = (left * spectrum) @ right.conj().T
    complex_input = np.iscomplexobj(exact)
    rounded = exact.astype(np.complex64 if complex_input else np.float32)
    promoted = rounded.astype(np.complex128 if complex_input else np.float64)
    rounding = float(np.linalg.norm(promoted - exact) / np.linalg.norm(spectrum))
    return rounded, spectrum, rounding


def accuracy(a, spectrum, u, s, vh, probes=16):
    n = a.shape[0]
    rng = np.random.default_rng(871093)
    x, y = (rng.standard_normal((n, probes)) for _ in range(2))
    norm = np.linalg.norm
    tiny = np.finfo(np.float64).tiny

    def relative(error, target):
        return float(norm(error) / max(norm(target), tiny))

    ax, ahy = a @ x, a.conj().T @ y
    vx = vh @ x
    uy = u.conj().T @ y
    av = a @ (vh.conj().T @ x)
    us = u @ (s[:, None] * x)
    ahu = a.conj().T @ (u @ y)
    vs = vh.conj().T @ (s[:, None] * y)
    return {
        "finite": bool(all(np.isfinite(z).all() for z in (u, s, vh))),
        "sorted_nonnegative": bool((s >= 0).all() and (np.diff(s) <= 0).all()),
        "spectrum_relative": relative(s - spectrum, spectrum),
        "smallest_relative": float(abs(s[-1] / spectrum[-1] - 1)),
        "reconstruction_probe": relative(u @ (s[:, None] * vx) - ax, ax),
        "adjoint_reconstruction_probe": relative(vh.conj().T @ (s[:, None] * uy) - ahy, ahy),
        "u_isometry_probe": relative(u.conj().T @ (u @ x) - x, x),
        "vh_isometry_probe": relative(vh @ (vh.conj().T @ y) - y, y),
        "right_triplet_probe": relative(av - us, ax),
        "left_triplet_probe": relative(ahu - vs, ahy),
    }


def measure(args, solver, case, sample, inp, scratch, record, a, spectrum):
    size = a.shape[0]
    binary = args.complex_binary if solver == "cgesvdj" else args.real_binary
    out = scratch / solver
    command = [str(binary), str(args.device), str(size), str(size), str(inp), str(out),
               "--compute-u", "on", "--repeat", "1"]
    command += ["--compute-vh", "on"] if solver == "cgesvdj" else [
        "--compute-vt", "on", "--plan", "adaptive"]
    if solver == "cgesvdj" and getattr(args, "complex_block", 0):
        command += ["--block", str(args.complex_block)]
    if solver == "cgesvdj" and getattr(args, "basis_steps", None) is not None:
        command += ["--basis-steps", str(args.basis_steps)]
    if solver == "cgesvdj" and getattr(args, "band_passes", 0):
        command += ["--band-passes", str(args.band_passes)]
    if solver == "cgesvdj":
        if getattr(args, "plan", None):
            command += ["--plan", args.plan]
        if getattr(args, "basis_product", None):
            command += ["--basis-product", args.basis_product]
        if getattr(args, "fp16_sweeps", None) is not None:
            command += ["--fp16-sweeps", args.fp16_sweeps]
        if getattr(args, "band_cycle", "off") == "on":
            command += ["--band-cycle", "on"]
        if getattr(args, "coarse_hf32", "off") == "on":
            command += ["--coarse-hf32", "on"]
        if getattr(args, "coarse_sweeps", 0):
            command += ["--coarse-sweeps", str(args.coarse_sweeps),
                        "--coarse-tolerance", str(args.coarse_tolerance)]
        if getattr(args, "local_sweeps", 1) != 1:
            command += ["--local-sweeps", str(args.local_sweeps)]
        for option in ["pipeline", "skip_unchanged", "initial_sweeps", "tolerance"]:
            value = getattr(args, option, None)
            if value is not None:
                command += ["--" + option.replace("_", "-"), str(value)]
    prefix = record / f"{solver}-{sample}"
    print(f"START {case} {solver} sample={sample}", flush=True)
    started = time.monotonic()
    try:
        process = subprocess.run(command, text=True, capture_output=True, timeout=args.timeout)
        elapsed = time.monotonic() - started
        prefix.with_suffix(".stdout.log").write_text(process.stdout)
        prefix.with_suffix(".stderr.log").write_text(process.stderr)
        result = {"case": case, "size": size, "solver": solver, "sample": sample,
                  "process_wall_ms": elapsed * 1000, "exit_code": process.returncode,
                  "command": command}
        if process.returncode not in (0, 2):
            raise RuntimeError(f"exit {process.returncode}, see {prefix}.stderr.log")
        metrics = json.loads((out / "metrics.json").read_text())
        prefix.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
        if (out / "trace.csv").exists():
            prefix.with_suffix(".trace.csv").write_bytes((out / "trace.csv").read_bytes())
        ms = metrics["runs"][0]["kernel_ms"] if solver == "cgesvdj" else metrics["launch_ms"]
        s = np.fromfile(out / "sigma.bin", np.float32).astype(np.float64)
        if solver == "cgesvdj":
            u = np.memmap(out / "U.bin", np.complex64, "r", shape=(size, size))
            vh = np.memmap(out / "Vh.bin", np.complex64, "r", shape=(size, size))
        else:
            u = np.memmap(out / "Q.bin", np.float32, "r", shape=(size, size))
            vh = np.memmap(out / "Vt.bin", np.float32, "r", shape=(size, size))
        quality = accuracy(a, spectrum, u, s, vh, args.probes)
        np.savetxt(prefix.with_suffix(".sigma.csv"), s, delimiter=",", header="sigma", comments="")
        result.update(kernel_ms=float(ms), converged=bool(metrics["converged"]), **quality)
        result["accuracy_pass"] = (quality["finite"] and quality["sorted_nonnegative"]
            and quality["spectrum_relative"] < 8e-5
            and max(quality[key] for key in ["reconstruction_probe", "adjoint_reconstruction_probe",
                    "right_triplet_probe", "left_triplet_probe"]) < 8e-5
            and max(quality["u_isometry_probe"], quality["vh_isometry_probe"]) < 5e-4)
        del u, vh
    except (subprocess.TimeoutExpired, RuntimeError, OSError, ValueError, KeyError) as error:
        result = {"case": case, "size": size, "solver": solver, "sample": sample,
                  "error": str(error), "converged": False, "accuracy_pass": False,
                  "command": command}
    prefix.with_suffix(".result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({key: value for key, value in result.items() if key != "command"}), flush=True)
    gc.collect()
    return result


def summarize(root, rows):
    summaries = []
    for case in dict.fromkeys(row["case"] for row in rows):
        groups = {solver: [r for r in rows if r["case"] == case and r["solver"] == solver
                           and r["sample"] >= 0] for solver in ["cgesvdj", "paco-mixed-only"]}
        if not all(groups.values()):
            continue
        line = {"case": case}
        for solver, group in groups.items():
            line[solver + "_samples"] = len(group)
            line[solver + "_passed"] = all(r["converged"] and r["accuracy_pass"] for r in group)
            values = [r["kernel_ms"] for r in group if "kernel_ms" in r]
            line[solver + "_kernel_ms_median"] = median(values) if len(values) == len(group) else None
            for key in ["spectrum_relative", "smallest_relative", "reconstruction_probe",
                        "u_isometry_probe", "vh_isometry_probe"]:
                values = [r[key] for r in group if key in r]
                line[solver + "_" + key + "_max"] = max(values) if values else None
        complex_ms = line["cgesvdj_kernel_ms_median"]
        real_ms = line["paco-mixed-only_kernel_ms_median"]
        line["complex_over_real_time"] = complex_ms / real_ms if complex_ms and real_ms else None
        line["real_over_complex_time"] = real_ms / complex_ms if complex_ms and real_ms else None
        summaries.append(line)
    (root / "summary.json").write_text(json.dumps(summaries, indent=2))
    if summaries:
        with (root / "comparison.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("complex_binary", type=Path)
    parser.add_argument("real_binary", type=Path)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--complex-block", type=int, choices=[0, 32], default=0)
    parser.add_argument("--plan", choices=["legacy", "adaptive"])
    parser.add_argument("--basis-product", choices=["fp32", "structured-fp32"])
    parser.add_argument("--basis-steps", type=int, choices=range(5))
    parser.add_argument("--fp16-sweeps", choices=["0", "1", "2", "3", "4", "auto"])
    parser.add_argument("--band-passes", type=int, default=0)
    parser.add_argument("--band-cycle", choices=["on", "off"], default="off")
    parser.add_argument("--pipeline", choices=["on", "round", "off"], default="off")
    parser.add_argument("--skip-unchanged", choices=["on", "off"], default="on")
    parser.add_argument("--initial-sweeps", type=int, default=2)
    parser.add_argument("--local-sweeps", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--coarse-sweeps", type=int, choices=range(9), default=0)
    parser.add_argument("--coarse-tolerance", type=float, default=1e-3)
    parser.add_argument("--coarse-hf32", choices=["on", "off"], default="off")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 512, 4096, 8192])
    parser.add_argument("--conditions", type=float, nargs="+", default=[100, 10000])
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--small-samples", type=int, default=3)
    parser.add_argument("--large-samples", type=int, default=1)
    parser.add_argument("--small-warmups", type=int, default=1)
    parser.add_argument("--large-warmups", type=int, default=0)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--output", type=Path, default=Path("comparison"))
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    if (min(args.sizes) < 1 or max(args.sizes) > 8192 or min(args.conditions) < 1
            or not np.isfinite(args.conditions).all()):
        parser.error("sizes must be 1..8192 and conditions at least 1")
    if min(args.small_samples, args.large_samples, args.probes, args.timeout) < 1:
        parser.error("sample counts, probes and timeout must be positive")
    if min(args.small_warmups, args.large_warmups) < 0:
        parser.error("warmup counts must be nonnegative")
    args.complex_binary = args.complex_binary.resolve(strict=True)
    args.real_binary = args.real_binary.resolve(strict=True)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    if (root / "records.jsonl").exists():
        parser.error("use a fresh output directory to preserve earlier records")
    manifest = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest.update(complex_binary_sha256=digest(args.complex_binary),
                    real_binary_sha256=digest(args.real_binary), numpy=np.__version__,
                    timing="ACL stream event, --repeat 1, includes device completion, excludes host IO",
                    input="Native float32 real and complex64 complex matrices, matched shape and prescribed spectrum")
    (root / "configuration.json").write_text(json.dumps(manifest, indent=2))
    rows = []
    with tempfile.TemporaryDirectory(prefix="cgesvdj-comparison-", dir=args.work_dir) as folder:
        scratch = Path(folder)
        real_in, complex_in = scratch / "real-input", scratch / "complex-input"
        real_in.mkdir()
        complex_in.mkdir()
        for size in args.sizes:
            print(f"GENERATE orthogonal bases size={size}", flush=True)
            real_bases = bases(size, args.seed + size)
            complex_bases = bases(size, args.seed + size + 1, complex_input=True)
            for condition in args.conditions:
                case = f"{size}x{size}-cond{condition:g}"
                record = root / case
                record.mkdir()
                real_a, intended, real_rounding = controlled_matrix(*real_bases, condition)
                complex_a, _, complex_rounding = controlled_matrix(*complex_bases, condition)
                matrices = {"paco-mixed-only": real_a, "cgesvdj": complex_a}
                spectra = {solver: np.linalg.svd(a.astype(np.complex128 if np.iscomplexobj(a)
                           else np.float64), compute_uv=False) if size <= 512 else intended
                           for solver, a in matrices.items()}
                real_a.tofile(real_in / "A_batch.bin")
                complex_a.tofile(complex_in / "A_batch.bin")
                (record / "input.json").write_text(json.dumps({
                    "shape": [size, size], "target_condition": condition, "seed": args.seed + size,
                    "spectrum_reference": "NumPy float64 SVD of rounded input" if size <= 512
                    else "prescribed spectrum before float32 rounding",
                    "real_input_rounding_relative": real_rounding,
                    "complex_input_rounding_relative": complex_rounding,
                    "complex_imaginary_frobenius_fraction": float(
                        np.linalg.norm(complex_a.imag) / np.linalg.norm(complex_a)),
                    "real_input_sha256": digest(real_in / "A_batch.bin"),
                    "complex_input_sha256": digest(complex_in / "A_batch.bin"),
                }, indent=2))
                for solver, spectrum in spectra.items():
                    np.savetxt(record / f"{solver}-reference-spectrum.csv", spectrum,
                               header="sigma", comments="")
                samples = args.small_samples if size <= 512 else args.large_samples
                warmups = args.small_warmups if size <= 512 else args.large_warmups
                for sample in range(-warmups, samples):
                    solvers = ["paco-mixed-only", "cgesvdj"]
                    if sample % 2:
                        solvers.reverse()
                    for solver in solvers:
                        inp = complex_in if solver == "cgesvdj" else real_in
                        result = measure(args, solver, case, sample, inp, scratch, record,
                                         matrices[solver], spectra[solver])
                        rows.append(result)
                        with (root / "records.jsonl").open("a") as handle:
                            handle.write(json.dumps(result) + "\n")
                        summarize(root, rows)
                del matrices, spectra, real_a, complex_a, spectrum
                gc.collect()
            del real_bases, complex_bases
            gc.collect()
    measured = [r for r in rows if r["sample"] >= 0]
    if not all(r["converged"] and r["accuracy_pass"] for r in measured):
        raise SystemExit("Some comparison cases failed, inspect records.jsonl")
    print(f"PASS {len(measured)} measured solver calls", flush=True)


if __name__ == "__main__":
    main()
