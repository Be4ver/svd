"""Compare complex64 and FP32 ACL kernel medians on matched Gaussian batches."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile

import numpy as np


MODES = {"full": ["--compute-u"], "default": [], "values": ["--values-only"]}


def parse_case(value):
    try:
        m, n, batch = map(int, value.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError("expected MxNxBATCH, e.g. 17x23x81") from None
    if not (1 <= m <= 32 and 1 <= n <= 32 and batch > 0):
        raise argparse.ArgumentTypeError("expected M,N in 1..32 and positive batch")
    return m, n, batch


def measure(args, root, shape, mode, name, binary):
    real = name == "real"
    output = root / mode / name
    data = root / ("real" if real else "complex")
    cmd = [str(binary.resolve()), *map(str, shape), "--device", str(args.device),
           "--input-dir", str(data), "--output-dir", str(output), *MODES[mode]]
    if args.tol is not None:
        cmd += ["--tol", str(args.tol)]
    # The real executable records every launch and has no --warmup option.
    if real:
        cmd += ["--repeat", str(args.warmup + args.repeat)]
    else:
        cmd += ["--warmup", str(args.warmup), "--repeat", str(args.repeat)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=240)
    metrics = json.loads((output / "metrics.json").read_text())
    keys = ("rows", "cols", "batch") if real else ("m", "n", "batch")
    if (tuple(metrics[k] for k in keys) != shape or not metrics["converged"]
            or metrics["compute_q" if real else "compute_u"] != (mode == "full")
            or metrics["values_only"] != (mode == "values")):
        raise RuntimeError(f"{name} {shape} {mode}: invalid completion metadata")
    samples = metrics["stream_ms"][args.warmup:] if real else metrics["kernel_ms"]
    if len(samples) != args.repeat or not all(np.isfinite(t) and t > 0 for t in samples):
        raise RuntimeError(f"{name} {shape} {mode}: invalid kernel samples {samples}")
    result = dict(ms=median(samples), samples_ms=json.dumps(samples))
    if real:
        result.update(sweeps=metrics["sweeps"], schedule=metrics["schedule"],
                      resident_tail_width=metrics["l2_plan"]["resident_tail_width"])
    else:
        result.update(sweeps=metrics["max_sweeps_used"], width=metrics["panel_width"],
                      chunks=metrics["chunks"], tol=metrics["tol"],
                      **metrics["last_run_aiv_cycles"])
    return {f"{name}_{key}": value for key, value in result.items()}


def compare(args, shape):
    m, n, batch = shape
    seed = 713 + n  # Reuse benchmark.py's square inputs.
    rng = np.random.default_rng(seed)
    size = (batch, m, n)
    with tempfile.TemporaryDirectory(prefix="bcj-paired-") as tmp:
        root = Path(tmp)
        (root / "real").mkdir()
        (root / "complex").mkdir()
        a = (rng.normal(size=size) + 1j * rng.normal(size=size)).astype(np.complex64)
        a.real.tofile(root / "real" / "A_batch.bin")
        a.tofile(root / "complex" / "A_batch.bin")
        for mode in args.modes:
            row = dict(m=m, n=n, batch=batch, mode=mode, seed=seed, device=args.device,
                       warmup=args.warmup, repeat=args.repeat,
                       real_tol=args.tol if args.tol is not None else np.finfo(np.float32).eps)
            row.update(measure(args, root, shape, mode, "real", args.real))
            row.update(measure(args, root, shape, mode, "complex", args.binary))
            ratio = row["complex_ms"] / row["real_ms"]
            row.update(ratio=ratio, passed=ratio <= 3.0)
            if args.baseline:
                row.update(measure(args, root, shape, mode, "baseline", args.baseline))
                row["speedup"] = row["baseline_ms"] / row["complex_ms"]
            yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True, help="batched_cgesvdj_main")
    parser.add_argument("--real", type=Path, required=True, help="batched_gesvdj_main")
    parser.add_argument("--baseline", type=Path, help="previous batched_cgesvdj_main")
    parser.add_argument("--cases", type=parse_case, nargs="+", metavar="MxNxBATCH",
                        default=[(n, n, 640) for n in (8, 16, 24, 32)])
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--tol", type=float, help="override both binaries' default tolerances")
    parser.add_argument("--csv", type=Path, default=Path("comparison.csv"))
    parser.add_argument("--check", action="store_true", help="fail if any median ratio exceeds 3")
    args = parser.parse_args()
    if args.warmup < 0 or args.repeat < 1 or args.warmup + args.repeat > 100:
        parser.error("require warmup >= 0, repeat >= 1 and warmup + repeat <= 100")
    passed = total = 0
    worst = 0.0
    with args.csv.open("w", newline="") as f:
        for shape in args.cases:
            for row in compare(args, shape):
                if total == 0:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                total += 1
                passed += row["passed"]
                worst = max(worst, row["ratio"])
                print(f"{shape} {row['mode']:7} complex {row['complex_ms']:.5f} ms / "
                      f"real {row['real_ms']:.5f} ms = {row['ratio']:.3f}x "
                      f"{'PASS' if row['passed'] else 'FAIL'}", flush=True)
    print(f"{passed}/{total} within 3x, maximum {worst:.4f}x")
    return int(args.check and passed != total)


if __name__ == "__main__":
    raise SystemExit(main())
