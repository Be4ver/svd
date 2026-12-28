"""On-card checks of the numerical input stage inside each SVD launch."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from verify import BINARIES, ROOT, Jobs, check_files, require


def command(op, exe, device, folder, a, values=False, options=()):
    b, m, n = a.shape
    out = folder / "out"
    a.tofile(folder / "A_batch.bin")
    if op.startswith("batched"):
        cmd = [exe, m, n, b, "--device", device, "--input-dir", folder, "--output-dir", out,
               "--values-only" if values else "--compute-u"]
    else:
        flag = "off" if values else "on"
        cmd = [exe, device, m, n, folder, out, "--compute-u", flag,
               "--compute-vh" if op == "cgesvdj" else "--compute-vt", flag]
    return [str(x) for x in cmd + ["--repeat", 2, *options]]


def run(jobs, op, device, a, values=False, options=()):
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        jobs.run(command(op, jobs.exe, device, folder, a, values, options))
        out = folder / "out"
        meta = json.loads((out / "metrics.json").read_text())
        require(meta["converged"] and meta["kernel_launches"] == 1, meta)
        expected = None
        if values:
            expected = np.linalg.svd(a.astype(np.complex128 if np.iscomplexobj(a) else np.float64),
                                     compute_uv=False)
        _, errors = check_files(op, out, a, "random", expected)
        print("PASS", op, a.shape, "values" if values else "full", meta.get("route", ""),
              meta.get("scale_exponent", ""), meta.get("refine_short", ""), max(errors.values()), flush=True)
        return meta


def check(op, args):
    exe = str((args.root / BINARIES[op]).resolve(strict=True))
    complex_input = op in ("cgesvdj", "batchedcgesvdj")
    batched = op.startswith("batched")
    dtype = np.complex64 if complex_input else np.float32
    rng = np.random.default_rng(405)
    shapes = ([(1, 7, 129), (7, 19, 81), (32, 17, 41), (32, 32, 161),
               (32, 32, 240), (32, 32, 321)] if batched else
              [(1, 8192, 1), (7, 5, 1), (31, 13, 1), (24, 32, 1), (513, 9, 1),
               (97, 49, 1), (193, 193, 1), (512, 512, 1)])
    with Jobs(exe) as jobs:
        for m, n, b in shapes:
            a = rng.standard_normal((b, m, n))
            if complex_input:
                a = a + 1j * rng.standard_normal(a.shape)
            powers = np.resize([0, -100, 100, -24, 24], b) if batched else [-100 if m % 2 else 100]
            a = (a * np.exp2(powers)[:, None, None]).astype(dtype)
            if batched:
                a[0] = 0
            run(jobs, op, args.device, a)
            run(jobs, op, args.device, a, True)
        if not batched:
            for power in (-149, -130, 127):
                a = np.zeros((1, 8192, 1), dtype)
                a[0, -1, 0] = (1j if complex_input else -1.) * 2.**power
                run(jobs, op, args.device, a)
        if op == "cgesvdj":
            # Short-only tall QR. Exercise both exits of the device gate,
            # including a sampled pair related only by an imaginary phase.
            a = np.zeros((1, 2048, 64), dtype)
            a[0, np.arange(64), np.arange(64)] = 1.
            a[0, 64::128, 2::4] = np.eye(16)
            for kind in ("orthogonal", "phase", "weak", "zero"):
                x = a.copy()
                if kind == "phase":
                    x[0, :, 6] = 1j*x[0, :, 2]
                elif kind == "weak":
                    x[0, :, 0] *= 2.**-12
                elif kind == "zero":
                    x.fill(0)
                for data in (x, x.conj().transpose(0, 2, 1).copy()):
                    meta = run(jobs, op, args.device, data, True)
                    require(meta["route"] == "rect-qr" and
                            meta["refine_short"] == (kind in ("phase", "weak")), (kind, meta))
            # Manual legacy auto-seed must not run a CPU Gram computation.
            a = np.eye(512, dtype=dtype)[None]
            meta = run(jobs, op, args.device, a, True, ["--plan", "legacy", "--block", 32,
                       "--basis-steps", 1, "--fp16-sweeps", "auto"])
            require(meta["fp16_cap"] == 0 and meta["fp16_reason"] == "nearly-orthogonal", meta)
    if args.invalid:
        for i, (m, n, b) in enumerate(shapes):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                a = np.zeros((b, m, n), dtype)
                part = a.imag if complex_input else a
                part[-1, -1, -1] = [np.nan, np.inf, -np.inf][i % 3]
                cmd = command(op, exe, args.device, folder, a)
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                require(res.returncode == 1 and "nonfinite" in (res.stderr + res.stdout).lower(),
                        (cmd, res.returncode, res.stderr[-1000:]))
                require(not (folder / "out" / "sigma.bin").exists(), "invalid result published")
                print("REJECTED", op, a.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--ops", choices=BINARIES, nargs="+", default=list(BINARIES))
    parser.add_argument("--invalid", action="store_true")
    args = parser.parse_args()
    for op in args.ops:
        check(op, args)
