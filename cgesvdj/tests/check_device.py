"""NPU regression with independent NumPy complex128 SVD and residuals."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np


def matrix(m, n, kind, seed):
    rng = np.random.default_rng(seed)
    def z(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)
    if kind == "zero":
        return np.zeros((m, n), np.complex64)
    if kind == "identity":
        return np.eye(m, n, dtype=np.complex64) * (0.3 + 0.7j)
    if kind == "imaginary":
        return (1j * rng.normal(size=(m, n))).astype(np.complex64)
    if kind == "rank":
        rank = max(1, min(m, n) // 3)
        return (z((m, rank)) @ z((rank, n))).astype(np.complex64)
    if kind == "duplicate":
        a = z((m, n)).astype(np.complex64)
        if n > 1:
            a[:, -1] = 1j * a[:, 0]
        return a
    if kind.startswith("condition"):
        u = np.linalg.qr(z((m, min(m, n))))[0]
        v = np.linalg.qr(z((n, min(m, n))))[0]
        s = np.geomspace(1, 1 / float(kind[9:]), min(m, n))
        return ((u * s) @ v.conj().T).astype(np.complex64)
    a = z((m, n)).astype(np.complex64)
    if kind == "large":
        a *= np.float32(2.0**100)
    elif kind == "tiny":
        a *= np.float32(2.0**-100)
    elif kind == "subnormal":
        a *= np.float32(2.0**-140)
    return a


def check(executable, device, a, cores=20, refresh=True, repeat=1, options=(), expected=0):
    m, n = a.shape
    with tempfile.TemporaryDirectory(prefix="cgesvdj-check-") as tmp:
        root = Path(tmp)
        inp, out = root / "input", root / "output"
        inp.mkdir()
        a.tofile(inp / "A_batch.bin")
        command = [str(executable), str(device), str(m), str(n), str(inp), str(out),
                   "--cores", str(cores), "--refresh", "on" if refresh else "off",
                   "--repeat", str(repeat), *options]
        process = subprocess.run(command, text=True, capture_output=True, timeout=600)
        if process.returncode != expected:
            raise AssertionError(f"return {process.returncode}, expected {expected}\n{process.stdout}\n{process.stderr}")
        if expected == 1:
            return {"rejected": True}
        metrics = json.loads((out / "metrics.json").read_text())
        s = np.fromfile(out / "sigma.bin", dtype=np.float32).astype(np.float64)
        k = min(m, n)
        assert s.size == k and np.isfinite(s).all() and (s >= 0).all()
        assert (s[:-1] >= s[1:]).all()
        assert metrics["kernel_launches"] == 1 and len(metrics["runs"]) == repeat
        if expected == 2:
            assert not metrics["converged"]
            return metrics
        assert metrics["converged"]
        u = np.fromfile(out / "U.bin", np.complex64).reshape(m, k).astype(np.complex128)
        vh = np.fromfile(out / "Vh.bin", np.complex64).reshape(k, n).astype(np.complex128)
        a64 = a.astype(np.complex128)
        norm = np.linalg.norm(a64)
        tiny = np.finfo(np.float64).tiny
        residual = float(np.linalg.norm((u * s) @ vh - a64) / max(norm, tiny))
        ou = float(np.linalg.norm(u.conj().T @ u - np.eye(k), ord=2))
        ov = float(np.linalg.norm(vh @ vh.conj().T - np.eye(k), ord=2))
        golden = np.linalg.svd(a64, compute_uv=False)
        spectrum = float(np.linalg.norm(s - golden) / max(np.linalg.norm(golden), tiny))
        triplet = float(np.linalg.norm(a64 @ vh.conj().T - u * s) / max(norm, tiny))
        adjoint = float(np.linalg.norm(a64.conj().T @ u - vh.conj().T * s) / max(norm, tiny))
        # FP32 singular values can quantize strongly in the subnormal range.
        bound = 2e-3 if np.max(np.abs(a64)) < 1e-38 else 8e-5
        assert residual < bound, ("reconstruction", residual)
        assert spectrum < bound, ("spectrum", spectrum)
        assert ou < 5e-4 and ov < 5e-4, ("orthogonality", ou, ov)
        assert triplet < bound and adjoint < bound, ("triplets", triplet, adjoint)
        seed = {}
        if "--fp16-sweeps" in options:
            seed = {key: metrics[key] for key in ("fp16_cap", "fp16_reason", "fp16_score", "runs")}
        if "--plan" in options or "--basis-product" in options:
            seed.update({key: metrics[key] for key in (
                "plan", "adaptive_active", "plan_reason", "sample_small", "sample_max_cos",
                "fp16_cap", "fp16_score", "basis_steps", "basis_product", "structured_gram_steps", "runs")})
        return dict(residual=residual, spectrum=spectrum, u_orthogonality=ou,
                    vh_orthogonality=ov, right_triplet=triplet, left_triplet=adjoint,
                    kernel_ms=metrics["runs"][-1]["kernel_ms"], sweeps=metrics["sweeps"],
                    completed=metrics["completed_weak_columns"], **seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--suite", choices=["smoke", "full", "large"], default="full")
    parser.add_argument("--csv", type=Path, default=Path("device.csv"))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("shard must satisfy 0 <= shard < shards")
    shapes = [(1, 1), (7, 1), (1, 7), (5, 7), (7, 5), (16, 16), (33, 31), (65, 33)]
    kinds = ["random"]
    if args.suite == "full":
        shapes += [(31, 33), (64, 64), (81, 79), (129, 65), (65, 129), (256, 128), (257, 129)]
        kinds += ["zero", "identity", "imaginary", "rank", "duplicate", "condition10000", "large", "tiny", "subnormal"]
    if args.suite == "large":
        shapes = [(1024, 320), (320, 1024), (512, 512), (8192, 3), (3, 8192)]
    rows = []
    case_index = -1
    for m, n in shapes:
        for kind in kinds:
            case_index += 1
            if case_index % args.shards != args.shard:
                continue
            a = matrix(m, n, kind, 1000 + m * 31 + n)
            begin = time.monotonic()
            result = check(args.executable.resolve(), args.device, a)
            row = dict(m=m, n=n, kind=kind, cores=20, refresh=True, repeat=1,
                       **result, wall_seconds=time.monotonic() - begin)
            rows.append(row)
            print(json.dumps(row), flush=True)
            with args.csv.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    if args.suite == "full" and args.shard == 0:
        for cores in [1, 2, 7, 20]:
            for refresh in [False, True]:
                a = matrix(83, 41, "random", 900)
                result = check(args.executable.resolve(), args.device, a, cores=cores,
                               refresh=refresh, repeat=4)
                row = dict(m=83, n=41, kind="topology", cores=cores, refresh=refresh, repeat=4,
                           **result, wall_seconds=0)
                rows.append(row)
                print(json.dumps(row), flush=True)
        a = matrix(17, 13, "random", 22)
        check(args.executable.resolve(), args.device, a, options=["--max-sweeps", "0"], expected=2)
        for value in [np.nan, np.inf, -np.inf]:
            a[0, 0] = value
            check(args.executable.resolve(), args.device, a, expected=1)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"PASS {len(rows)} numerical cases", flush=True)


if __name__ == "__main__":
    main()
