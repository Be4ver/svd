"""Validate batched complex64 device results against the actual input in complex128."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


# (m, n, batch). Mix easy and hard matrices within a worker's strided batch.
QUICK = [(1, 1, 1), (3, 5, 11), (6, 4, 2), (32, 32, 41)]
EXTRA = [(1, 32, 13), (32, 1, 13), (2, 2, 9), (8, 8, 1281),
         (9, 8, 39), (16, 16, 40), (17, 23, 81), (24, 24, 17),
         (31, 32, 19), (32, 31, 321), (32, 32, 2049),
         (16, 16, 640), (24, 24, 320), (32, 32, 161), (32, 32, 240),
         (32, 32, 241), (32, 32, 321), (32, 32, 640)]


def generate(m, n, batch):
    rng = np.random.default_rng(10000 * m + 100 * n + batch)

    def z(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    a = z(batch, m, n).astype(np.complex64)
    if batch < 9:
        return a
    k = min(m, n)
    a[1] = 0
    a[2] = 1j * a[2].imag
    a[3] = (3 + 4j) * np.eye(m, n)[::-1]
    if k > 1:
        if m <= n:
            a[4, -1] = 1j * a[4, 0]
            a[5, ::2] = 0
        else:
            a[4, :, -1] = 1j * a[4, :, 0]
            a[5, :, ::2] = 0
    u = np.linalg.qr(z(m, k))[0]
    v = np.linalg.qr(z(n, k))[0]
    a[6] = (u * np.geomspace(1, 1e-5, k)) @ v.conj().T
    a[7] *= np.float32(2.0**100)
    a[8] *= np.float32(2.0**-100)
    if batch >= 11 and k >= 3:
        # Two correlated tiny directions next to a unit row. A small
        # reconstruction residual alone cannot detect loss of orthogonality.
        tiny = 2.0**-60
        a[9] = 0
        a[9, :3, :3] = [[1, 0, 0], [0, tiny, 0], [0, 1j*tiny, tiny]]
        a[10] = 1 + 1j
    if batch > 40:
        a[40::40] = 0
    return a


def execute(args, root, shape, flags, reject=False):
    m, n, batch = shape
    cmd = [str(args.binary), str(m), str(n), str(batch), "--device", str(args.device),
           "--repeat", "1", "--input-dir", str(root), "--output-dir", str(root / "out"),
           *flags]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    # A crash (negative code) must never count as an expected rejection.
    if proc.returncode < 0 or (proc.returncode > 0) != reject:
        raise RuntimeError(f"{cmd} returned {proc.returncode}\n{proc.stdout}\n{proc.stderr}")


def load(path, shape, real=False):
    dtype = np.float32 if real else np.complex64
    if path.stat().st_size != np.prod(shape) * np.dtype(dtype).itemsize:
        raise AssertionError(f"Wrong byte count for {path.name}, expected {shape} {dtype}")
    data = np.fromfile(path, dtype).reshape(shape)
    if not np.isfinite(data).all():
        raise AssertionError(f"Nonfinite {path.name}")
    return data.astype(np.float64 if real else np.complex128)


def norm(x):
    return np.linalg.norm(x, axis=(-2, -1))


def adjoint(x):
    return x.conj().swapaxes(-2, -1)


def check(args, shape, modes):
    m, n, batch = shape
    k = min(m, n)
    a = generate(*shape).astype(np.complex128)
    ref = np.linalg.svd(a, compute_uv=False)
    scale = norm(a)
    zero = scale == 0
    scale[zero] = 1.0
    full_s = None
    row = dict(m=m, n=n, batch=batch, modes=len(modes))

    def record(key, errors, limit=8e-5):
        i = int(np.argmax(errors))
        if not errors[i] < limit:
            raise AssertionError(f"{shape} {mode} matrix {i} {key}={errors[i]} >= {limit}")
        row[key] = max(row.get(key, 0.0), float(errors[i]))

    for mode in modes:
        with tempfile.TemporaryDirectory(prefix="batched-cgesvdj-") as tmp:
            root = Path(tmp)
            a.astype(np.complex64).tofile(root / "A_batch.bin")
            execute(args, root, shape, [mode] if mode else [])
            out = root / "out"
            metrics = json.loads((out / "metrics.json").read_text())
            if not metrics["converged"] or metrics["batch"] != batch:
                raise AssertionError("invalid completion metadata")
            if shape == (32, 32, 2049) and metrics["chunks"] < 2:
                raise AssertionError("large test did not cross a transfer chunk")
            if m == n == 32 and mode == "--compute-u":
                if batch in (161, 240) and metrics["panel_width"] != (batch + 39) // 40:
                    raise AssertionError("expected the compact single-wave schedule")
                if batch == 321 and (metrics["chunks"] != 2 or metrics["tail_width"] != 1):
                    raise AssertionError("expected two full waves and a single-matrix tail")
            s = load(out / "sigma.bin", (batch, k), real=True)
            if (s < 0).any() or (np.diff(s, axis=1) > 0).any():
                raise AssertionError(f"{shape} {mode} invalid sign or order")
            if s[zero].any():
                raise AssertionError(f"{shape} {mode} nonzero spectrum of a zero matrix")
            record("spectrum", np.linalg.norm(s - ref, axis=1) / scale)
            full = mode in ("--compute-u", "--compute-q")
            if full:
                full_s = s
            elif full_s is not None:
                record("mode_difference", np.linalg.norm(s - full_s, axis=1) / scale)
            if not full and (out / "U.bin").exists():
                raise AssertionError(f"Unexpected U.bin in mode {mode!r}")
            if mode == "--values-only":
                if (out / "Vh.bin").exists():
                    raise AssertionError("Unexpected Vh.bin in values-only mode")
                continue
            vh = load(out / "Vh.bin", (batch, k, n))
            v = adjoint(vh)
            record("vh_orthogonality", norm(vh @ v - np.eye(k)), 5e-4)
            # Verify the right factor even when the left factor is omitted.
            record("right_eigen", norm(adjoint(a) @ (a @ v) - v * s[:, None, :]**2) / scale**2)
            if full:
                u = load(out / "U.bin", (batch, m, k))
                record("u_orthogonality", norm(adjoint(u) @ u - np.eye(k)), 5e-4)
                record("reconstruction", norm((u * s[:, None, :]) @ vh - a) / scale)
    return row


def check_invalid(args):
    with tempfile.TemporaryDirectory(prefix="batched-cgesvdj-invalid-") as tmp:
        root = Path(tmp)
        path = root / "A_batch.bin"
        shape = (1, 1, 1)
        for data in [[], [1, 2], [complex(1, np.nan)], [np.inf]]:
            np.asarray(data, np.complex64).tofile(path)
            execute(args, root, shape, [], reject=True)
        np.ones(1, np.complex64).tofile(path)
        for alias in ("--compute-u", "--compute-q"):
            execute(args, root, shape, [alias, "--values-only"], reject=True)
        for bad in [(0, 1, 1), (1, 1, 0), (33, 1, 1), (1, 33, 1)]:
            np.ones(np.prod(bad), np.complex64).tofile(path)
            execute(args, root, bad, [], reject=True)


def check_reuse(args):
    with tempfile.TemporaryDirectory(prefix="bcj-reuse-") as tmp:
        root = Path(tmp)
        out = root / "out"
        shape = (3, 3, 1)
        a = np.diag([1j, 0, 3+4j]).astype(np.complex64)
        a.tofile(root / "A_batch.bin")
        execute(args, root, shape, ["--compute-u", "--no-sort", "--repeat", "3"])
        s = load(out / "sigma.bin", (3,), real=True)
        np.testing.assert_allclose(s, [1, 0, 5])
        u, vh = [load(out / name, (3, 3)) for name in ("U.bin", "Vh.bin")]
        np.testing.assert_allclose((u*s) @ vh, a, atol=1e-6)
        np.testing.assert_allclose(vh @ adjoint(vh), np.eye(3), atol=1e-6)
        old = {f.name: f.read_bytes() for f in out.iterdir()}
        generate(*shape).tofile(root / "A_batch.bin")
        execute(args, root, shape, ["--max-sweeps", "1"], reject=True)
        if old != {f.name: f.read_bytes() for f in out.iterdir()}:
            raise AssertionError("failed solve modified previous output")
        execute(args, root, shape, ["--values-only"])
        if (out / "Vh.bin").exists() or (out / "U.bin").exists():
            raise AssertionError("values-only left stale vectors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--csv", type=Path, help="Per-shape worst errors over matrices and modes")
    args = parser.parse_args()
    args.binary = args.binary.resolve()
    rows = []
    for shape in QUICK if args.quick else QUICK + EXTRA:
        modes = ["--compute-q" if shape == (6, 4, 2) else "--compute-u"]
        if shape in [(3, 5, 11), (32, 31, 321), (32, 32, 41), (32, 32, 161), (32, 32, 640)]:
            modes += ["", "--values-only"]
        row = check(args, shape, modes)
        print(json.dumps(row), flush=True)
        rows.append(row)
    check_invalid(args)
    if not args.quick:
        check_reuse(args)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for r in rows for key in r)))
            writer.writeheader()
            writer.writerows(rows)
    print(f"PASS {len(rows)} shapes, {sum(r['batch'] for r in rows)} matrices and invalid inputs")


if __name__ == "__main__":
    main()
