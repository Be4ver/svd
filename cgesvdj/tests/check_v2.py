"""Check adaptive-v2 routing and numerical correctness against complex128."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_adaptive import make_input, sample_reference


CASES = [
    (8, 8, "random"), (17, 31, "random"), (32, 32, "condition10000"),
    (31, 32, "rank"), (512, 64, "random"), (63, 257, "random"),
    (167, 167, "random"), (168, 168, "random"), (191, 191, "random"),
    (192, 192, "condition10000"), (193, 193, "rank"),
    (319, 319, "duplicate"), (511, 511, "imaginary"),
    (255, 255, "rank"), (512, 512, "rank"), (513, 513, "rank"),
    (512, 512, "duplicate"), (513, 513, "identity"),
    (192, 384, "condition10000"), (512, 513, "random"),
    (512, 512, "collinear"), (1025, 513, "collinear"),
    (512, 512, "orthogonal"), (512, 512, "hidden"), (512, 512, "graded"),
    (512, 512, "random"), (960, 960, "random"), (961, 961, "random"),
    (1023, 1057, "random"), (1024, 1024, "random"), (1024, 1024, "condition10000"),
    (17, 31, "random", "--compute-u", "off", "--compute-vh", "off"),
    (512, 512, "random", "--fp16-sweeps", "0", "--basis-steps", "2"),
    (17, 31, "random", "--max-sweeps", "0"),
    (2048, 128, "random"), (8192, 64, "random"),
    (256, 4096, "random"), (2049, 127, "condition10000"),
    (4096, 128, "random", "--compute-u", "off", "--compute-vh", "off"),
    (2048, 256, "condition10000"), (2048, 2048, "random"),
    (2048, 64, "rank"), (127, 2049, "rank"), (193, 2049, "rank"),
    (193, 2051, "outside"), (2049, 128, "outside"), (513, 1024, "outside"),
]


def verify(out, a, values_only, limited):
    m, n = a.shape
    k = min(m, n)
    s = np.fromfile(out / "sigma.bin", np.float32).astype(np.float64)
    assert s.size == k and np.isfinite(s).all() and (s >= 0).all() and (np.diff(s) <= 0).all()
    if limited:
        return {}
    x = a.astype(np.complex128)
    norm = np.linalg.norm(x)
    errors = {"spectrum": np.linalg.norm(s - np.linalg.svd(x, compute_uv=False)) / norm}
    assert errors["spectrum"] < 8e-5, errors
    if values_only:
        assert not (out / "U.bin").exists() and not (out / "Vh.bin").exists()
        return errors
    u = np.fromfile(out / "U.bin", np.complex64).reshape(m, k).astype(np.complex128)
    vh = np.fromfile(out / "Vh.bin", np.complex64).reshape(k, n).astype(np.complex128)
    v = vh.conj().T
    errors.update(residual=np.linalg.norm((u * s) @ vh - x) / norm,
                  right_triplet=np.linalg.norm(x @ v - u * s) / norm,
                  left_triplet=np.linalg.norm(x.conj().T @ u - v * s) / norm,
                  u_orthogonality=np.linalg.norm(u.conj().T @ u - np.eye(k), ord=2),
                  vh_orthogonality=np.linalg.norm(vh @ v - np.eye(k), ord=2))
    for key, value in errors.items():
        assert value < (5e-4 if key.endswith("orthogonality") else 8e-5), errors
    return errors


def check(args, m, n, kind, *options):
    a = make_input(m, n, "identity" if kind == "hidden" else kind)
    if kind == "collinear":
        # Purely imaginary correlations and an exact rank-one spectrum.
        a[:] = a[:, :1] * (1j**(np.arange(n) % 4))[None, :]
    if kind == "outside":
        # The prefix used for QR completion is identically zero. The
        # significant directions have support only on the remaining rows.
        k = min(m, n)
        if m > n:
            a[:-k//2] = 0
            a[:, k//2:] = 0
        else:
            a[:, :-k//2] = 0
            a[k//2:] = 0
    if kind == "hidden":
        # The 16 bin centres see orthogonal columns. A complete check must
        # still detect this large imaginary correlation outside the sample.
        a[:, -1] += 0.75j * a[:, 0]
        assert sample_reference(a)[1] == 0
    limited = "--max-sweeps" in options
    values_only = "--compute-u" in options
    repeat = 2 if not limited else 1
    with tempfile.TemporaryDirectory(prefix="cgesvdj-v2-") as tmp:
        root = Path(tmp)
        out = root / "out"
        a.tofile(root / "A_batch.bin")
        cmd = [str(args.executable), str(args.device), str(m), str(n), str(root), str(out),
               "--plan", "adaptive-v2", "--repeat", str(repeat), *options]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        assert proc.returncode == (2 if limited else 0), (cmd, proc.returncode, proc.stdout, proc.stderr)
        meta = json.loads((out / "metrics.json").read_text())
        runs = meta["runs"]
        assert meta["kernel_launches"] == 1, meta
        assert meta["plan"] == "adaptive-v2" and len(runs) == repeat, meta
        assert meta["converged"] == (not limited) and all(r["converged"] == (not limited) for r in runs), meta
        if limited:
            assert meta["sweeps"] == 0, meta
        if not options and m == n and 168 <= n < 512:
            assert meta["route"] == "blocked-basis" and meta["basis_steps"] == 1, meta
        if not options and m == n == 167:
            assert meta["route"] == "column", meta
        if (not options and kind in ("rank", "duplicate", "identity", "outside") and
                (min(m, n) >= 192 or meta["route"] == "rect-qr")):
            # Exercise both sides of the QR completion threshold, including
            # an incomplete final tile and the direct near-orthogonal route.
            weak = meta["completed_weak_columns"]
            if kind in ("rank", "outside"):
                assert 16 <= weak < min(m, n), meta
            else:
                assert weak == int(kind == "duplicate"), meta
            # These cases have either a long weak suffix or at most
            # one missing column on a square matrix.
            assert meta["completion_qr"] == (kind in ("rank", "outside")), meta
        if not options and kind == "collinear":
            assert meta["route"] == "rank-one" and not meta["completion_qr"], meta
            assert meta["completed_weak_columns"] == min(m, n)-1, meta
            assert meta["basis_steps"] == meta["fp16_cap"] == 0, meta
        if not options and (m, n) == (2048, 128):
            assert meta["route"] == "direct-block", meta
        if not options and min(m, n) in (960, 961, 1023):
            assert meta["band_passes"] == (0 if min(m, n) == 960 else 5), meta
        if "--basis-steps" in options:
            assert meta["basis_steps"] == 2 and meta["fp16_cap"] == 0, meta
        errors = verify(out, a, values_only, limited)
        return dict(m=m, n=n, kind=kind, options=" ".join(options), route=meta["route"],
                    reason=meta.get("plan_reason"), fp16_cap=meta.get("fp16_cap"),
                    basis_steps=meta.get("basis_steps"), sweeps=meta["sweeps"],
                    converged=meta["converged"], repeat=repeat,
                    kernel_ms=np.median([r["kernel_ms"] for r in runs]), **errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("v2.csv"))
    parser.add_argument("--cases", type=int, nargs="+", default=range(len(CASES)))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O to enable numerical checks")
    args.executable = args.executable.resolve()
    with args.output.open("w", newline="") as stream:
        for i, index in enumerate(args.cases):
            case = CASES[index]
            print(f"Checking {case}", flush=True)
            row = check(args, *case)
            if i == 0:
                extras = ["spectrum", "residual", "right_triplet", "left_triplet",
                          "u_orthogonality", "vh_orthogonality"]
                writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys([*row, *extras])))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(json.dumps(row), flush=True)
    print(f"PASS {len(args.cases)} adaptive-v2 cases")


if __name__ == "__main__":
    main()
