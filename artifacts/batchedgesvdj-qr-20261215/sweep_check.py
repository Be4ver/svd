"""Check the sweep budget and partial outputs on the three optimized orders."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
from fp64 import validate


def main():
    root = Path("data/capped")
    root.mkdir(exist_ok=True, parents=True)
    proc = subprocess.Popen(
        ["final/replay"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    records = []
    try:
        for n in (16, 24, 32):
            batch = 641 if n == 16 else 321
            a = np.random.default_rng(9103 + n).standard_normal((batch, n, n)).astype("f")
            a[:40] = np.eye(n)
            a[40:80] = 0
            a[-1] *= 1e-25
            a.tofile(root / "A_batch.bin")
            for tol in (2**-23, 1e-6):
                for cap in (1, 2, 4, 5, 6, 7, 8, 9, 10, 12, 20):
                    print(
                        n,
                        n,
                        batch,
                        "--input-dir",
                        root,
                        "--output-dir",
                        root,
                        "--device",
                        os.getenv("DEV", "1"),
                        "--max-sweeps",
                        cap,
                        "--tol",
                        tol,
                        "--compute-u --sweep-diagnostics --sort --repeat 1",
                        file=proc.stdin,
                        flush=True,
                    )
                    for line in proc.stdout:
                        if line.strip() == "DONE":
                            break
                    else:
                        raise RuntimeError(proc.poll())
                    m = json.loads((root / "metrics.json").read_text())
                    counts = np.fromfile(root / "matrix_sweeps.bin", "i")
                    assert m["schedule"] == "square_aiv" and m["completed_matrices"] == batch
                    assert len(counts) == batch and counts.min() >= 1
                    assert counts.sum() == m["total_sweeps"] and counts.max() == m["sweeps"] <= cap
                    assert m["converged"] == (m["max_remaining_rotations"] == 0)
                    if m["converged"]:
                        assert cap > 1
                        validate(a, root, True)
                    else:
                        assert m["sweeps"] == cap and cap < 20
                    q = np.fromfile(root / "Q.bin", "f").reshape(a.shape).astype("d")
                    b = np.fromfile(root / "B_rot.bin", "f").reshape(a.shape).astype("d")
                    scale = np.linalg.norm(a.astype("d"), axis=(1, 2))
                    error = np.linalg.norm(q @ a - b, axis=(1, 2)) / np.maximum(scale, 1e-100)
                    assert np.isfinite(error).all() and error.max() < 2e-4
                    records.append(
                        dict(
                            n=n,
                            batch=batch,
                            tol=tol,
                            cap=cap,
                            q_a_max=error.max(),
                            **{
                                k: m[k]
                                for k in (
                                    "sweeps",
                                    "total_sweeps",
                                    "converged",
                                    "max_remaining_rotations",
                                )
                            },
                        )
                    )
    finally:
        proc.stdin.close()
        assert proc.wait() == 0
    Path("sweep_check.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Verified {len(records)} capped runs")


if __name__ == "__main__":
    main()
