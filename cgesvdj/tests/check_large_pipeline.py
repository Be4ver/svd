"""Exercise a large direct check with off-sample imaginary pivots."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def check(exe, device, n):
    # The 16 bin centres miss both columns. Blocks 0 and 2 meet in the
    # second XOR matching. Its first pivot uses bit 63 of the cross mask.
    pairs = [(0, 95, 0.75j), (7, 64, -0.4 + 0.125j), (31, 76, -0.2j)]
    sampled = {(2 * j + 1) * n // 32 for j in range(16)}
    s = np.ones(n)
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp), Path(tmp) / "out"
        a = np.memmap(inp / "A_batch.bin", np.complex64, "w+", shape=(n, n))
        np.fill_diagonal(a, 1)
        for i, j, z in pairs:
            assert i not in sampled and j not in sampled
            a[i, j] = z
            s[[i, j]] = np.linalg.svd([[1, complex(a[i, j])], [0, 1]], compute_uv=False)
        a.flush()
        subprocess.run([str(exe.resolve()), str(device), str(n), str(n), str(inp), str(out),
                        "--plan", "adaptive-v2", "--repeat", "3"], timeout=300, check=True)
        meta = json.loads((out / "metrics.json").read_text())
        assert meta["large_pipeline"] and meta["route"] == "direct-check", meta
        assert meta["basis_steps"] == meta["coarse_sweeps"] == 0
        assert all(r["converged"] and r["sweeps"] >= 1 for r in meta["runs"])
        sigma = np.fromfile(out / "sigma.bin", np.float32)
        np.testing.assert_allclose(sigma, np.sort(s)[::-1], rtol=3e-6)
        u = np.memmap(out / "U.bin", np.complex64, "r", shape=(n, n))
        vh = np.memmap(out / "Vh.bin", np.complex64, "r", shape=(n, n))
        indices = [i for pair in pairs for i in pair[:2]]
        # Test all entries in each affected column, including the imaginary signs.
        error = (u * sigma) @ vh[:, indices] - a[:, indices]
        peak = float(np.max(np.abs(error)))
        assert peak < 4e-6, peak
        print(json.dumps(dict(n=n, sweeps=[r["sweeps"] for r in meta["runs"]],
                              peak_column_error=peak)))
        del u, vh, a


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--sizes", nargs="+", type=int, choices=(4096, 8192), default=[4096, 8192])
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O to enable assertions")
    for n in args.sizes:
        check(args.executable, args.device, n)
