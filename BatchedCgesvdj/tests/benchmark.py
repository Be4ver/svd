"""Compare one matrix per panel with automatic packing on identical inputs."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def run(args, root, order, width, values_only):
    output = root / "out"
    cmd = [str(args.binary.resolve()), str(order), str(order), str(args.batch),
           "--input-dir", str(root), "--output-dir", str(output),
           "--device", str(args.device), "--warmup", str(args.warmup),
           "--repeat", str(args.repeat), "--panel-width", str(width),
           "--values-only" if values_only else "--compute-u"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, timeout=240)
    result = json.loads((output / "metrics.json").read_text())
    return result, np.fromfile(output / "sigma.bin", np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--orders", type=int, nargs="+", default=[8, 16, 24, 32])
    parser.add_argument("--batch", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--csv", type=Path, default=Path("benchmark.csv"))
    args = parser.parse_args()
    rows = []
    for n in args.orders:
        rng = np.random.default_rng(713 + n)
        size = (args.batch, n, n)
        a = (rng.normal(size=size) + 1j * rng.normal(size=size)).astype(np.complex64)
        with tempfile.TemporaryDirectory(prefix="bcj-bench-") as tmp:
            root = Path(tmp)
            a.tofile(root / "A_batch.bin")
            for values_only in [False, True]:
                single, reference = run(args, root, n, 1, values_only)
                packed, candidate = run(args, root, n, 0, values_only)
                np.testing.assert_allclose(candidate, reference, rtol=2e-5, atol=2e-6)
                t0, t1 = single["median_kernel_ms"], packed["median_kernel_ms"]
                row = dict(order=n, batch=args.batch, mode="values" if values_only else "full",
                           width=packed["panel_width"], single_ms=t0, packed_ms=t1,
                           speedup=t0/t1, matrices_per_s=1000*args.batch/t1,
                           sweeps=packed["max_sweeps_used"], **packed["last_run_aiv_cycles"],
                           single_samples_ms=json.dumps(single["kernel_ms"]),
                           packed_samples_ms=json.dumps(packed["kernel_ms"]))
                rows.append(row)
                print(f"{n:2} {row['mode']:6} width={row['width']:2} "
                      f"{t0:.4f} -> {t1:.4f} ms, {t0/t1:.2f}x", flush=True)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
