"""High-condition spectra, real-only special case, tall tails and seed stress."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from check_device import check, matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--csv", type=Path, default=Path("extended.csv"))
    args = parser.parse_args()
    rows = []
    cases = [(81, 79, "condition1000000", 10), (79, 81, "condition100000000", 10),
             (129, 129, "rank", 11), (129, 129, "duplicate", 12),
             (8191, 3, "random", 13), (3, 8191, "random", 14),
             (1025, 17, "condition10000", 15), (17, 1025, "rank", 16)]
    cases += [(97, 81, "random", seed) for seed in range(5)]
    cases += [(65, 65, "real", 4), (81, 81, "fourier_tail", 0)]
    for m, n, kind, seed in cases:
        a = matrix(m, n, kind, seed)
        if kind == "real":
            a = a.real.astype(np.complex64)
        elif kind == "fourier_tail":
            indices = np.arange(m)
            a = np.exp(2j * np.pi * np.outer(indices, indices) / m) / np.sqrt(m)
            a[:, -1] *= 1e-8
            a = a.astype(np.complex64)
        result = check(args.executable.resolve(), args.device, a, repeat=3)
        rows.append(dict(m=m, n=n, kind=kind, seed=seed, repeat=3, **result))
        print(json.dumps(rows[-1]), flush=True)
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print(f"PASS {len(rows)} extended numerical cases")


if __name__ == "__main__":
    main()
