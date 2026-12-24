"""Retain deterministic benchmark inputs to avoid repeating large QR generation."""
import argparse
import gc
import json
from pathlib import Path

import numpy as np

from benchmark_compare import bases, controlled_matrix, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--conditions", type=float, nargs="+", default=[100, 10000])
    parser.add_argument("--kinds", nargs="+", choices=["complex", "real"], default=["complex", "real"])
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.size <= 8192 or min(args.conditions) < 1 or not np.isfinite(args.conditions).all():
        parser.error("invalid size or condition")
    for kind in args.kinds:
        seed = args.seed + args.size + (kind == "complex")
        print(f"GENERATE {kind} bases size={args.size} seed={seed}", flush=True)
        left, right = bases(args.size, seed, complex_input=kind == "complex")
        for condition in args.conditions:
            root = args.output / f"{kind}-{args.size}-cond{condition:g}"
            root.mkdir(parents=True, exist_ok=False)
            a, spectrum, rounding = controlled_matrix(left, right, condition)
            path = root / "A_batch.bin"
            a.tofile(path)
            np.save(root / "spectrum.npy", spectrum)
            metadata = dict(size=args.size, kind=kind, seed=seed, condition=condition,
                            input_sha256=digest(path), rounding_relative=rounding,
                            spectrum_reference="prescribed before float32 rounding",
                            imaginary_fraction=float(np.linalg.norm(a.imag) / np.linalg.norm(a)))
            (root / "input.json").write_text(json.dumps(metadata, indent=2))
            print(json.dumps(metadata), flush=True)
            del a, spectrum
            gc.collect()
        del left, right
        gc.collect()


if __name__ == "__main__":
    main()
