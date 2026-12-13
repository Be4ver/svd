#!/usr/bin/env python3
"""Compare V_low and pure-FP32 routes on one tall Gaussian matrix."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import scipy.linalg as la

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from validate_mixed import preflight, verify


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "build-vlow/jacobi_svd_main")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/vlow-tall-case")
    parser.add_argument("--rows", type=int, default=129)
    parser.add_argument("--cols", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument("--limit", type=float, default=1e-5)
    parser.add_argument("--modes",nargs="+",choices=("qr1_fp16","qr1_fp32","pure_fp32"),
                        default=["qr1_fp16","qr1_fp32","pure_fp32"])
    args = parser.parse_args()
    if not (1 <= args.cols <= args.rows <= 8192):
        raise ValueError("expected 1 <= cols <= rows <= 8192")

    input_dir = args.output / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    a = np.random.default_rng(args.seed).standard_normal((args.rows, args.cols), dtype=np.float32)
    ref = la.svdvals(a.astype(np.float64), check_finite=False)
    a.tofile(input_dir / "A_batch.bin")
    ref.astype(np.float64).tofile(input_dir / "sigma_ref.bin")
    np.save(input_dir / "sigma_ref.npy", ref)
    (input_dir / "shape.txt").write_text(f"1 {args.rows} {args.cols}\n", encoding="utf-8")

    results = {}
    binary = args.binary.resolve()
    for mode in args.modes:
        output = args.output / mode
        output.mkdir(parents=True, exist_ok=True)
        command = [str(binary), "1", str(args.rows), str(args.cols), "1", "40", "100",
                   "--compute-u", "--input-dir", str(input_dir.resolve()),
                   "--output-dir", str(output.resolve())]
        if mode == "pure_fp32":
            command += ["--precision", "fp32", "--qr", "auto", "--preserve-small-vt"]
        else:
            command += ["--precision", "mixed-toms25", "--mp-qr1-precision", mode.removeprefix("qr1_"),
                        "--mp-fp16-tol", "0.01", "--mp-fp16-max-sweeps", "40",
                        "--mp-stage1-stop", "plateau"]
        with (output / "run.log").open("w", encoding="utf-8") as log:
            log.write("COMMAND " + repr(command) + "\n")
            log.flush()
            preflight(log)
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
        results[mode] = verify(a, output, ref, limit=None)
        (output / "accuracy.json").write_text(json.dumps(results[mode], indent=2), encoding="utf-8")
        errors = [results[mode][key] for key in ("rel_s", "recon", "orth_u", "orth_v")]
        assert max(errors) < args.limit, f"{mode} failed accuracy gate: {results[mode]}"

    print(json.dumps({"status": "passed", "shape": [args.rows, args.cols],
                      "accuracy": results}, indent=2))


if __name__ == "__main__":
    main()
