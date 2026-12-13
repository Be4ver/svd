#!/usr/bin/env python3
"""Exercise the zero-input mixed path on an Ascend device."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from validate_mixed import preflight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, default=ROOT / "build-vlow/jacobi_svd_main")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/vlow-zero-case")
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--cols", type=int, default=64)
    parser.add_argument("--qr1", choices=("fp16", "fp32"), default="fp16")
    args = parser.parse_args()
    if not (1 <= args.cols <= args.rows <= 8192):
        raise ValueError("expected 1 <= cols <= rows <= 8192")

    input_dir = args.output / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    np.zeros((args.rows, args.cols), dtype=np.float32).tofile(input_dir / "A_batch.bin")
    (input_dir / "shape.txt").write_text(f"1 {args.rows} {args.cols}\n", encoding="utf-8")
    args.output.mkdir(parents=True, exist_ok=True)
    command = [str(args.binary.resolve()), "1", str(args.rows), str(args.cols), "1", "40", "40",
               "--compute-u", "--precision", "mixed-toms25", "--mp-qr1-precision", args.qr1,
               "--input-dir", str(input_dir.resolve()), "--output-dir", str(args.output.resolve())]
    with (args.output / "run.log").open("w", encoding="utf-8") as log:
        log.write("COMMAND " + repr(command) + "\n")
        log.flush()
        preflight(log)
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)

    k = args.cols
    sigma = np.fromfile(args.output / "sigma.bin", dtype=np.float32)
    vt = np.fromfile(args.output / "Vt.bin", dtype=np.float32).reshape(k, k)
    u = np.fromfile(args.output / "Q.bin", dtype=np.float32).reshape(args.rows, k)
    b_rot = np.fromfile(args.output / "B_rot.bin", dtype=np.float32).reshape(args.rows, k)
    metrics = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))
    assert np.array_equal(sigma, np.zeros(k, dtype=np.float32)), "zero input must return zero singular values"
    np.testing.assert_array_equal(vt, np.eye(k, dtype=np.float32))
    np.testing.assert_array_equal(u, np.eye(args.rows, k, dtype=np.float32))
    np.testing.assert_array_equal(b_rot, np.zeros_like(b_rot))
    assert metrics.get("zero_input") and metrics.get("device_resident")
    assert metrics["qr1_precision"] == args.qr1
    print(json.dumps({"status": "passed", "shape": [args.rows, args.cols],
                      "qr1_precision": args.qr1, "orth_u": 0.0, "orth_v": 0.0}))


if __name__ == "__main__":
    main()
