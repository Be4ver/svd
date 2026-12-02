#!/usr/bin/env python3
"""Full-matrix FP64 orthogonality/reconstruction checks for a saved run."""

import argparse
import json
from pathlib import Path
import time

import numpy as np


def max_abs(array):
    return float(np.max(np.abs(array))) if array.size else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference-sigma", type=Path, required=True)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    metrics = json.loads((args.output / "metrics.json").read_text(encoding="utf-8"))
    m, n = metrics["rows"], metrics["cols"]
    rank = min(m, n)
    a32 = np.fromfile(args.input, np.float32).reshape(m, n)
    b32 = np.fromfile(args.output / "B_rot.bin", np.float32).reshape(m, n)
    sigma = np.fromfile(args.output / "sigma.bin", np.float32).astype(np.float64)
    vt = np.fromfile(args.output / "Vt.bin", np.float32).reshape(rank, n).astype(np.float64)
    reference = np.load(args.reference_sigma).astype(np.float64)
    if reference.shape != (rank,):
        raise ValueError(f"reference sigma shape {reference.shape}, expected {(rank,)}")
    scale = float(np.max(np.abs(a32))) or 1.0
    a = a32.astype(np.float64) / scale
    b = b32.astype(np.float64) / scale
    s = sigma / scale
    err = {
        "converged": bool(metrics["converged"]),
        "sweeps": int(metrics["sweeps"]),
        "sigma_relative_max": float(np.max(np.abs(sigma - reference)) / max(reference[0], np.finfo(float).tiny)),
        "energy_relative": float(abs(np.linalg.norm(a) - np.linalg.norm(b)) / np.linalg.norm(a)),
    }

    gram = b @ b.T
    diagonal = np.diag(gram).copy()
    gram[np.diag_indices_from(gram)] = 0
    err["b_row_orthogonality_max_relative"] = max_abs(gram) / max(float(diagonal.max()), np.finfo(float).tiny)
    # Report the original scalar stopping test independently of the device's
    # FP32 active flag; a converged device status alone is not an FP64 proof.
    eps = float(np.finfo(np.float32).eps)
    max_correlation, above_threshold = 0.0, 0
    for start in range(0, m, 256):
        dots = np.abs(gram[start:start + 256])
        norm_product = np.sqrt(diagonal[start:start + 256, None] * diagonal[None, :])
        above_threshold += int(np.count_nonzero(dots > eps * norm_product + 1e-30))
        np.divide(dots, norm_product, out=dots, where=norm_product > 0)
        max_correlation = max(max_correlation, max_abs(dots))
    err["fp64_max_row_correlation"] = max_correlation
    err["fp64_pairs_above_original_threshold"] = above_threshold // 2
    err["original_tolerance"] = eps
    err["stopping_check_note"] = "FP64 posterior diagnostic on returned FP32 B; device uses FP32 Gram decisions"
    del gram, diagonal

    vgram = vt @ vt.T
    vgram.flat[::rank + 1] -= 1.0
    err["vt_orthogonality_max_abs"] = max_abs(vgram)
    del vgram

    q_path = args.output / "Q.bin"
    if q_path.exists():
        q = np.fromfile(q_path, np.float32).reshape(m, m).astype(np.float64)
        order = np.fromfile(args.output / "Q_order.bin", np.int32)
        if order.shape != (rank,) or len(np.unique(order)) != rank:
            raise AssertionError("invalid Q order array")
        qgram = q @ q.T
        qgram.flat[::m + 1] -= 1.0
        err["q_orthogonality_max_abs"] = max_abs(qgram)
        del qgram
        b_from_q = q @ a
        err["b_equals_q_a_relative"] = float(np.linalg.norm(b_from_q - b) / np.linalg.norm(a))
        u = q[order, :].T
        reconstructed = (u * s[None, :]) @ vt
        err["svd_reconstruction_relative"] = float(np.linalg.norm(reconstructed - a) / np.linalg.norm(a))
        del q, b_from_q, u, reconstructed
    else:
        projected = (a @ vt.T) @ vt
        err["svd_reconstruction_relative"] = float(np.linalg.norm(projected - a) / np.linalg.norm(a))
        del projected

    err["all_finite"] = bool(all(np.isfinite(value) for value in err.values()
                                 if isinstance(value, float)))
    err["reference_sigma_path"] = str(args.reference_sigma)
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(err, indent=2), encoding="utf-8")
    print(json.dumps(err, indent=2))
    if not err["converged"] or not err["all_finite"] or err["sigma_relative_max"] >= 5e-5:
        raise AssertionError(f"accuracy/convergence gate failed: {err}")
    if err["b_row_orthogonality_max_relative"] >= 1e-4 or err["vt_orthogonality_max_abs"] >= 1e-4:
        raise AssertionError(f"full orthogonality gate failed: {err}")
    if err.get("q_orthogonality_max_abs", 0.0) >= 1e-4 or \
            err.get("b_equals_q_a_relative", 0.0) >= 1e-4 or \
            err["svd_reconstruction_relative"] >= 1e-4:
        raise AssertionError(f"full reconstruction gate failed: {err}")


if __name__ == "__main__":
    main()
