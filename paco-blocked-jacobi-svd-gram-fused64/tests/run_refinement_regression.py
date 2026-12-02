#!/usr/bin/env python3
"""Production regression for sparse Gram refinement, padding and Q lifetime."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from run_compute_u import validate_q
from run_npu import validate, validate_execution
from verify_shape_support import sha256


def cases():
    rng = np.random.default_rng(20261129)
    for name, shape in (("square_1024", (1, 1024, 1024)),
                        ("square_2048", (1, 2048, 2048)),
                        ("tail_1025x1031", (1, 1025, 1031)),
                        ("batch2_257x1057", (2, 257, 1057))):
        yield name, rng.normal(size=shape).astype(np.float32)
    yield "zero_tail", np.zeros((2, 129, 1057), np.float32)
    rank = rng.normal(size=(2, 129, 1057)).astype(np.float32)
    rank[:, 64:] = rank[:, :1]
    yield "rank_tail", rank
    scaled = rng.normal(size=(3, 129, 1057)).astype(np.float32)
    scaled *= np.array([1e-30, 1, 1e30], np.float32)[:, None, None]
    yield "mixed_scale_tail", scaled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--block", type=int, choices=[16,32,64], default=64)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    results = []
    for name, a in cases():
        root = args.artifacts / name
        inp = root / "input"
        inp.mkdir(parents=True, exist_ok=True)
        a.tofile(inp / "A_batch.bin")
        runs, base_hashes = [], None
        for q_on in (False, True):
            first_hashes = None
            for repeat in range(2):
                output = root / f"q{int(q_on)}_repeat{repeat}"
                command = [str(args.exe.resolve()), str(args.device), str(a.shape[1]), str(a.shape[2]),
                           str(a.shape[0]), "0", "200", "--block", str(args.block), "--gram-partials",
                           "--qr", "off", "--tol", "1.1920928955078125e-7", "--input-dir",
                           str(inp.resolve()), "--output-dir", str(output.resolve())]
                if q_on:
                    command.append("--compute-u")
                run = subprocess.run(command, capture_output=True, text=True, timeout=600)
                (root / f"q{int(q_on)}_repeat{repeat}.log").write_text(run.stdout + run.stderr)
                assert run.returncode == 0, run.stdout + run.stderr
                metrics = validate_execution(output)
                assert metrics["converged"], metrics
                hashes = {f: sha256(output / f) for f in ("B_rot.bin", "sigma.bin", "Vt.bin")}
                if q_on:
                    assert all(hashes[f] == base_hashes[f] for f in hashes), "Q toggle changed B/sigma/Vt"
                    hashes.update({f: sha256(output / f) for f in ("Q.bin", "Q_order.bin")})
                else:
                    base_hashes = hashes.copy()
                if first_hashes is not None:
                    assert first_hashes == hashes, "repeat output changed"
                first_hashes = hashes
                numerical = validate(a, output) if repeat == 0 and not q_on else None
                q_error = validate_q(a, output) if repeat == 0 and q_on else None
                runs.append(dict(command=command, sweeps=metrics["sweeps"], converged=True,
                                 kernel_event_ms=metrics["stream_ms"], numerical=numerical,
                                 q_validation=q_error, output_sha256=hashes,
                                 gram_threshold_refinement=metrics["gram_threshold_refinement"]))
        results.append(dict(case=name, shape=list(a.shape), block=args.block, runs=runs,
                            input_sha256=sha256(inp / "A_batch.bin"), repeat_identical=True,
                            q_toggle_b_sigma_vt_identical=True))
        (args.artifacts / "results.json").write_text(json.dumps(dict(
            executable_sha256=sha256(args.exe), device=args.device, cases=results), indent=2) + "\n")
        print(json.dumps(dict(case=name, passed=True, sweeps=[r["sweeps"] for r in runs])), flush=True)


if __name__ == "__main__":
    main()
