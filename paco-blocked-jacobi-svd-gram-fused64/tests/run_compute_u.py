#!/usr/bin/env python3
"""Validate the optional device rotation accumulator and unchanged S/Vt path."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from run_npu import log_path, validate, validate_execution


def validate_q(a, output, require_reconstruction=True):
    batch, rows, cols = a.shape
    rank = min(rows, cols)
    q = np.fromfile(output / "Q.bin", np.float32).reshape(batch, rows, rows).astype(np.float64)
    order = np.fromfile(output / "Q_order.bin", np.int32).reshape(batch, rank)
    b = np.fromfile(output / "B_rot.bin", np.float32).reshape(a.shape).astype(np.float64)
    s = np.fromfile(output / "sigma.bin", np.float32).reshape(batch, rank).astype(np.float64)
    vt = np.fromfile(output / "Vt.bin", np.float32).reshape(batch, rank, cols).astype(np.float64)
    assert np.isfinite(q).all(), "nonfinite Q"
    orth, relation, reconstruction = [], [], []
    for ai, bi, qi, oi, si, vi in zip(a.astype(np.float64), b, q, order, s, vt):
        assert np.all((oi >= 0) & (oi < rows)) and len(set(oi)) == rank, "invalid Q permutation"
        orth.append(float(np.max(np.abs(qi @ qi.T - np.eye(rows)))))
        denom = np.linalg.norm(ai) or 1.0
        relation.append(float(np.linalg.norm(bi - qi @ ai) / denom))
        # Use the actual returned accumulator, never recover U from A and Vt.
        u = qi[oi].T
        reconstruction.append(float(np.linalg.norm(ai - (u * si) @ vi) / denom))
    result = {"q_orth": max(orth), "q_a_relative": max(relation),
              "q_svd_reconstruction": max(reconstruction)}
    assert result["q_orth"] < 1e-3, result
    assert result["q_a_relative"] < 1e-3, result
    if require_reconstruction:
        assert result["q_svd_reconstruction"] < 1e-3, result
    return result


def cases(smoke, large=False):
    rng = np.random.default_rng(20261120)
    if large:
        for name, shape, block in (("square_1024_b32", (1, 1024, 1024), 32),
                                   ("square_4096_b64", (1, 4096, 4096), 64),
                                   ("tall_4096_b32", (1, 4096, 17), 32),
                                   ("wide_4096_b32", (1, 17, 4096), 32)):
            yield name, rng.normal(size=shape).astype(np.float32), block, [], 2, 0
        return
    yield "smoke", rng.normal(size=(2, 13, 21)).astype(np.float32), 16, [], 1, 0
    if smoke:
        return
    # The second global sweep exercises the alternating R-slot address in
    # both modes. Q-off has one slot; Q-on owns two slots for deferred Q work.
    yield "fixed_two_sweeps", rng.normal(size=(2, 13, 21)).astype(np.float32), 16, ["--fixed-sweeps"], 1, 0
    # Several jobs per AIV and changing block pairs exercise prefetch, panel
    # lifetime and Q dependencies across round/sweep boundaries together.
    yield "multijob_rounds", np.random.default_rng(20261121).normal(size=(5, 128, 96)).astype(np.float32), 16, [], 2, 4
    for block in (16, 32, 64):
        for name, shape in (("square", (3, 64, 64)), ("wide", (2, 37, 81)),
                            ("tall", (3, 81, 37)), ("many", (44, 7, 9))):
            yield f"{name}_b{block}", rng.normal(size=shape).astype(np.float32), block, [], 1, 0
        for kind in ("zero", "identity", "rank", "repeated", "mixed_scale"):
            a = rng.normal(size=(5, 65, 33)).astype(np.float32)
            if kind == "zero": a[:] = 0
            if kind in ("identity", "repeated"):
                a[:] = np.eye(65, 33, dtype=np.float32) * (3 if kind == "repeated" else 1)
            if kind == "rank": a[:, 16:] = a[:, :1]
            if kind == "mixed_scale":
                a *= np.array([1e-38, 1e-20, 1, 1e20, 1e30], np.float32)[:, None, None]
            yield f"{kind}_b{block}", a, block, [], 1, 0
    for name, shape in (("scalar", (1, 1, 1)), ("row", (3, 1, 129)), ("column", (3, 129, 1))):
        yield name, rng.normal(size=shape).astype(np.float32), 32, [], 1, 0
    for block in (16, 32, 64):
        for name, flags in (("serial", ["--no-overlap"]), ("split", ["--pipeline-jobs", "1"])):
            yield f"{name}_b{block}", rng.normal(size=(5, 65, 97)).astype(np.float32), block, flags, 2, 4
    yield "fixed_zero", np.zeros((3, 65, 33), np.float32), 64, ["--fixed-sweeps"], 3, 2
    yield "large_square", rng.normal(size=(1, 512, 512)).astype(np.float32), 64, [], 2, 0
    yield "large_tall", rng.normal(size=(1, 513, 17)).astype(np.float32), 64, [], 1, 0
    yield "large_wide", rng.normal(size=(1, 17, 513)).astype(np.float32), 64, [], 1, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, default=Path("build-compute-u/jacobi_svd_main"))
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts/compute-u"))
    parser.add_argument("--case", help="run just one named case")
    parser.add_argument("--sweeps", type=int, default=40, help="maximum sweeps passed to the operator")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--smoke", action="store_true")
    sizes.add_argument("--large", action="store_true", help="run only 1024/4096 boundary cases")
    args = parser.parse_args()
    results = []
    for name, a, block, flags, repeat, cores in cases(args.smoke, args.large):
        if args.case and name != args.case:
            continue
        root = args.artifacts / name
        inp = root / "input"
        inp.mkdir(parents=True, exist_ok=True)
        a.tofile(inp / "A_batch.bin")
        batch, rows, cols = a.shape
        sweeps = 2 if name == "fixed_two_sweeps" else args.sweeps
        command = [str(args.exe.resolve()), str(args.device), str(rows), str(cols), str(batch),
                   str(cores), str(sweeps), "--block", str(block), "--repeat", str(repeat),
                   "--input-dir", str(inp.resolve())] + flags
        result = {"case": name, "shape": list(a.shape), "block": block}
        try:
            outputs, execution = {}, {}
            for mode in ("off", "on", "baseline") if args.baseline else ("off", "on"):
                out = root / mode
                cmd = command + ["--output-dir", str(out.resolve())]
                if mode == "on": cmd.append("--compute-u")
                if mode == "baseline": cmd[0] = str(args.baseline.resolve())
                run = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
                log_path(root, f"{mode}.log").write_text(run.stdout + run.stderr)
                assert run.returncode == 0, f"{mode}: {run.stdout} {run.stderr}"
                metrics = validate_execution(out)
                # The existing relative Gram criterion may keep rotating tiny
                # residual rows of an exactly rank-deficient matrix. Preserve
                # and compare its status; all numerical checks still apply.
                if name != "fixed_two_sweeps" and not name.startswith("rank_"):
                    assert metrics["converged"], metrics
                execution[mode] = {key: metrics[key] for key in ("sweeps", "converged")}
                outputs[mode] = out
                if mode == "on":
                    if name != "fixed_two_sweeps":
                        result.update(validate(a, out))
                    result.update(validate_q(a, out, require_reconstruction=name != "fixed_two_sweeps"))
                    assert metrics["compute_u"] is True
                    assert len(metrics["stream_ms"]) == repeat
                    result["on_stream_ms"] = metrics["stream_ms"]
                elif mode == "off":
                    assert not (out / "Q.bin").exists() and not (out / "Q_order.bin").exists()
                    result["off_stream_ms"] = metrics["stream_ms"]
            assert all(m == execution["off"] for m in execution.values()), execution
            result["execution"] = execution
            for filename in ("B_rot.bin", "sigma.bin", "Vt.bin"):
                expected = (outputs["off"] / filename).read_bytes()
                for mode in outputs:
                    assert (outputs[mode] / filename).read_bytes() == expected, f"{mode} changed {filename}"
            # Reusing an output directory with the flag off must not leave a stale Q.
            if name == "smoke":
                run = subprocess.run(command + ["--output-dir", str(outputs["on"].resolve())],
                                     capture_output=True, text=True, timeout=180)
                assert run.returncode == 0, run.stdout + run.stderr
                assert not (outputs["on"] / "Q.bin").exists()
                assert not (outputs["on"] / "Q_order.bin").exists()
            result["pass"] = True
        except (AssertionError, ValueError, OSError, subprocess.TimeoutExpired) as error:
            result.update({"pass": False, "error": str(error)})
        results.append(result)
        print(json.dumps(result), flush=True)
        (args.artifacts / "results.json").write_text(json.dumps(results, indent=2))
        if args.smoke and not result["pass"]: break
    assert results, "no matching cases"
    return int(any(not r["pass"] for r in results))


if __name__ == "__main__":
    raise SystemExit(main())
