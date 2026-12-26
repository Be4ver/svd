"""Check complex FP16 preprocessing, independent FP32 convergence and CLI limits."""
import argparse
import json
from pathlib import Path

import numpy as np

from check_device import check, matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    exe = args.executable.resolve()
    base = ["--block", "32", "--pipeline", "on", "--initial-sweeps", "0",
            "--basis-steps", "2", "--plan", "legacy", "--fp16-sweeps"]
    rows = []
    # Dense fixed cases stay active through the cap. Zero stops after one pass.
    for m, n, kind, mode, actual, repeat in [
        (131, 65, "random", "1", 1, 2),
        (65, 131, "random", "2", 2, 2),
        (256, 256, "random", "4", 4, 2),
        (33, 31, "zero", "4", 1, 1),
        (31, 33, "rank", "1", 1, 1),
        (129, 65, "random", "auto", 0, 1),
        (512, 512, "condition10000", "auto", 0, 1),
        (512, 577, "random", "auto", 0, 1),
        (1089, 257, "random", "1", 1, 2),
        (257, 1089, "random", "2", 2, 1),
        (131, 65, "random", "0", 0, 1),
    ]:
        a = matrix(m, n, kind, 971)
        options = base + [mode]
        if max(m, n) == 1089:
            # One full 1024-wide half Gram tile and a 128-wide tail.
            options[3] = "round" if m > n else "off"
            options[5] = "1"
            options += ["--skip-unchanged", "off"]
        result = check(exe, args.device, a, repeat=repeat, options=options)
        cap = result["fp16_cap"]
        assert 0 <= cap <= 4 and len(result["runs"]) == repeat, result
        if mode != "auto":
            assert cap == int(mode), result
        elif actual == 0:
            assert cap == 0, result
        if mode == "auto" and min(m, n) >= 512:
            # Check the complex score independently, without fixing a random input's cap.
            k = min(m, n)
            ix = (2 * np.arange(16) + 1) * k // 32
            cols = (a if m >= n else a.conj().T)[:, ix].astype(np.complex128)
            cols /= np.linalg.norm(cols, axis=0)
            rho2 = np.abs(cols.conj().T @ cols) ** 2
            score = k * rho2[np.triu_indices(16, 1)].mean()
            assert np.isclose(result["fp16_score"], score, rtol=1e-6), (score, result)
        for run in result["runs"]:
            done = run["fp16_sweeps"]
            assert run["converged"] and (1 if cap else 0) <= done <= cap, run
            assert done == actual, run
            assert run["fp16_ms"] > 0 if done else run["fp16_ms"] == 0, run
        rows.append(dict(m=m, n=n, kind=kind, mode=mode, options=options, **result))
        print(json.dumps(rows[-1]), flush=True)

    a = matrix(131, 65, "random", 971)
    failed = check(exe, args.device, a, options=base + ["1", "--max-sweeps", "0"], expected=2)
    run = failed["runs"][0]
    assert run["fp16_sweeps"] == 1 and run["sweeps"] == 0 and not run["converged"], run
    for invalid in ("-1", "5", "invalid"):
        check(exe, args.device, a, options=base + [invalid], expected=1)
    for mode in ("1", "auto"):
        check(exe, args.device, a, options=["--plan", "legacy", "--block", "32", "--fp16-sweeps", mode], expected=1)
    check(exe, args.device, a, options=base + ["1"], refresh=False, expected=1)
    check(exe, args.device, a, options=base + ["1"], cores=7, expected=1)
    if args.output:
        args.output.write_text(json.dumps(rows, indent=2))
    print(f"PASS {len(rows)} FP16 numerical cases, zero FP32 budget and CLI checks")


if __name__ == "__main__":
    main()
