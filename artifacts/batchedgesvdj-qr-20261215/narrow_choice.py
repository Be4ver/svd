"""Test --dynamic-narrow on the adjacent 32x32 cases and two marginal new seeds."""

import csv
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

import paired
from fp64 import validate
from gen_matrix_batch import generate_batch


def main():
    cases = (
        (2301, 2301),
        (2302, 2302),
        (2302, 52302),
        (2302, 32302),
        (2303, 2303),
        (2317, 2317),
        (2332, 2332),
        (2347, 2347),
    )
    with Path("svd_cases_filled.csv").open(encoding="utf-8-sig") as f:
        table = {int(r["case_id"]): r for r in csv.DictReader(f)}
    paired.path.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=paired.path) as work, open("narrow_choice.jsonl", "w") as log:
        root = Path(work)
        for case, seed in cases:
            row = table[case]
            n, b, cond = (int(row[k]) for k in ("n", "batch", "cond"))
            a = generate_batch(n, n, b, cond, seed=seed, verbose=False)[0]
            a.tofile(root / "A_batch.bin")
            for width in (2, 4, 1, "off"):
                out = root / str(width)
                m = paired.run("final", root, out, n, b, True, ("--dynamic-narrow", str(width)))
                assert m["converged"] and m["schedule"] == "square_aiv"
                samples = m["stream_ms"][3:]
                rec = dict(
                    case=case,
                    seed=seed,
                    width=width,
                    ms=min(samples),
                    med=statistics.median(samples),
                    sweeps=m["total_sweeps"] / b,
                    errors=validate(a, out, True),
                    samples=samples,
                )
                print(json.dumps(rec), file=log, flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        for proc in paired.proc.values():
            proc.stdin.close()
            assert proc.wait() == 0
