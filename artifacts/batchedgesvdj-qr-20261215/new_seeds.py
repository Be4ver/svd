"""Repeat marginal shapes with other inputs. The CSV GPU values are historical only."""

import csv
import hashlib
import json
from pathlib import Path
import statistics
from tempfile import TemporaryDirectory

from gen_matrix_batch import generate_batch
from fp64 import validate
import paired


def main():
    tests = [(2237, False), (2292, True), (2301, True), (2302, True), (2303, True)]
    with Path("svd_cases_filled.csv").open(encoding="utf-8-sig") as f:
        table = {int(r["case_id"]): r for r in csv.DictReader(f)}
    paired.path.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=paired.path) as work, open("new_seeds.jsonl", "w") as log:
        root = Path(work)
        for rep in range(1, 21):
            for case, q in tests if rep % 2 else tests[::-1]:
                row = table[case]
                n, batch, cond = (int(row[k]) for k in ("n", "batch", "cond"))
                seed = int(row["seed"]) + 10000 * rep
                a = generate_batch(n, n, batch, cond, seed=seed, verbose=False)[0]
                a.tofile(root / "A_batch.bin")
                rec = dict(
                    case=case,
                    withU=q,
                    n=n,
                    batch=batch,
                    cond=cond,
                    seed=seed,
                    input_sha256=hashlib.sha256(a).hexdigest(),
                    historical_gpu_ms=float(row["time_withU_ms" if q else "time_noU_ms"]),
                )
                for variant in ("base", "final") if (rep + case) % 2 else ("final", "base"):
                    out = root / variant
                    m = paired.run(variant, root, out, n, batch, q)
                    assert m["converged"] and m["schedule"] == "square_aiv"
                    assert m["compute_q"] == q and m["max_remaining_rotations"] == 0
                    samples = m["stream_ms"][3:]
                    assert len(samples) == 10 and min(samples) > 0
                    rec[variant] = dict(
                        samples=samples,
                        min_ms=min(samples),
                        median_ms=statistics.median(samples),
                        mean_sweeps=m["total_sweeps"] / batch,
                        max_sweeps=m["sweeps"],
                        converged=m["converged"],
                        errors=validate(a, out, q),
                    )
                print(json.dumps(rec), file=log, flush=True)
            print(f"Completed {rep} / 20 seed offsets", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        for proc in paired.proc.values():
            proc.stdin.close()
            assert proc.wait() == 0
