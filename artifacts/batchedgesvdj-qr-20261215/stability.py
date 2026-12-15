"""Recheck marginal cases in repeated independent launches; audit determinism."""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from fp64 import validate

ids = (2118, 2179, 2193, 2223, 2225, 2237, 2241, 2292, 2296, 2298, 2301, 2302, 2303, 2346)
data = {int(r["case_id"]): r for r in csv.DictReader(open("svd_cases_filled.csv"))}
root = Path("data/stability")
proc = subprocess.Popen(["final/replay"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
baseline = {
    (r["case"], r["withU"]): r
    for r in map(json.loads, open("paired.jsonl"))
    if r["version"] == "final"
}
with open("stability.jsonl", "w") as log:
    for rep in range(5):
        for case in ids if rep % 2 == 0 else ids[::-1]:
            for q in (True, False):
                row = data[case]
                n, b = int(row["n"]), int(row["batch"])
                src = Path(f"data/i{case}")
                out = root / str(case)
                print(
                    n,
                    n,
                    b,
                    "--compute-u" if q else "",
                    "--sort --device",
                    os.getenv("DEV", "1"),
                    "--repeat 13 --tol 1.1920929e-7 --max-sweeps 200 --input-dir",
                    src,
                    "--output-dir",
                    out,
                    file=proc.stdin,
                    flush=True,
                )
                for line in proc.stdout:
                    if line.strip() == "DONE":
                        break
                else:
                    raise RuntimeError(proc.poll())
                m = json.loads((out / "metrics.json").read_text())
                assert m["converged"] and m["completed_matrices"] == b
                h = hashlib.sha256(
                    b"".join(
                        (out / (p + ".bin")).read_bytes()
                        for p in ["sigma", "Vt", "B_rot"] + (["Q", "Q_order"] if q else [])
                    )
                ).hexdigest()
                assert h == baseline[case, q]["output_sha256"], (case, rep, h)
                samples = m["stream_ms"][3:]
                assert len(samples) == 10 and min(samples) > 0
                err = validate(np.fromfile(src / "A_batch.bin", "f").reshape(b, n, n), out, q)
                print(
                    json.dumps(
                        dict(
                            case=case,
                            withU=q,
                            rep=rep,
                            samples=samples,
                            gpu=baseline[case, q]["gpu"],
                            sha256=h,
                            errors=err,
                        )
                    ),
                    file=log,
                    flush=True,
                )
proc.stdin.close()
assert proc.wait() == 0
