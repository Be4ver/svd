"""Inspect single-matrix QR and seed ablations. Q.bin stores thin U for this CLI."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

records = []
with open("paco.jsonl", "w") as log:
    for path in sorted(Path("paco").glob("*/*/metrics.json")):
        case = int(path.parent.parent.name)
        metrics = json.loads(path.read_text())
        runs = metrics["runs"][3:]
        assert len(runs) == 10 and all(r["stage3_converged"] for r in runs)
        best = min(runs, key=lambda r: r["total_stream_ms"])
        n = metrics["rows"]
        inp = Path(f"data/i{case}/A_batch.bin")
        a = np.fromfile(inp, "f").reshape(n, n).astype("d")

        def read(name):
            return np.fromfile(path.parent / (name + ".bin"), "f").astype("d")

        u, s, vt = read("Q").reshape(n, n), read("sigma"), read("Vt").reshape(n, n)
        ref = np.linalg.svd(a, compute_uv=False)
        error = np.linalg.norm((u * s) @ vt - a) / np.linalg.norm(a)
        assert error < 2e-4 and np.max(abs(ref - s)) < 5e-5 * ref[0]
        records.append(
            dict(
                case=case,
                n=n,
                version=path.parent.name,
                seed=metrics["seed_precision"],
                digits=metrics["refresh_digits"],
                qr_ms=best["stage1_qr1_ms"],
                seed_ms=best["stage1_seed_ms"],
                refresh_ms=best["refresh_ms"],
                refine_sweeps=best["stage3_sweeps"],
                refine_ms=best["stage3_fp32_ms"],
                total_ms=best["total_stream_ms"],
                reconstruction=error,
                smallest_rel=abs(s[-1] - ref[-1]) / ref[-1],
                input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest(),
            )
        )
        print(json.dumps(dict(**records[-1], metrics=metrics)), file=log)
assert len(records) == 64
with open("paco.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(records[0]))
    w.writeheader()
    w.writerows(records)
for v in sorted(set(row["version"] for row in records)):
    rows = [row for row in records if row["version"] == v]
    print(
        v,
        *(
            round(np.mean([r[key] for r in rows]), 5)
            for key in ("seed_ms", "refine_sweeps", "refine_ms", "total_ms")
        ),
    )
