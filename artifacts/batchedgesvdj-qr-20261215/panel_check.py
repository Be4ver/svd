"""Isolate the effect of sparse cleanup at each 16x16 panel width."""

import csv
import hashlib
import json
import statistics

import numpy as np
import paired
from fp64 import validate


def main():
    root = paired.path / "panel_check"
    root.mkdir(exist_ok=True, parents=True)
    rows = []
    for case in (2182, 2197, 2212, 2227):
        src = paired.path / f"i{case}" / "A_batch.bin"
        batch = np.fromfile(src, "f").reshape(1024, 16, 16)
        for width in range(1, 17):
            b = width * 40
            a = batch[:b]
            a.tofile(root / "A_batch.bin")
            for q in (True, False):
                row = dict(
                    case=case,
                    width=width,
                    batch=b,
                    withU=q,
                    input_sha256=hashlib.sha256(a).hexdigest(),
                )
                variants = ["dense", "sparse"]
                if (case + width + q) % 2:
                    variants.reverse()
                for name in variants:
                    out = root / name
                    m = paired.run(name, root, out, 16, b, q)
                    assert m["converged"] and m["schedule"] == "square_aiv"
                    t = m["stream_ms"][3:]
                    assert len(t) == 10 and min(t) > 0
                    row[name + "_samples"] = json.dumps(t)
                    row[name + "_min"] = min(t)
                    row[name + "_median"] = statistics.median(t)
                    row[name + "_sweeps"] = m["total_sweeps"] / b
                    row[name + "_max_error"] = max(validate(a, out, q).values())
                row["dense_over_sparse"] = row["dense_min"] / row["sparse_min"]
                rows.append(row)
    for p in paired.proc.values():
        p.stdin.close()
        assert p.wait() == 0
    with open("panel_check.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for width in range(1, 17):
        group = [r for r in rows if r["width"] == width]
        print(
            width,
            statistics.geometric_mean(r["dense_over_sparse"] for r in group),
            sum(r["dense_over_sparse"] > 1 for r in group),
        )


if __name__ == "__main__":
    main()
