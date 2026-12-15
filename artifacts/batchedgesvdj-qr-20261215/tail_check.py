"""Select the largest relative error in sigma_min per order at kappa=1e8.

Recompute that batch, locate the matrix, and feed the same FP32 values to
PACO with and without the compensated projection. This is a stress test.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

import numpy as np


def paco(root, a, ref, refresh):
    n = len(a)
    out = root / ("mixed" if refresh else "no_refresh")
    out.mkdir(exist_ok=True)
    binary = os.environ["PACO_BIN"]
    cmd = [
        binary,
        "1",
        str(n),
        str(n),
        "1",
        "40",
        "200",
        "--compute-u",
        "--repeat",
        "13",
        "--tol",
        "1.1920929e-7",
        "--input-dir",
        str(root),
        "--output-dir",
        str(out),
        "--precision",
        "mixed",
    ]
    if not refresh:
        cmd.append("--no-refresh")
    with (out / "run.log").open("w") as log:
        subprocess.run(cmd, check=True, timeout=300, stdout=log, stderr=subprocess.STDOUT)
    m = json.loads((out / "metrics.json").read_text())
    runs = m["runs"][3:]
    assert len(runs) == 10
    s = np.fromfile(out / "sigma.bin", "f").astype("d")
    u = np.fromfile(out / "Q.bin", "f").reshape(n, n).astype("d")
    vt = np.fromfile(out / "Vt.bin", "f").reshape(n, n).astype("d")
    assert np.all(np.isfinite(s)) and (s >= 0).all() and (s[:-1] >= s[1:]).all()
    return dict(
        converged=all(x["stage3_converged"] for x in runs),
        digits=m["refresh_digits"],
        sigma_min=s[-1],
        rel=abs(s[-1] - ref) / ref,
        reconstruction=np.linalg.norm((u * s) @ vt - a) / np.linalg.norm(a.astype("d")),
        times_ms=[x["total_stream_ms"] for x in runs],
    )


def main():
    values = list(map(json.loads, Path("paired.jsonl").read_text().splitlines()))
    cases = list(csv.DictReader(Path("svd_cases_filled.csv").open(encoding="utf-8-sig")))
    records = []
    for n in (8, 16, 24, 32):
        r = max(
            (
                v
                for v in values
                if v["withU"] and v["n"] == n and v["kappa"] == 10**8 and v["version"] == "final"
            ),
            key=lambda x: x["smin_rel_max"],
        )
        case, b = r["case"], r["b"]
        assert int(cases[case]["case_id"]) == case and int(cases[case]["n"]) == n
        root = Path(f"data/spectrum/{n}")
        root.mkdir(parents=True, exist_ok=True)
        src = Path(f"data/i{case}")
        a = np.fromfile(src / "A_batch.bin", "f").reshape(b, n, n)
        assert hashlib.sha256(a).hexdigest() == r["input_sha256"]
        subprocess.run(
            [
                "final/batched_gesvdj_main",
                str(n),
                str(n),
                str(b),
                "--device",
                "1",
                "--compute-u",
                "--sort",
                "--repeat",
                "1",
                "--max-sweeps",
                "200",
                "--tol",
                "1.1920929e-7",
                "--input-dir",
                str(src),
                "--output-dir",
                str(root),
            ],
            stdout=subprocess.DEVNULL,
            check=True,
            timeout=300,
        )
        assert json.loads((root / "metrics.json").read_text())["converged"]
        s = np.fromfile(root / "sigma.bin", "f").reshape(b, n)[:, -1].astype("d")
        scale = np.abs(a).max((1, 2)).astype("d")
        sv = np.linalg.svd(a / scale[:, None, None], compute_uv=False) * scale[:, None]
        rel = abs(s - sv[:, -1]) / sv[:, -1]
        i = int(rel.argmax())
        assert np.isclose(rel[i], r["smin_rel_max"], rtol=1e-9)
        a[i].tofile(root / "A_batch.bin")
        ref = sv[i, -1]
        rec = dict(
            case=case,
            n=n,
            batch=b,
            matrix_index=i,
            input_sha256=hashlib.sha256(a[i]).hexdigest(),
            ref_min=ref,
            ref_max=sv[i, 0],
            actual_cond=sv[i, 0] / ref,
            batched_min=s[i],
            batched_rel=rel[i],
            no_refresh=paco(root, a[i], ref, False),
            mixed=paco(root, a[i], ref, True),
        )
        print(
            case,
            i,
            rec["actual_cond"],
            rel[i],
            rec["no_refresh"]["rel"],
            rec["mixed"]["rel"],
            flush=True,
        )
        records.append(rec)
    Path("tail_check.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
