"""Run paired CLI workloads on a 910B3, by default for orders 8, 16, 24 and 32.

Set DEV to a logical device number. Arguments: output tag, base and final
directories with replay binaries. Inputs use the original CSV seeds. Use
ORDERS=8,16 to select a subset and SVD_DATA to change the data directory.
"""

from pathlib import Path
import csv
import hashlib
import sys
import json
import subprocess
import os
import numpy as np
import gen_matrix_batch as G

from fp64 import validate

path = Path(os.getenv("SVD_DATA", "data"))
orders = set(os.getenv("ORDERS", "8,16,24,32").split(","))
assert orders and orders <= {"8", "16", "24", "32"}
tag = sys.argv[1] if __name__ == "__main__" else "panel_check"
versions = sys.argv[2:]
device = int(os.getenv("DEV", "1"))
reps = 13
root = path / tag
proc = {}


def run(v, idr, out, n, b, q, extra=()):
    if v not in proc:
        proc[v] = subprocess.Popen(
            [v + "/replay"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
        )
    p = proc[v]
    print(
        n,
        n,
        b,
        "--device",
        device,
        "--repeat",
        reps,
        "--sort",
        "--input-dir",
        idr,
        "--output-dir",
        out,
        "--tol",
        "1.1920929e-7",
        "--max-sweeps",
        200,
        "--compute-u" if q else "",
        *extra,
        file=p.stdin,
        flush=True,
    )
    while True:
        ln = p.stdout.readline()
        if not ln:
            raise RuntimeError(p.poll())
        if ln.strip() == "DONE":
            break
    met = json.loads((out / "metrics.json").read_text())
    assert met["completed_matrices"] == b
    if not met["converged"]:
        print("FAILED", v, n, b, q, met["sweeps"], met["max_remaining_rotations"], flush=True)
    return met


def dataset(row):
    i, n, b, cond, seed = [int(row[x]) for x in ("case_id", "n", "batch", "cond", "seed")]
    idr = path / ("i" + str(i))
    f = idr / "A_batch.bin"
    if not f.exists():
        idr.mkdir(exist_ok=True)
        a = G.generate_batch(n, n, b, cond, seed=seed, verbose=False)[0]
        tmp = idr / ("tmp" + tag)
        a.tofile(tmp)
        tmp.rename(f)
    return i, n, b, cond, idr


def main():
    root.mkdir(exist_ok=True, parents=True)
    rows = [
        r
        for r in csv.DictReader(open("svd_cases_filled.csv", encoding="utf-8-sig"))
        if r["m"] == r["n"] and r["n"] in orders
    ]
    assert len(rows) == 60 * len(orders)
    if os.getenv("BATCHES"):
        selected = set(os.environ["BATCHES"].split(","))
        rows = [r for r in rows if r["batch"] in selected]
        assert len(rows) == 4 * len(orders) * len(selected)
    log = open(tag + ".jsonl", "w")
    for row in rows:
        i, n, b, cond, idr = dataset(row)
        h = hashlib.sha256((idr / "A_batch.bin").read_bytes()).hexdigest()
        for q in [i % 2 == 0, i % 2 != 0]:
            for v in versions if (i // 2 + q) % 2 == 0 else versions[::-1]:
                exe = v.split(":")[0]
                extra = v.split(":")[1:]
                out = root / str(q)
                met = run(exe, idr, out, n, b, q, extra)
                samples = met["stream_ms"][3:]
                assert met["converged"] and met["kernel_launches_per_run"] == 1
                assert len(samples) == 10 and len(met["stream_ms"]) == 13
                assert met["sort_enabled"] and met["compute_q"] == q
                a = np.fromfile(idr / "A_batch.bin", np.float32).reshape(b, n, n)
                tail = []
                err = validate(a, out, q, tail)
                stats = {
                    k: met[k]
                    for k in [
                        "sweeps",
                        "total_sweeps",
                        "converged",
                        "completed_matrices",
                        "phase_cycles",
                        "launch_aic",
                        "launch_aiv",
                        "schedule",
                        "max_remaining_rotations",
                    ]
                }
                gpu = float(row["time_withU_ms" if q else "time_noU_ms"])
                payload = dict(
                    case=i,
                    n=n,
                    b=b,
                    kappa=cond,
                    input_sha256=h,
                    withU=q,
                    version=v,
                    ms=min(samples),
                    gpu=gpu,
                    ratio=gpu / min(samples),
                    samples=samples,
                    errors=err,
                    device=device,
                    smin_rel_p50=float(np.median(tail)),
                    smin_rel_max=max(tail),
                    **stats,
                )
                if b <= 2048:
                    payload["output_sha256"] = hashlib.sha256(
                        b"".join(
                            (out / (p + ".bin")).read_bytes()
                            for p in ["sigma", "Vt", "B_rot"] + (["Q", "Q_order"] if q else [])
                        )
                    ).hexdigest()
                print(json.dumps(payload), file=log, flush=True)
                print(
                    i,
                    n,
                    b,
                    cond,
                    "U" if q else "-",
                    v,
                    "%.5f" % min(samples),
                    "%.3fx" % (gpu / min(samples)),
                    met["sweeps"],
                    met["total_sweeps"],
                    "%.2g" % max(err.values(), default=0),
                    flush=True,
                )
    for p in proc.values():
        p.stdin.close()
        assert p.wait() == 0


if __name__ == "__main__":
    main()
