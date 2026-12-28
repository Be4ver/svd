"""Verify one device task per request using CANN msprof, including repeat and tail paths."""
import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np

from verify import BINARIES, ROOT, check_files, make_input, require


def cases(op, large):
    # Shape, batch size, input family, internal passes, values-only.
    if op.startswith("batched"):
        yield 32, 32, 321, "mixed", 3, False
        yield 32, 32, 2049, "mixed", 1, False
        yield 32, 32, 2241, "mixed", 3, False
        yield 32, 32, 401, "mixed", 2, True
        yield 32, 17, 41, "mixed", 1, False
        yield 7, 19, 81, "mixed", 3, False
        yield 1, 32, 1, "zero", 2, False
        return
    yield 1, 8192, 1, "random", 3, False
    yield 7, 5, 1, "random", 3, False
    yield 31, 13, 1, "random", 3, False
    yield 24, 32, 1, "random", 1, False
    yield 64, 64, 1, "rank", 3, False
    yield 2192, 23, 1, "random", 2, False
    yield 321, 149, 1, "zero", 1, False
    yield 690, 818, 1, "random", 1, False
    yield 2048, 512, 1, "rank", 2, False
    yield 8192, 128, 1, "rank", 2, False
    yield 512, 2048, 1, "random", 3, True
    yield 1024, 1024, 1, "random", 2, False
    yield 1024, 1024, 1, "hidden", 3, False
    yield 1025, 513, 1, "proportional", 3, False
    if large:
        if op == "gesvdj":
            # Both storage directions of the weak rectangular QR basis.
            yield 512, 8192, 1, "rank-one", 2, False
            yield 8192, 512, 1, "rank-one", 2, False
        yield 4096, 4095, 1, "random", 2, False
        yield 8192, 8192, 1, "random", 1, False


def kernel_name(op, meta):
    if op == "batchedcgesvdj":
        return "batched_cgesvdj"
    if op == "batchedgesvdj":
        return "batched_gesvdj_square" if meta["schedule"] == "square_aiv" else "batched_gesvdj_resident"
    if op == "cgesvdj":
        return "cgesvdj_micro" if meta["route"] == "micro-aiv" else "cgesvdj_kernel"
    return {"aiv_ring": "mp_ring", "aiv_narrow": "mp_micro", "aiv_vector_norm": "mp_micro",
            "aiv_givens_compensated": "mp_micro"}.get(meta["algorithm"], "blocked_jacobi_fused")


def profile(args, op, root, m, n, batch, kind, repeat, values):
    exe = (args.root / BINARIES[op]).resolve(strict=True)
    out = root / "out"
    a = make_input(m, n, batch, kind, op in ("cgesvdj", "batchedcgesvdj"))
    a.tofile(root / "A_batch.bin")
    warmup = 0
    if op.startswith("batched"):
        cmd = [exe, m, n, batch, "--device", args.device, "--input-dir", root,
               "--output-dir", out, "--values-only" if values else "--compute-u"]
        if op == "batchedcgesvdj" and repeat > 1:
            warmup = 2
            cmd += ["--warmup", warmup]
    else:
        flag = "off" if values else "on"
        cmd = [exe, args.device, m, n, root, out, "--compute-u", flag,
               "--compute-vh" if op == "cgesvdj" else "--compute-vt", flag]
    cmd += ["--repeat", repeat]
    app = " ".join(shlex.quote(str(x)) for x in cmd)
    prof = root / "profile"
    proc = subprocess.run([args.msprof, "--application=" + app, "--output=" + str(prof),
                           "--task-time=on", "--runtime-api=on"],
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    if proc.returncode or not (out / "metrics.json").is_file():
        raise RuntimeError(f"{op} {m}x{n} msprof failed\n{proc.stdout[-2500:]}")
    meta = json.loads((out / "metrics.json").read_text())
    rows = []
    for path in prof.rglob("op_summary*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows.extend(csv.DictReader(stream))
    # Count all operators. Filtering for known names would miss a second
    # preparation, copy, completion or tail kernel with a different name.
    actual = [r["Op Name"] for r in rows]
    expected = kernel_name(op, meta)
    if actual != [expected]:
        raise RuntimeError(f"{op} {m}x{n} expected [{expected}], saw {actual}\n{proc.stdout[-1000:]}")
    require(meta["converged"] and meta["kernel_launches"] == 1, "invalid completion record")
    samples = meta.get("stream_ms", meta.get("kernel_ms", meta.get("runs", [])))
    require(len(samples) == repeat or meta.get("algorithm") == "zero", "incomplete repeat")
    if op == "batchedcgesvdj" and batch == 2241:
        require(meta["chunks"] >= 3 and meta["tail_width"] == 1, "missing chunk or tail coverage")
    expected_s = None
    if values:
        dtype = np.complex128 if np.iscomplexobj(a) else np.float64
        expected_s = np.linalg.svd(a.astype(dtype), compute_uv=False)
    check_files(op, out, a, kind, expected_s)
    row = rows[0]
    return [op, m, n, batch, kind, int(values), warmup, repeat, len(rows), expected, row["Task Type"],
            row.get("Block Dim", ""), row.get("Mix Block Dim", ""), row.get("Task Duration(us)", "")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--ops", choices=BINARIES, nargs="+", default=list(BINARIES))
    parser.add_argument("--msprof", default="msprof")
    parser.add_argument("--large", action="store_true", help="also profile dense 4096 and 8192 cases")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as log:
        writer = csv.writer(log, lineterminator="\n")
        writer.writerow(["operator", "m", "n", "batch", "input", "values_only", "warmup", "repeat",
                         "tasks", "kernel", "task_type", "block_dim", "mix_block_dim", "duration_us"])
        for op in args.ops:
            for case in cases(op, args.large):
                with tempfile.TemporaryDirectory() as work:
                    row = profile(args, op, Path(work).resolve(), *case)
                writer.writerow(row)
                log.flush()
                print("PASS", *row[:10], flush=True)


if __name__ == "__main__":
    main()
