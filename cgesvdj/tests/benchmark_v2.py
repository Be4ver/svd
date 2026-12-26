"""Time identical complex64 inputs on the previous adaptive and adaptive-v2 plans."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_adaptive import make_input


CASES = [
    (8, 8, "random"), (32, 32, "random"), (512, 64, "random"),
    (2048, 128, "random"), (8192, 64, "random"), (256, 4096, "random"),
    (192, 384, "condition10000"), (512, 513, "random"),
    (512, 512, "orthogonal"), (512, 512, "random"),
    (1024, 1024, "random"), (1024, 1024, "condition10000"),
    (2048, 2048, "random"),
]


def run(exe, plan, device, repeat, inp, out, m, n, values):
    output = "off" if values else "on"
    cmd = [str(exe.resolve()), str(device), str(m), str(n), str(inp), str(out),
           "--repeat", str(repeat), "--plan", plan, "--compute-u", output, "--compute-vh", output]
    subprocess.run(cmd, timeout=600, check=True, stdout=subprocess.DEVNULL)
    result = json.loads((out / "metrics.json").read_text())
    if not all(r["converged"] for r in result["runs"]):
        raise RuntimeError(f"non-convergent {cmd}")
    s = np.fromfile(out / "sigma.bin", np.float32).astype(np.float64)
    if s.size != min(m, n) or not np.isfinite(s).all() or (s < 0).any() or (np.diff(s) > 0).any():
        raise RuntimeError(f"invalid spectrum {cmd}")
    return result, s


def compare(args, case, values):
    m, n, kind = case
    with tempfile.TemporaryDirectory(prefix="cgesvdj-timing-") as tmp:
        root = Path(tmp)
        a = make_input(m, n, kind)
        a.tofile(root / "A_batch.bin")
        base, s0 = run(args.baseline, "adaptive", args.device, args.repeat, root, root / "v1", m, n, values)
        new, s1 = run(args.candidate, "adaptive-v2", args.device, args.repeat, root, root / "v2", m, n, values)
        delta = np.linalg.norm(s0 - s1) / max(np.linalg.norm(s0), np.finfo(float).tiny)
        if delta >= 8e-5:
            raise AssertionError((case, delta))
        t0, t1 = [[r["kernel_ms"] for r in x["runs"]] for x in (base, new)]
        ms0, ms1 = np.median(t0), np.median(t1)
        return dict(m=m, n=n, kind=kind, values_only=values, route=new["route"],
                    reason=new["plan_reason"], adaptive_ms=ms0, v2_ms=ms1,
                    speedup=ms0/ms1, spectrum_delta=delta,
                    sweeps0=base["sweeps"], sweeps1=new["sweeps"], fp16=new["fp16_cap"],
                    qr_steps=new["basis_steps"], band=new["band_passes"], coarse=new["coarse_sweeps"],
                    input_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                    samples0=json.dumps(t0), samples1=json.dumps(t1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--cases", type=int, nargs="+", default=range(len(CASES)))
    p.add_argument("--values-only", action="store_true")
    p.add_argument("--output", type=Path, default=Path("paired.csv"))
    args = p.parse_args()
    with args.output.open("w", newline="") as stream:
        for index, case in enumerate(args.cases):
            row = compare(args, CASES[case], args.values_only)
            if not index:
                writer = csv.DictWriter(stream, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
            print(CASES[case], row["route"], round(row["adaptive_ms"], 4),
                  round(row["v2_ms"], 4), round(row["speedup"], 3), flush=True)


if __name__ == "__main__":
    main()
