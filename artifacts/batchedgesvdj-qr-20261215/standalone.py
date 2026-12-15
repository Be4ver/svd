"""Run the normal CLI in a new process for selected cases from the paired test."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import numpy as np

from fp64 import validate


def main():
    records = {
        (row["case"], row["withU"]): row
        for row in map(json.loads, Path("paired.jsonl").read_text().splitlines())
        if row["version"] == "final"
    }
    results = []
    for case, with_u in (
        (2118, True),
        (2223, True),
        (2225, True),
        (2241, True),
        (2301, True),
        (2302, True),
        (2351, True),
        (2351, False),
    ):
        ref = records[case, with_u]
        n, b = ref["n"], ref["b"]
        src = Path(f"data/i{case}")
        out = Path("data/standalone")
        cmd = [
            "final/batched_gesvdj_main",
            str(n),
            str(n),
            str(b),
            "--device",
            os.getenv("DEV", "1"),
            "--input-dir",
            str(src),
            "--output-dir",
            str(out),
            "--repeat",
            "13",
            "--sort",
            "--tol",
            "1.1920929e-7",
            "--max-sweeps",
            "200",
        ]
        if with_u:
            cmd.append("--compute-u")
        subprocess.run(cmd, check=True, timeout=300, stdout=subprocess.DEVNULL)
        metrics = json.loads((out / "metrics.json").read_text())
        assert metrics["completed_matrices"] == b and metrics["converged"]
        assert metrics["schedule"] == ref["schedule"] and metrics["compute_q"] == with_u
        assert len(metrics["stream_ms"]) == 13
        duration = min(metrics["stream_ms"][3:])
        a = np.fromfile(src / "A_batch.bin", "f").reshape(b, n, n)
        assert hashlib.sha256(a).hexdigest() == ref["input_sha256"]
        errors = validate(a, out, with_u)
        digest = hashlib.sha256()
        for name in ["sigma", "Vt", "B_rot"] + (["Q", "Q_order"] if with_u else []):
            digest.update((out / (name + ".bin")).read_bytes())
        h = digest.hexdigest()
        if "output_sha256" in ref:
            assert h == ref["output_sha256"], case
        assert errors == ref["errors"], case
        results.append(
            dict(
                case=case,
                withU=with_u,
                ms=duration,
                errors=errors,
                gpu=ref["gpu"],
                sha256=h,
                metrics=metrics,
            )
        )
        print(case, with_u, duration, ref["gpu"] / duration, flush=True)
    Path("standalone.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
