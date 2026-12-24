"""Collect one MIX launch and per-engine pipeline utilization with msprof."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("profile"))
    parser.add_argument("--msprof", default="/usr/local/Ascend/ascend-toolkit/latest/tools/profiler/bin/msprof")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    inp = root / "input"
    inp.mkdir(exist_ok=True)
    rng = np.random.default_rng(20261224)
    a = (rng.normal(size=(257, 129)) + 1j*rng.normal(size=(257, 129))).astype(np.complex64)
    a.tofile(inp / "A_batch.bin")
    executable = args.executable.resolve()
    command = [str(executable), str(args.device), "257", "129", str(inp), str(root / "output")]
    # msprof requires an application command string. Every path originates
    # from this script and is shell-quoted to preserve spaces safely.
    import shlex
    app = " ".join(shlex.quote(x) for x in command)
    process = subprocess.run([args.msprof, "--application=" + app,
                              "--output=" + str(root / "raw"), "--task-time=on",
                              "--aic-metrics=PipeUtilization", "--runtime-api=on"],
                             text=True, capture_output=True, timeout=300)
    (root / "msprof.log").write_text(process.stdout + process.stderr)
    if process.returncode:
        raise RuntimeError(f"msprof failed with {process.returncode}, see {root / 'msprof.log'}")
    csvs = list((root / "raw").rglob("*.csv"))
    summary = {"application": command, "csv_files": [str(p.relative_to(root)) for p in csvs]}
    exported = root / "exports"
    exported.mkdir(exist_ok=True)
    for path in csvs:
        if any(part in path.name.lower() for part in ["op_summary", "op_statistic", "api_statistic", "task_time"]):
            name = path.parent.name + "_" + path.name
            shutil.copy2(path, exported / name)
    op_tables = [p for p in csvs if "op_summary" in p.name]
    count = 0
    for path in op_tables:
        rows = list(csv.DictReader(path.open()))
        selected = [r for r in rows if any("cgesvdj" in str(v) for v in r.values())]
        count += len(selected)
    summary["cgesvdj_op_summary_rows"] = count
    # An exported MIX task may have separate engine records. Preserve raw
    # operator rows for manual review alongside the runtime API launch count.
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    if not csvs or not op_tables or not count:
        raise AssertionError("msprof did not export a cgesvdj task")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
