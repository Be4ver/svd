"""Run CANN 8.2 msprof op application replay and verify actual PMU exports."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shlex
import shutil
import statistics
import subprocess


def metric_summary(paths):
    engines = {"AIC": [], "AIV": []}
    for path in paths:
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                for engine, prefix in [("AIC", "aic_"), ("AIV", "aiv_")]:
                    values = {}
                    for key, value in row.items():
                        if key and key.startswith(prefix) and value not in (None, "", "NA"):
                            values[key] = float(value)
                    if any(not math.isfinite(value) for value in values.values()):
                        raise ValueError("nonfinite PMU metric")
                    if values.get(prefix + "time(us)", 0) > 0:
                        engines[engine].append(values)
    return {engine: {"rows": len(rows), "mean": {
        key: statistics.mean(row[key] for row in rows if key in row)
        for key in sorted({key for row in rows for key in row})}}
        for engine, rows in engines.items()}


def validate(log, paths, returncode):
    try:
        summary = metric_summary(paths)
    except (ValueError, OSError) as error:
        return dict(valid=False, returncode=returncode, metric_error=str(error))
    passed = (returncode == 0 and "All task success" in log
              and "Save profiling data with metric [PipeUtilization] success" in log
              and all(summary[engine]["rows"] > 0 for engine in ("AIC", "AIV")))
    return dict(valid=passed, engines=summary, returncode=returncode,
                interpretation="Overlapping pipeline utilization ratios, not exclusive phase times. "
                               "Application replay timings are excluded from performance comparison.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--msprof", default="msprof")
    parser.add_argument("application", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.application
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("an application command is required after --")
    executable = Path(command[0]).resolve(strict=True)
    command[0] = str(executable)
    root = args.output.resolve()
    root.mkdir(parents=True, mode=0o700, exist_ok=False)
    root.chmod(0o700)
    invocation = [args.msprof, "op", "--application=" + shlex.join(command),
                  "--output=" + str(root / "raw"), "--replay-mode=application",
                  "--warm-up=0", "--launch-count=1", "--aic-metrics=PipeUtilization"]
    (root / "invocation.json").write_text(json.dumps(dict(
        command=invocation, application=command,
        binary_sha256=hashlib.sha256(executable.read_bytes()).hexdigest()), indent=2))
    try:
        process = subprocess.run(invocation, text=True, capture_output=True, timeout=args.timeout)
        log, code = process.stdout + process.stderr, process.returncode
    except subprocess.TimeoutExpired as error:
        def decode(value):
            return value.decode(errors="replace") if isinstance(value, bytes) else value or ""
        log, code = decode(error.stdout) + decode(error.stderr) + "\nPROFILE TIMEOUT\n", 124
    (root / "msprof.log").write_text(log)
    paths = list((root / "raw").rglob("PipeUtilization.csv"))
    summary = validate(log, paths, code)
    summary["csv_files"] = [str(path.relative_to(root)) for path in paths]
    exports = root / "exports"
    exports.mkdir()
    for index, path in enumerate(paths):
        shutil.copy2(path, exports / f"{index}-PipeUtilization.csv")
        basic = path.with_name("OpBasicInfo.csv")
        if basic.exists():
            shutil.copy2(basic, exports / f"{index}-OpBasicInfo.csv")
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if not summary["valid"]:
        raise SystemExit("msprof op did not produce a verified successful MIX PMU capture")


if __name__ == "__main__":
    main()
