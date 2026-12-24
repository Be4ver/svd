"""Repeat the affected 4096 case using the retained, hash-checked inputs."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "comparison", ROOT / "cgesvdj/tests/benchmark_compare.py")
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)


def main():
    config = json.loads((ROOT / "results/configuration.json").read_text())
    config.update(sizes=[4096], conditions=[10000], large_samples=1, large_warmups=0,
                  output="results-recheck",
                  reason="Original complex call overlapped another NPU task.",
                  input_reuse="SHA-256 verified retained original inputs")
    args = SimpleNamespace(**config)
    args.complex_binary = Path(args.complex_binary)
    args.real_binary = Path(args.real_binary)
    assert comparison.digest(args.complex_binary) == config["complex_binary_sha256"]
    assert comparison.digest(args.real_binary) == config["real_binary_sha256"]
    output = ROOT / args.output
    output.mkdir(exist_ok=False)
    (output / "configuration.json").write_text(json.dumps(config, indent=2))
    case = "4096x4096-cond10000"
    record = output / case
    record.mkdir()
    retained = ROOT / "retained-4096-inputs"
    meta = json.loads((retained / "input.json").read_text())
    shutil.copy2(retained / "input.json", record / "input.json")
    done = threading.Event()

    def monitor():
        with (ROOT / "environment-recheck.log").open("w") as handle:
            while not done.is_set():
                handle.write(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n")
                try:
                    result = subprocess.run(["npu-smi", "info"], capture_output=True,
                                            text=True, timeout=15)
                    handle.write(result.stdout + result.stderr)
                except (OSError, subprocess.TimeoutExpired) as error:
                    handle.write(str(error) + "\n")
                handle.flush()
                done.wait(10)

    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    rows = []
    try:
        with tempfile.TemporaryDirectory(prefix="cgesvdj-recheck-", dir=args.work_dir) as folder:
            for solver, kind, dtype in [("paco-mixed-only", "real", np.float32),
                                         ("cgesvdj", "complex", np.complex64)]:
                inp = retained / (kind + "-input")
                assert comparison.digest(inp / "A_batch.bin") == meta[kind + "_input_sha256"]
                a = np.memmap(inp / "A_batch.bin", dtype, "r", shape=(4096, 4096))
                source = ROOT / "results" / case / (solver + "-reference-spectrum.csv")
                shutil.copy2(source, record / source.name)
                spectrum = np.loadtxt(source, skiprows=1)
                row = comparison.measure(args, solver, case, 0, inp, Path(folder), record,
                                         a, spectrum)
                rows.append(row)
                with (output / "records.jsonl").open("a") as handle:
                    handle.write(json.dumps(row) + "\n")
                comparison.summarize(output, rows)
    finally:
        done.set()
        watcher.join(timeout=20)
    if not all(row["converged"] and row["accuracy_pass"] for row in rows):
        raise SystemExit("Recheck failed, inspect records.jsonl")
    print("PASS 2 rechecked solver calls", flush=True)


if __name__ == "__main__":
    main()
