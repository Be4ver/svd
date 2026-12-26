"""Benchmark preserved native matrices with the same accuracy gates as comparison."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from benchmark_compare import digest, measure, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("complex_binary", type=Path)
    parser.add_argument("real_binary", type=Path)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--complex-block", type=int, choices=[0, 32], default=32)
    parser.add_argument("--plan", choices=["legacy", "adaptive"])
    parser.add_argument("--basis-product", choices=["fp32", "structured-fp32"])
    parser.add_argument("--basis-steps", type=int, choices=range(5))
    parser.add_argument("--fp16-sweeps", choices=["0", "1", "2", "3", "4", "auto"])
    parser.add_argument("--band-passes", type=int, default=0)
    parser.add_argument("--band-cycle", choices=["on", "off"], default="off")
    parser.add_argument("--pipeline", choices=["on", "round", "off"], default="off")
    parser.add_argument("--skip-unchanged", choices=["on", "off"], default="on")
    parser.add_argument("--initial-sweeps", type=int, default=2)
    parser.add_argument("--local-sweeps", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--coarse-sweeps", type=int, choices=range(9), default=0)
    parser.add_argument("--coarse-tolerance", type=float, default=1e-3)
    parser.add_argument("--coarse-hf32", choices=["on", "off"], default="off")
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--kinds", nargs="+", choices=["complex", "real"], default=["complex", "real"])
    parser.add_argument("--conditions", type=float, nargs="+", default=[100, 10000])
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--probes", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--samples", type=int, default=1)
    args = parser.parse_args()
    args.complex_binary = args.complex_binary.resolve(strict=True)
    args.real_binary = args.real_binary.resolve(strict=True)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    configuration.update(complex_binary_sha256=digest(args.complex_binary),
                         real_binary_sha256=digest(args.real_binary), numpy=np.__version__)
    (root / "configuration.json").write_text(json.dumps(configuration, indent=2))
    rows = []
    for path in sorted(args.inputs.glob("*/input.json")):
        metadata = json.loads(path.read_text())
        kind, size = metadata["kind"], metadata["size"]
        if kind not in args.kinds or metadata["condition"] not in args.conditions:
            continue
        assert digest(path.parent / "A_batch.bin") == metadata["input_sha256"]
        case = f"{size}x{size}-cond{metadata['condition']:g}"
        record = root / case
        record.mkdir(exist_ok=True)
        (record / f"{kind}-input.json").write_text(json.dumps(metadata, indent=2))
        a = np.memmap(path.parent / "A_batch.bin", np.complex64 if kind == "complex" else np.float32,
                      mode="r", shape=(size, size))
        spectrum = np.load(path.parent / "spectrum.npy")
        solver = "cgesvdj" if kind == "complex" else "paco-mixed-only"
        with tempfile.TemporaryDirectory(prefix="outputs-", dir=root) as folder:
            for sample in range(args.samples):
                result = measure(args, solver, case, sample, path.parent.resolve(),
                                 Path(folder), record, a, spectrum)
                rows.append(result)
                with (root / "records.jsonl").open("a") as handle:
                    handle.write(json.dumps(result) + "\n")
                summarize(root, rows)
        del a
    if not rows or not all(r["converged"] and r["accuracy_pass"] for r in rows):
        raise SystemExit("Retained comparison failed")
    print(f"PASS {len(rows)} retained solver calls", flush=True)


if __name__ == "__main__":
    main()
