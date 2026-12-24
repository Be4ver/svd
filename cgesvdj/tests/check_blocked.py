"""Explicit opt-in blocked path regression with complete small-matrix checks."""
import argparse
import json
from pathlib import Path

from check_device import check, matrix


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256, 512])
    parser.add_argument("--cores", type=int, nargs="+", default=[1, 20])
    parser.add_argument("--kinds", nargs="+", default=["random", "condition10000"])
    parser.add_argument("--output", type=Path, default=Path("blocked.json"))
    parser.add_argument("--basis-steps", type=int, default=0)
    parser.add_argument("--band-passes", type=int, default=0)
    parser.add_argument("--band-cycle", choices=["on", "off"], default="off")
    parser.add_argument("--initial-sweeps", type=int, default=2)
    parser.add_argument("--local-sweeps", type=int, choices=range(1, 5), default=1)
    parser.add_argument("--coarse-sweeps", type=int, choices=range(9), default=0)
    parser.add_argument("--coarse-tolerance", type=float, default=1e-3)
    parser.add_argument("--coarse-hf32", choices=["on", "off"], default="off")
    parser.add_argument("--pipeline", choices=["on", "round", "off"], default="off")
    parser.add_argument("--skip-unchanged", choices=["on", "off"], default="on")
    args = parser.parse_args()
    results = []
    for size in args.sizes:
        for kind in args.kinds:
            a = matrix(size, size, kind, 37 + size)
            for cores in args.cores:
                print(f"START {size} {kind} cores={cores}", flush=True)
                result = check(args.executable.resolve(), args.device, a, cores=cores,
                               options=["--block", "32", "--basis-steps", str(args.basis_steps),
                                        "--band-passes", str(args.band_passes),
                                        "--band-cycle", args.band_cycle,
                                        "--initial-sweeps", str(args.initial_sweeps),
                                        "--local-sweeps", str(args.local_sweeps),
                                        "--coarse-sweeps", str(args.coarse_sweeps),
                                        "--coarse-tolerance", str(args.coarse_tolerance),
                                        "--coarse-hf32", args.coarse_hf32,
                                        "--pipeline", args.pipeline, "--skip-unchanged", args.skip_unchanged])
                results.append(dict(size=size, kind=kind, cores=cores, **result))
                args.output.write_text(json.dumps(results, indent=2))
                print(json.dumps(results[-1]), flush=True)
    print(f"PASS {len(results)} blocked numerical cases", flush=True)


if __name__ == "__main__":
    main()
