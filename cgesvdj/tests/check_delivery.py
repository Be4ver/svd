"""Validate coarse HF32, QR elision, tails and repeated solves together."""
import argparse
import json
from pathlib import Path

from check_device import check, matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    cases = [
        (64, 64, "random", 20, 1, "on", "on"),
        (128, 128, "condition10000", 20, 2, "round", "on"),
        (131, 195, "random", 20, 3, "on", "on"),
        (195, 131, "condition10000", 20, 2, "on", "off"),
        (33, 31, "zero", 20, 1, "off", "on"),
        (128, 128, "rank", 20, 3, "on", "on"),
        (65, 129, "random", 1, 0, "on", "on"),
        (257, 129, "random", 7, 0, "off", "off"),
    ]
    for initial in [0, 1]:
        for m, n, kind, cores, basis, mode, cache in cases:
            options = ["--block", "32", "--pipeline", mode,
                       "--skip-unchanged", cache, "--coarse-sweeps", "2",
                       "--coarse-hf32", "on", "--basis-steps", str(basis),
                       "--initial-sweeps", str(initial), "--band-passes", "5",
                       "--band-cycle", "on", "--tolerance", "2e-6"]
            configuration = dict(initial=initial, m=m, n=n, kind=kind,
                                 cores=cores, basis=basis, mode=mode, cache=cache)
            print("START", configuration, flush=True)
            result = check(args.executable.resolve(), args.device,
                           matrix(m, n, kind, 1973), cores=cores, repeat=3,
                           options=options)
            rows.append(dict(**configuration, **result))
            args.output.write_text(json.dumps(rows, indent=2))
    print(f"PASS {len(rows)} delivery cases", flush=True)


if __name__ == "__main__":
    main()
