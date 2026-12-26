"""Exercise blocked tails, output aliasing, QR, cache and pipeline resets."""
import argparse
import json
from pathlib import Path

from check_device import check, matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    cases = []
    for mode in ["off", "round", "on"]:
        for m, n, kind in [(65, 129, "random"), (257, 129, "random"),
                           (31, 33, "rank"), (33, 31, "zero")]:
            cases.append((m, n, kind, 7, True, 3, ["--block", "32", "--pipeline", mode]))
    for cores in [1, 2, 20]:
        cases.append((131, 195, "random", cores, False, 3,
                      ["--block", "32", "--pipeline", "on", "--skip-unchanged", "off"]))
    # Five pairs split 3+2 across two owners exercise both the steady state
    # and the drain. Widths 320 and 576 end in a single 64-column CO1 tile
    # after one or two full 256-column L1 transfers.
    for m, n, cores, mode, cache in [
        (513, 257, 2, "on", "on"),
        (257, 513, 1, "on", "off"),
        (321, 257, 2, "round", "off"),
        (257, 321, 7, "off", "on"),
    ]:
        cases.append((m, n, "random", cores, True, 2,
                      ["--block", "32", "--pipeline", mode, "--skip-unchanged", cache]))
    for initial in [0, 1, 2]:
        for kind in ["random", "condition10000"]:
            cases.append((128, 128, kind, 20, True, 2,
                          ["--block", "32", "--pipeline", "on", "--basis-steps", "3",
                           "--band-passes", "4", "--initial-sweeps", str(initial)]))
    for m, n, kind in [(65, 33, "random"), (33, 65, "random"),
                       (31, 33, "rank"), (33, 31, "zero")]:
        cases.append((m, n, kind, 2, True, 3, ["--block", "0"]))
    for m, n, kind, cores, refresh, repeat, options in cases:
        configuration = dict(m=m, n=n, kind=kind, cores=cores, refresh=refresh,
                             repeat=repeat, options=options)
        print(json.dumps(dict(start=configuration)), flush=True)
        result = check(args.executable.resolve(), args.device, matrix(m, n, kind, 971),
                       cores=cores, refresh=refresh, repeat=repeat, options=options)
        rows.append(dict(**configuration, **result))
        args.output.write_text(json.dumps(rows, indent=2))
        print(json.dumps(rows[-1]), flush=True)
    print(f"PASS {len(rows)} extended numerical cases", flush=True)


if __name__ == "__main__":
    main()
