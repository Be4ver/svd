"""CLI error paths, stale outputs and vector output switches."""
import argparse
import itertools
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("executable", type=Path)
    parser.add_argument("--device", type=int, default=1)
    args = parser.parse_args()
    executable = str(args.executable.resolve())
    with tempfile.TemporaryDirectory(prefix="cgesvdj-cli-") as tmp:
        root = Path(tmp)
        inp, out = root / "input", root / "result"
        inp.mkdir()
        a = (np.arange(35).reshape(5, 7) / 19 + 1j * np.eye(5, 7)).astype(np.complex64)
        a.tofile(inp / "A_batch.bin")
        base = [executable, str(args.device), "5", "7", str(inp), str(out)]

        def run(command, expected):
            result = subprocess.run(command, capture_output=True, text=True, timeout=90)
            assert result.returncode == expected, (command, result.returncode, result.stdout, result.stderr)
            return result

        for want_u, want_v in itertools.product([True, False], repeat=2):
            run(base + ["--compute-u", "on" if want_u else "off",
                        "--compute-vh", "on" if want_v else "off"], 0)
            assert (out / "U.bin").exists() == want_u
            assert (out / "Vh.bin").exists() == want_v
            assert (out / "sigma.bin").stat().st_size == 5 * 4
            assert json.loads((out / "metrics.json").read_text())["converged"]
        run(base + ["--max-sweeps", "0"], 2)
        assert json.loads((out / "metrics.json").read_text())["sweeps"] == 0
        for key, value in [("--cores", "0"), ("--cores", "21"), ("--repeat", "0"),
                           ("--max-sweeps", "-1"), ("--tolerance", "nan"),
                           ("--tolerance", "0"), ("--tolerance", "1"),
                           ("--weak-relative", "inf"), ("--refresh", "yes"),
                           ("--compute-u", "maybe"), ("--unknown", "1")]:
            run(base + [key, value], 1)
        run(base + ["--cores"], 1)
        for dims in [("0", "7"), ("5", "8193"), ("5x", "7")]:
            command = base.copy()
            command[2:4] = dims
            run(command, 1)
        command = base.copy()
        command[5] = str(inp)
        run(command, 1)
        for value in [np.nan, np.inf, -np.inf, 1j * np.inf]:
            bad = a.copy()
            bad[0, 0] = value
            bad.tofile(inp / "A_batch.bin")
            run(base, 1)
        (inp / "A_batch.bin").write_bytes(b"abc")
        run(base, 1)
        (inp / "A_batch.bin").unlink()
        run(base, 1)
        np.full((1, 2), np.finfo(np.float32).max, dtype=np.complex64).tofile(inp / "A_batch.bin")
        overflow = base.copy()
        overflow[2:4] = ["1", "2"]
        run(overflow, 1)
    print("PASS CLI output combinations, nonconvergence, malformed inputs and arguments")


if __name__ == "__main__":
    main()
