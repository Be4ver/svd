"""Compare two release executables on identical FP32 inputs, one process at a time."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np


def measure(binary, args, work, k):
    dst = work / 'out'
    command = [str(binary.resolve()), str(args.device), str(args.rows), str(k), str(work), str(dst),
               '--compute-u', 'on', '--compute-vt', 'on', '--repeat', str(args.samples + 1)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    metrics = json.loads((dst / 'metrics.json').read_text())
    times = metrics['stream_ms'][1:]
    if not metrics['converged'] or len(times) != args.samples or min(times) <= 0:
        raise RuntimeError(f'invalid run for {binary} at K={k}')
    return times


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('old', type=Path)
    parser.add_argument('new', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--rows', type=int, default=4096)
    parser.add_argument('--widths', type=int, nargs='+', default=[48, 63, 64, 319, 320, 321])
    parser.add_argument('--samples', type=int, default=10)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['m', 'n', 'seed', 'old_ms', 'new_ms', 'speedup', 'old_samples', 'new_samples'])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for i, k in enumerate(args.widths):
            x = np.random.default_rng(37).standard_normal((args.rows, k), dtype='f')
            x.tofile(work / 'A_batch.bin')
            binaries = [args.old, args.new]
            if i % 2:
                binaries.reverse()
            results = {exe: measure(exe, args, work, k) for exe in binaries}
            before, after = results[args.old], results[args.new]
            writer.writerow([args.rows, k, 37, median(before), median(after), median(before)/median(after),
                             ' '.join(map(str, before)), ' '.join(map(str, after))])
            sys.stdout.flush()


if __name__ == '__main__':
    main()
