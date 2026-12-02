#!/usr/bin/env python3
"""Compare QR terminal-panel and compact R paths with the saved full-work QR."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from run_rectangular_qr import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--case', action='append', help='select case name; may repeat')
    parser.add_argument('--artifacts', type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(20261126)
    cases = [(f'k{k}', 1, k + 129, k) for k in (1, 63, 64, 65, 127, 128, 129, 193, 256)]
    cases += [('chunks', 15, 4096, 17), ('windows', 17, 257, 65), ('square', 2, 65, 65)]
    if args.large:
        cases = [('large', 1, 4096, 128)]
    if args.case:
        cases = [case for case in cases if case[0] in args.case]
        assert cases, args.case
    results = []
    for name, batch, m, n in cases:
        a = rng.normal(size=(batch, m, n)).astype(np.float32)
        for wide in (False, True):
            if m == n and wide:
                continue
            matrix = a.transpose(0, 2, 1).copy() if wide else a
            root = args.artifacts / (name + ('_wide' if wide else '_tall'))
            root.mkdir(parents=True, exist_ok=True)
            matrix.tofile(root / 'A_batch.bin')
            for compute_u in (False, True):
                # Full 4096-square Q for 15 matrices is covered separately by
                # the batch1 large case; this case stresses QR chunk ownership.
                if name == 'chunks' and compute_u:
                    continue
                outputs = []
                for label, exe in (('baseline', args.baseline), ('candidate', args.exe)):
                    out = root / f'{label}_u{int(compute_u)}'
                    cmd = [str(exe.resolve()), str(args.device), str(matrix.shape[1]),
                           str(matrix.shape[2]), str(batch), '0', '100', '--qr', 'on',
                           '--block', '16', '--repeat', '3', '--input-dir', str(root.resolve()),
                           '--output-dir', str(out.resolve())]
                    if compute_u:
                        cmd.append('--compute-u')
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
                    (root / f'{label}_u{int(compute_u)}.log').write_text(proc.stdout + proc.stderr)
                    assert proc.returncode == 0 and '[ERROR]' not in proc.stdout, proc.stdout + proc.stderr
                    outputs.append(out)
                files = ['B_rot.bin', 'sigma.bin', 'Vt.bin']
                if compute_u:
                    files += ['Q.bin', 'Q_order.bin']
                hashes = {}
                for file in files:
                    hashes[file] = [hashlib.sha256((out / file).read_bytes()).hexdigest() for out in outputs]
                    assert hashes[file][0] == hashes[file][1], (root.name, compute_u, file)
                result = dict(case=root.name, compute_u=compute_u, bitwise_equal=True,
                              hashes=hashes, **check(matrix, outputs[1], compute_u))
                results.append(result)
                (args.artifacts / 'results.json').write_text(json.dumps(results, indent=2))
                print(json.dumps(result), flush=True)
    print(f'{len(results)} QR tail cases passed with byte-identical outputs', flush=True)


if __name__ == '__main__':
    main()
