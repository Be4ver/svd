"""Compare basis multiplication backends on a single FP32 input via the release CLI."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile

import numpy as np


def trial(args, work, backend, steps):
    out = work / 'out'
    cmd = [str(args.binary.resolve()), str(args.device), str(args.rows), str(args.cols), str(work),
           str(out), '--plan', 'legacy', '--compute-u', 'on', '--compute-vt', 'on', '--basis-product', backend,
           '--repeat', str(args.samples + 1)]
    if steps:
        cmd.extend(['--basis-steps', str(steps)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    d = json.loads((out / 'metrics.json').read_text())
    if d.get('basis_product') != backend:
        raise RuntimeError(f'Expected {backend}, got {d.get("basis_product")}')
    if not d['converged'] or len(d['runs']) != args.samples + 1:
        raise RuntimeError(f'Incomplete solve for {backend}')
    for run in d['runs'][1:]:
        parts = run['projections']
        yield dict(backend=backend, steps=d['basis_steps'], total_ms=run['total_stream_ms'],
                   w_ms=sum(p['w_ms'] for p in parts), first_w_ms=parts[0]['w_ms'],
                   pack_ms=sum(p.get('pack_ms', 0) for p in parts),
                   mirror_ms=sum(p.get('mirror_ms', 0) for p in parts),
                   qr_ms=sum(p['qr_ms'] for p in parts),
                   update_ms=sum(p['update_ms'] for p in parts),
                   refresh_ms=run['refresh_ms'], high_ms=run['stage3_fp32_ms'],
                   sweeps=run['stage3_sweeps'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('binary', type=Path)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--rows', type=int, default=4096)
    p.add_argument('--cols', type=int, default=4096)
    p.add_argument('--seeds', type=int, nargs='+', default=[813, 1927, 2026])
    p.add_argument('--samples', type=int, default=2, help='Hot samples per invocation')
    p.add_argument('--steps', type=int, choices=[1, 2, 3, 4],
                   help='Also compare this count against the default schedule')
    args = p.parse_args()
    m, n = args.rows, args.cols
    k = min(m, n)
    if k < 512 or k % 128 or max(m, n) > 8192 or (k == 512 and m != n):
        p.error('Use aligned K >= 512 with a generic Jacobi seed (square if K=512).')
    if args.samples < 1:
        p.error('At least one hot sample is required.')
    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        writer = None
        for index, seed in enumerate(args.seeds):
            np.random.default_rng(seed).standard_normal((m, n), dtype='f').tofile(wd / 'A_batch.bin')
            names = ['fp32', 'rot128', 'structured-fp32']
            if index % 3 == 1:
                names[1:] = names[:0:-1]
            cases = [(name, None) for name in names]
            if args.steps:
                cases += [(name, args.steps) for name in names[::-1]]
            if index % 3 == 2:
                cases = cases[:1] + cases[:0:-1]
            samples = {}
            for seq, (name, steps) in enumerate(cases + cases[::-1]):
                for rep, result in enumerate(trial(args, wd, name, steps)):
                    row = dict(m=m, n=n, seed=seed, seq=seq, rep=rep, **result)
                    if writer is None:
                        writer = csv.DictWriter(sys.stdout, list(row), lineterminator='\n')
                        writer.writeheader()
                    writer.writerow(row)
                    samples.setdefault((name, steps), []).append(result['total_ms'])
                sys.stdout.flush()
            baseline = median(samples['fp32', None])
            for key, times in samples.items():
                name, steps = key
                print(f'{m}x{n} seed={seed} {name} steps={steps or "default"} '
                      f'{median(times):.3f} ms speedup={baseline / median(times):.4f}',
                      file=sys.stderr)


if __name__ == '__main__':
    main()
