"""Replay adaptive plan, matched sweep and basis-backend comparisons on one device.

CSV timings are in milliseconds. Run from the project's root directory with
a Release build. The standalone CLI initializes ACL for each configuration.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from benchmark_fp16 import accuracy, stages


CASES = [
    (512, 512, 'g'), (513, 769, 'g'), (1024, 640, 'd4'), (768, 768, 'g'), (1025, 8191, 'g'),
    (1024, 1024, 'g'), (1024, 1024, 'c2'), (1024, 1024, 'c7'), (1024, 1024, 'd7'),
    (8192, 1024, 'g'), (8192, 1024, 'ortho'), (1536, 1536, 'c7'), (1536, 3072, 'g'),
    (2048, 2048, 'g'), (2048, 2048, 'c2'), (2048, 2048, 'c7'), (2048, 2048, 'flat'),
    (2048, 2048, 'cluster'), (2048, 2048, 'ortho'), (4096, 2048, 'g'), (2048, 4096, 'g'),
    (4096, 2048, 'c7'), (2048, 4096, 'd7'), (2051, 3073, 'c2'), (3072, 3072, 'g'),
    (3072, 3072, 'c7'), (3072, 3072, 'flat'), (3072, 5120, 'g'), (4096, 4096, 'g'),
    (4096, 4096, 'c7'), (4096, 4096, 'flat'), (4096, 4096, 'cluster'), (8192, 4096, 'g'),
    (4096, 8192, 'd7'), (5120, 5120, 'g'), (6144, 6144, 'g'), (6144, 8192, 'g'),
    (8192, 8192, 'g'), (8192, 8192, 'orthscaled')
]
HYBRID = {28, 30, 31, 32, 34, 35, 36, 37}


def make_input(m, n, kind, seed):
    """Round first, then obtain a reference spectrum of the actual input."""
    h, k = max(m, n), min(m, n)
    rng = np.random.default_rng(seed)
    if kind == 'g':
        return rng.standard_normal((m, n), dtype='f')
    if kind == 'orthscaled':
        x = np.ones((1, 1), 'f')
        while len(x) < k:
            x = np.block([[x, x], [x, -x]])
        x *= np.exp2(-np.floor(np.linspace(0, 23, k))).astype('f')
        return x
    if kind.startswith('d'):
        x = rng.standard_normal((h, k), dtype='f')
        x *= np.geomspace(1., 10. ** (-int(kind[1:])), k).astype('f')
        return x if m >= n else x.T.copy()

    def orth(size):
        return np.linalg.qr(rng.standard_normal((size, k)), mode='reduced')[0]

    left = orth(m)
    if kind == 'ortho':
        return left.astype('f')
    right = orth(n)
    if kind == 'flat':
        s = np.geomspace(1., 1. / 3, k)
    elif kind == 'cluster':
        s = np.where(np.arange(k) < k // 2, 1., 1e-5)
    else:
        s = np.geomspace(1., 10. ** (-int(kind[1:])), k)
    return ((left * s) @ right.T).astype('f')


def options(study, i):
    if study in ('ablation', 'matched'):
        choices = [(str(q), ['--plan', 'adaptive', '--fp16-sweeps', str(q)])
                   for q in range(5 if study == 'matched' else 2)]
        choices.append(('auto', ['--plan', 'adaptive']))
        offset = i % len(choices)
        return choices[offset:] + choices[:offset]
    choices = [('legacy', ['--plan', 'legacy']), ('adaptive', ['--plan', 'adaptive'])]
    if i in HYBRID:
        choices.append(('hybrid', ['--plan', 'adaptive', '--basis-product', 'hybrid']))
    return choices if i % 2 else choices[::-1]


def run(args, temp, i, writer, output):
    m, n, kind = CASES[i]
    k = min(m, n)
    a = make_input(m, n, kind, 7301 + i)
    a.tofile(temp / 'A_batch.bin')
    if kind == 'orthscaled':
        ref = np.sqrt(m) * np.exp2(-np.floor(np.linspace(0, 23, k)))
    else:
        ref = np.linalg.svd(a.astype('d'), compute_uv=False)
    out = temp / 'out'
    order = options(args.study, i)
    checks, hashes, by_count = {}, {}, {}
    seen = set()
    for index, (tag, flags) in enumerate(order + order[::-1]):
        cmd = [str(args.binary.resolve()), str(args.device), str(m), str(n), str(temp), str(out),
               '--repeat', str(args.samples + 1), '--compute-u', 'on', '--compute-vt', 'on', *flags]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        d = json.loads((out / 'metrics.json').read_text())
        if not d['converged'] or len(d['runs']) != args.samples + 1:
            raise RuntimeError(f'Unfinished case {i}, {tag}')
        digest = hashlib.sha256((out / 'sigma.bin').read_bytes()).hexdigest()[:16]
        if tag not in checks:
            checks[tag] = accuracy(a, ref, out)
            if not checks[tag]['finite'] or not checks[tag]['sorted']:
                raise RuntimeError(f'Invalid output at {i}, {tag}')
            hashes[tag] = digest
        if hashes[tag] != digest:
            raise RuntimeError(f'Repeated solve changed spectrum at {i}, {tag}')
        for rep, r in enumerate(d['runs'][1:], 1):
            q = r['stage1_sweeps']
            if (not r['stage3_converged'] or q > d['fp16_cap'] or
                    (tag.isdigit() and q != int(tag)) or q != d['fp16_sweeps']):
                raise RuntimeError(f'Bad sweep metadata at {i}, {tag}')
            if args.study != 'plans' and by_count.setdefault(q, digest) != digest:
                raise RuntimeError(f'Equal sweep counts gave different spectra at {i}, {tag}')
            seen.add((d['basis_steps'], d['basis_product']))
            row = dict(case=i, m=m, n=n, kind=kind, seed=7301 + i, tag=tag, order=index,
                       rep=rep, reason=d['plan_reason'], backend=d['basis_product'],
                       score=d['fp16_score'], max_cos=d['sample_max_cos'], small=d['sample_small'],
                       cap=d['fp16_cap'], sw=r['stage1_sweeps'], steps=d['basis_steps'],
                       high=r['stage3_sweeps'], **stages(r), policy=d['fp16_policy_ms'],
                       wall=r['operator_wall_ms'], complete=d['basis_completion_ms'],
                       completed=d['basis_completion_vectors'], digest=digest, **checks[tag])
            if writer is None:
                writer = csv.DictWriter(output, list(row), lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
        output.flush()
    if args.study != 'plans' and len(seen) != 1:
        raise RuntimeError(f'Projection schedule varied for case {i}')
    print('PASS', i, m, n, kind, flush=True)
    return writer


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--cases', nargs='+', type=int, default=list(range(len(CASES))))
    p.add_argument('--study', choices=['plans', 'ablation', 'matched'], default='plans',
                   help='Compare plans or hold the basis schedule fixed for 0/1 or 0..4 vs adaptive')
    p.add_argument('--samples', type=int, default=None, help='Hot samples per invocation')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.samples is None:
        args.samples = 2 if args.study == 'plans' else 1
    if args.samples < 1 or min(args.cases) < 0 or max(args.cases) >= len(CASES):
        p.error('Invalid hot sample count or case index')
    writer = None
    with tempfile.TemporaryDirectory() as temp, args.output.open('w', newline='') as output:
        for i in args.cases:
            writer = run(args, Path(temp), i, writer, output)


if __name__ == '__main__':
    main()
