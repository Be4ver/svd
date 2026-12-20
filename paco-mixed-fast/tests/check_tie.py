#!/usr/bin/env python3
"""Compare vector and scalar sorting for deterministic repeated singular values."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from check_camodel import raw, sha, simulate


def make_tie(n, kind):
    # Signed permutation times a diagonal. All squared norms and their ties
    # are exactly representable, including across both runs of Sort32.
    row = np.arange(n)
    if kind == 'mixed':
        values = np.ldexp(np.ones(n, np.float32), -(row * 3 % 4))
    elif kind == 'equal':
        values = np.ones(n, np.float32)
    elif kind == 'reverse':
        values = np.arange(1, n + 1, dtype=np.float32) / 64
    else:
        raise ValueError(kind)
    x = np.zeros((n, n), np.float32)
    x[row, (5 * row + 3) % n] = np.where(row % 2, values, -values)
    return x, np.sort(values)[::-1]


def run(args, n, kind):
    x, expected = make_tie(n, kind)
    mode = 'finish64' if n == 64 else 'micro'
    params = [mode, n, n, int(n < 64), 1, 1]
    name = f'{kind}_{n}'
    first = None
    for label, exe in (('scalar', args.base), ('vector', args.binary)):
        with tempfile.TemporaryDirectory(prefix='svd-tie-') as d:
            data = Path(d)
            x.tofile(data / 'A_batch.bin')
            key = f'{label}_{name}'
            cfg = argparse.Namespace(binary=exe, timeout=args.timeout)
            r = simulate(cfg, data, args.out, key, params)
            state = np.fromfile(data / 'status.bin', np.int32)
            if (state.size != 8 or tuple(state[:2]) != (0x4d535644, n)
                    or state[3] != 1 or not 1 <= state[2] <= 100):
                raise ValueError(f'bad convergence in {key}')
            u = raw(data / 'Q.bin', (n, n)).astype(float)
            if n == 64:
                u = u.T
            vt = raw(data / 'Vt.bin', (n, n)).astype(float)
            sigma = raw(data / 'sigma.bin', (n,)).astype(float)
            err = dict(
                s_max=np.max(np.abs(sigma - expected) / expected),
                reconstruction=np.linalg.norm((u * sigma) @ vt - x) / np.linalg.norm(x),
                u_orth=np.linalg.norm(u.T @ u - np.eye(n)) / np.sqrt(n),
                v_orth=np.linalg.norm(vt @ vt.T - np.eye(n)) / np.sqrt(n))
            if not all(0 <= val < 5e-6 for val in err.values()):
                raise ValueError(f'bad values in {key}: {err}')
            outputs = {f: sha(data / f) for f in ('sigma.bin', 'Vt.bin', 'Q.bin', 'status.bin')}
            r.update(scope='simulator_only', binary=sha(exe), sha256=sha(data / 'A_batch.bin'),
                     outputs=outputs, metrics=err, sweeps=int(state[2]))
            if first is None:
                first = outputs
            elif outputs != first:
                raise ValueError(f'changed order in {name}')
            (args.out / (key + '.json')).write_text(json.dumps(r, allow_nan=False, indent=2) + '\n')
            print(key, r['model_ticks'], err, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ('binary', 'base', 'out'):
        p.add_argument('--' + flag, type=Path, required=True)
    p.add_argument('--orders', type=int, choices=(24, 32, 64), nargs='+', default=[24, 32, 64])
    p.add_argument('--timeout', type=int, default=5400)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for n in a.orders:
        for kind in ('mixed', 'equal', 'reverse'):
            run(a, n, kind)


if __name__ == '__main__':
    main()
