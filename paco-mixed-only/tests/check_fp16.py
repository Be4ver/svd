"""Exercise sweep selection, paths without a seed, and rank-deficient output."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_rank_deficient import matrix, validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--device', type=int, default=0)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O to enable checks.')

    def solve(a, setting, *options, invalid=False):
        m, n = a.shape
        k = min(m, n)
        out = work / 'out'
        a.tofile(work / 'A_batch.bin')
        cmd = [str(args.binary.resolve()), str(args.device), str(m), str(n), str(work), str(out),
               '--plan', 'legacy', '--compute-u', 'on', '--compute-vt', 'on', *options]
        if setting is not None:
            cmd.extend(['--fp16-sweeps', str(setting)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if invalid:
            assert proc.returncode == 1, (cmd, proc)
            return
        assert proc.returncode == 0, (cmd, proc.stderr, proc.stdout)
        d = json.loads((out / 'metrics.json').read_text())
        assert d['converged']

        def read(name):
            return np.fromfile(out / (name + '.bin'), 'f').astype('d')

        s, u, vt = read('sigma'), read('Q').reshape(m, k), read('Vt').reshape(k, n)
        assert np.all(np.diff(s) <= 0) and s[-1] >= 0
        if d['algorithm'] == 'triangular_vlow':
            run = d['runs'][0]
            q = d['fp16_sweeps']
            assert d['fp16_mode'] == ('default' if setting is None else 'auto' if setting == 'auto' else 'fixed')
            assert run['stage1_sweeps'] == q
            assert (run['stage1_fp16_ms'] > 0) == bool(q)
            assert run['stage3_converged']
            if setting != 'auto':
                assert d['fp16_policy_ms'] == 0 and d['fp16_score'] == -1
            if d['qr_seed'] or not q:
                assert not q and run['stage1_active_pairs'] == 0
        print('PASS', m, n, setting, d.get('fp16_sweeps', '-'), *options, flush=True)
        return d, s, u, vt

    def equal(x, y):
        for a, b in zip(x[1:], y[1:]):
            np.testing.assert_array_equal(a, b)

    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        rng = np.random.default_rng(445)
        a = rng.standard_normal((1024, 1024), dtype='f')
        for setting in [-1, 5, '1.5', 'off']:
            solve(a, setting, invalid=True)
        baseline = solve(a, None)
        fixed = [solve(a, i) for i in range(5)]
        for i, (d, s, u, vt) in enumerate(fixed):
            assert d['fp16_sweeps'] == i and d['basis_steps'] == 3
            assert np.linalg.norm((u * s) @ vt - a) / np.linalg.norm(a) < 1e-5
        equal(baseline, fixed[1])
        equal(solve(a, 'auto'), fixed[0])
        for options in [('--basis-steps', '2'), ('--basis-product', 'rot128')]:
            equal(solve(a, 'auto', *options), solve(a, None, *options))
        for m, n in [(2048, 2048), (2048, 3072), (3072, 2048)]:
            x = rng.standard_normal((m, n), dtype='f')
            trial = solve(x, 'auto')
            d = trial[0]
            assert d['fp16_score'] >= 0 and d['fp16_policy_ms'] >= 0
            equal(trial, solve(x, d['fp16_sweeps']))
        for shape in [(1024, 320), (64, 1024), (32, 32)]:
            x = rng.standard_normal(shape, dtype='f')
            equal(solve(x, None), solve(x, 4))
        z = solve(np.zeros((1024, 1024), 'f'), 'auto')
        assert z[0]['algorithm'] == 'zero' and not z[1].any()
        for m, n, kind, setting in [(1024, 1024, 'hole', 0), (1024, 1536, 'zeros', 'auto'),
                                   (1536, 1024, 'rank3', 2)]:
            x, rank = matrix(m, n, kind)
            validate(x, rank, kind, *solve(x, setting))


if __name__ == '__main__':
    main()
