"""Check small SVD dispatch and device input policy against NumPy."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_rank_deficient import matrix, validate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('--device', type=int, default=1)
    p.add_argument('--all', action='store_true', help='Run all 1024 small shapes.')
    args = p.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O')
    rng = np.random.default_rng(1024)
    worst = np.zeros(3)

    def solve(a, *options, u=True, vt=True, invalid=False):
        m, n = a.shape
        k, h = min(m, n), max(m, n)
        a.tofile(wd / 'A_batch.bin')
        cmd = [str(args.binary.resolve()), str(args.device), str(m), str(n), str(wd), str(out),
               '--compute-u', 'on' if u else 'off', '--compute-vt', 'on' if vt else 'off',
               '--repeat', '2', *options]
        rc = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
        if invalid:
            assert rc == 1, (m, n, rc)
            return
        assert rc == 0, (m, n, rc)
        d = json.loads((out / 'metrics.json').read_text())
        assert d['converged'] and d['kernel_launches'] == 1
        if d['algorithm'] != 'zero':
            assert d['launch_ms'] > 0 and len(d['runs']) == 2
            assert all(t > 0 for t in d['stream_ms'])
        if h <= 32 or k == 1 or d['algorithm'].startswith('aiv_'):
            assert 'prepare_ms' not in d and d['logical_k'] == k
            if k == 1:
                assert d['algorithm'] == 'aiv_vector_norm' and d['working_k'] == 1
            elif d['algorithm'] == 'aiv_givens_compensated':
                assert h <= 32 and d['working_k'] == (h+7)//8*8
            else:
                assert d['algorithm'] in ('aiv_ring', 'aiv_narrow') and d['working_k'] == k <= 32
            assert len(d['stream_ms']) == 2
        else:
            assert d['stream_includes_prepare']
            assert d['prepare_ms'] > 0 and d['prepare_lane0_ticks']['scan'] > 0
        for name, enabled in [('Q', u), ('Vt', vt), ('Q_order', u or vt)]:
            assert (out / (name+'.bin')).exists() == enabled

        def read(name):
            return np.fromfile(out / (name+'.bin'), 'f').astype('d')
        s = read('sigma')
        assert len(s) == k and np.all(np.diff(s) <= 0) and s[-1] >= 0
        return (d, s, read('Q').reshape(m, k) if u else None,
                read('Vt').reshape(k, n) if vt else None)

    def check(a):
        d, s, u, vt = solve(a)
        a = a.astype('d')
        norm = np.linalg.norm
        k = len(s)
        errors = [norm((u*s) @ vt-a)/(norm(a) or 1.), norm(u.T@u-np.eye(k))/np.sqrt(k),
                  norm(vt@vt.T-np.eye(k))/np.sqrt(k)]
        assert max(errors) < 1e-5, (a.shape, errors)
        worst[:] = np.maximum(worst, errors)
        return d

    with tempfile.TemporaryDirectory() as tmp:
        wd, out = Path(tmp), Path(tmp) / 'out'
        shapes = [(1, 1), (8, 1), (1, 9), (5, 7), (15, 4), (11, 16), (17, 9), (13, 21),
                  (24, 23), (25, 17), (31, 31), (32, 29), (29, 32), (32, 32)]
        if args.all:
            shapes = [(m, n) for m in range(1, 33) for n in range(1, 33)]
        for shape in shapes:
            check(rng.standard_normal(shape, dtype='f'))
        print('PASS', len(shapes), 'small shapes, max residual / U / Vt', worst, flush=True)
        for m, n in [(24, 24), (29, 31), (31, 29), (7, 5), (12, 16), (23, 19)]:
            for kind in ('ones', 'zeros', 'repeat', 'tiny', 'hole', 'rank1'):
                a, r = matrix(m, n, kind)
                validate(a, r, kind, *solve(a))
        for shape in [(1, 32), (31, 17), (17, 31), (127, 35), (39, 127)]:
            m, n = shape
            k = min(shape)
            _, s, u, vt = solve(np.zeros(shape, 'f'))
            assert not s.any()
            np.testing.assert_array_equal(u, np.eye(m, k))
            np.testing.assert_array_equal(vt, np.eye(k, n))
            a = rng.standard_normal(shape, dtype='f')
            _, s, u, vt = solve(a)
            for left, right in [(True, False), (False, True), (False, False)]:
                _, t, x, y = solve(a, u=left, vt=right)
                np.testing.assert_array_equal(t, s)
                if left:
                    np.testing.assert_array_equal(x, u)
                if right:
                    np.testing.assert_array_equal(y, vt)
            for bad in (np.inf, -np.inf, np.nan):
                a[-1, -1] = bad
                solve(a, invalid=True)
        print('PASS rank, zero, output flags and nonfinite checks', flush=True)

        for shape in [(32, 33), (33, 32), (1, 127), (8192, 33), (47, 4097)]:
            check(rng.standard_normal(shape, dtype='f'))
        for shape in [(23, 17), (31, 16), (513, 677), (677, 513), (1024, 1024)]:
            a = rng.standard_normal(shape, dtype='f')
            for power in (-90, 90):
                d = check(np.ldexp(a, power))
                if max(shape) <= 32:
                    continue
                h, k = max(shape), min(shape)
                cols = (2*np.arange(16)+1)*k//32
                sample = (a if shape[0] == h else a.T)[:, cols].astype('d')
                sample /= np.linalg.norm(sample, axis=0)
                rho = (sample.T @ sample)[np.triu_indices(16, 1)]
                np.testing.assert_allclose(d['fp16_score'], k*np.mean(rho**2), rtol=2e-5)
                np.testing.assert_allclose(d['sample_max_cos'], max(abs(rho)), rtol=2e-5)
                assert d['sample_small'] == 0 and d['fp16_policy_ms'] == 0
        for reason in ('nearly-orthogonal', 'concentrated', 'graded-or-dependent'):
            a = np.eye(512, dtype='f')
            if reason == 'concentrated':
                a[0, :] = 1
            if reason == 'graded-or-dependent':
                a[:, 16:144:32] *= 2.**-10
            d = check(a)
            assert d['plan_reason'] == reason and d['fp16_cap'] == 0, (reason, d['plan_reason'])
        print('PASS padding, scaling, sample correlations and policy branches')


if __name__ == '__main__':
    main()
