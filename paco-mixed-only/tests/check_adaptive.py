"""Smoke tests for the production candidate, including exact null spaces."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from check_rank_deficient import matrix, validate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('binary', type=Path)
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--csv', type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O')
    rng = np.random.default_rng(8307)
    results = []

    def one(a, plan='adaptive', mode='-', steps='-', q='-', u=True, v=True, bad=False):
        m, n = a.shape
        k = min(m, n)
        a.tofile(wd / 'A_batch.bin')
        tags = ['on' if flag else 'off' for flag in (u, v)]
        cmd = [str(args.binary.resolve()), str(args.device), str(m), str(n), str(wd), str(out),
               '--compute-u', tags[0], '--compute-vt', tags[1], '--repeat', '2']
        for key, value in [('plan', plan), ('basis-product', mode), ('basis-steps', steps), ('fp16-sweeps', q)]:
            if value != '-':
                cmd += ['--' + key, value]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if bad:
            assert proc.returncode == 1, (cmd, proc)
            return
        assert proc.returncode == 0, (cmd, proc.stdout, proc.stderr)
        d = json.loads((out / 'metrics.json').read_text())
        assert d['converged']
        if d['algorithm'] == 'triangular_vlow':
            assert d['plan'] == ('adaptive' if plan == '-' else plan)
            assert len(d['runs']) == 2
            for r in d['runs']:
                assert r['stage3_converged']
                assert r['stage1_sweeps'] <= d['fp16_cap'] <= 4
                assert (r['stage1_fp16_ms'] > 0) == bool(r['stage1_sweeps'])
                if not d['qr_seed']:
                    assert len(r['projections']) == d['basis_steps']
                    if q.isdigit():
                        assert r['stage1_sweeps'] == int(q)
                    if steps.isdigit():
                        assert d['basis_steps'] == int(steps)
                else:
                    assert not r['stage1_sweeps'] and not d['basis_steps']
            if k % 128 and not d['qr_seed'] and d['basis_steps']:
                auto = d['plan'] == 'adaptive' and mode == '-' and k >= 1024
                assert d['basis_product'] == ('structured-fp32' if auto else 'fp32')
        for name, enabled in [('Q.bin', u), ('Vt.bin', v), ('Q_order.bin', u or v)]:
            assert (out / name).exists() == enabled
        s = np.fromfile(out / 'sigma.bin', 'f').astype('d')
        assert len(s) == k and (np.diff(s) <= 0).all() and s[-1] >= 0 and np.isfinite(s).all()
        left = np.fromfile(out / 'Q.bin', 'f').astype('d').reshape(m, k) if u else None
        right = np.fromfile(out / 'Vt.bin', 'f').astype('d').reshape(k, n) if v else None
        return d, s, left, right

    def record(a, kind, data, rank=None):
        d, s, left, right = data
        m, n = a.shape
        k = min(m, n)
        norm = np.linalg.norm
        au = av = residual = sing = null = 0.
        if left is not None:
            au = norm(left.T @ left - np.eye(k)) / np.sqrt(k)
        if right is not None:
            av = norm(right @ right.T - np.eye(k)) / np.sqrt(k)
        if left is not None and right is not None:
            residual = norm((left * s) @ right - a) / max(norm(a.astype('d')), 1e-300)
        if rank is not None:
            z = validate(a, rank, kind, d, s, left, right)
            null = max(z['left_null'], z['right_null'], z['zero_spectrum'])
        elif kind != 'zero':
            ref = np.linalg.svd(a.astype('d'), compute_uv=False)
            sing = norm(s - ref) / norm(ref)
        assert max(au, av, residual, sing, null) < 1e-5, (m, n, kind, au, av, residual, sing, null)
        results.append(dict(m=m, n=n, kind=kind, algorithm=d['algorithm'], plan=d.get('plan', '-'),
                            reason=d.get('plan_reason', '-'), backend=d.get('basis_product', '-'),
                            fp16=d.get('fp16_sweeps', 0), steps=d.get('basis_steps', 0),
                            u=int(left is not None), vt=int(right is not None),
                            residual=residual if left is not None and right is not None else '',
                            orth_u=au if left is not None else '', orth_v=av if right is not None else '',
                            spectrum=sing if rank is None and kind != 'zero' else '',
                            null_residual=null if rank is not None else ''))
        print('PASS', m, n, kind, d.get('plan_reason', '-'), flush=True)

    with tempfile.TemporaryDirectory() as name:
        wd = Path(name)
        out = wd / 'out'
        for m, n in [(1, 1), (1, 127), (7, 5), (8, 8), (16, 16), (24, 24), (32, 32),
                     (31, 511), (32, 8192), (8192, 33), (63, 1024), (64, 8192), (8192, 65),
                     (129, 129), (191, 512), (192, 4096), (319, 2048), (320, 8192), (8192, 321),
                     (511, 768), (512, 8192), (513, 1024), (1024, 512), (512, 512), (641, 799),
                     (1023, 1025), (1024, 1024), (1025, 1025)]:
            a = rng.standard_normal((m, n), dtype='f')
            val = one(a)
            record(a, 'gaussian', val)
            if min(m, n) < 512 or (min(m, n) == 512 and m != n):
                base = one(a, 'legacy')
                if val[0]['algorithm'] == base[0]['algorithm']:
                    for x, y in zip(val[1:], base[1:]):
                        np.testing.assert_array_equal(x, y)
                else:
                    # Independent Jacobi orders can select different signs
                    # and bases. Check both decompositions and their spectra.
                    record(a, 'gaussian-legacy', base)
                    assert np.linalg.norm(val[1]-base[1]) < 1e-5*np.linalg.norm(base[1])
        for m, n, kind in [(1024, 1024, 'rank1'), (1024, 1536, 'rank3'), (1536, 1024, 'zeros'),
                           (1024, 1024, 'repeat'), (1024, 1024, 'duplicate'), (640, 640, 'hole'),
                           (1024, 1024, 'tiny'), (320, 2048, 'rank3'), (8192, 64, 'zeros')]:
            a, rank = matrix(m, n, kind)
            record(a, kind, one(a), rank)
        for scale in [2.**-90, 2.**90]:
            a = rng.standard_normal((1152, 1024), dtype='f') * np.float32(scale)
            record(a, 'scaled', one(a))
        a = np.zeros((320, 512), 'f')
        record(a, 'zero', one(a))
        for n in (512, 513, 1024):
            a = np.eye(n, dtype='f')
            # Neither endpoint is one of the 16 sample centres. A direct
            # finish must detect the hidden off-diagonal correlation.
            a[0, -1] = .75
            val = one(a)
            assert val[0]['direct_after_qr'] and val[0]['basis_steps'] == 0
            assert all(not r['refresh_ms'] and not r['projections'] for r in val[0]['runs'])
            record(a, 'hidden', val)
            val = one(a, steps='1')
            assert not val[0]['direct_after_qr'] and val[0]['basis_steps'] == 1
            record(a, 'forced', val)
        a = rng.standard_normal((1024, 1280), dtype='f')
        default = one(a, plan='-')
        explicit = one(a)
        legacy = one(a, plan='legacy')
        for key in ('plan_reason', 'fp16_cap', 'basis_steps', 'basis_product'):
            assert default[0][key] == explicit[0][key], key
        for x, y in zip(default[1:], explicit[1:]):
            np.testing.assert_array_equal(x, y)
        assert legacy[0]['basis_steps'] == 3 and legacy[0]['basis_product'] == 'fp32'
        for mode in ['fp32', 'structured-fp32', 'rot128', 'hybrid']:
            val = one(a, mode=mode, steps='2', q='0')
            record(a, 'override', val)
            if mode == 'hybrid':
                assert [p['product'] for p in val[0]['runs'][0]['projections']] == ['rot128', 'structured-fp32']
        sig = None
        for u, v in [(True, True), (False, False), (True, False), (False, True)]:
            val = one(a, u=u, v=v)
            record(a, 'flags', val)
            if sig is None:
                sig = val[1]
            np.testing.assert_array_equal(sig, val[1])
        for q in ('-1', '5', 'nan'):
            one(a, q=q, bad=True)
        one(a, plan='invalid', bad=True)
        one(np.zeros((8193, 1), 'f'), bad=True)
        one(np.zeros((1, 8193), 'f'), bad=True)
        for x in (np.nan, np.inf):
            a[0, 1] = x
            one(a, bad=True)
    if args.csv:
        with args.csv.open('w', newline='') as f:
            w = csv.DictWriter(f, list(results[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(results)
    print('PASS', len(results), 'cases and 8 invalid inputs')


if __name__ == '__main__':
    main()
