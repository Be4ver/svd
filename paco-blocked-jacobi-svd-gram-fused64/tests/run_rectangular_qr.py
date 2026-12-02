#!/usr/bin/env python3
"""Independent numerical and routing checks for rectangular QR -> Jacobi SVD."""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np


def check(a, out, compute_u, expected_qr=True):
    batch, m, n = a.shape
    k = min(m, n)
    s = np.fromfile(out / 'sigma.bin', np.float32).reshape(batch, k).astype(float)
    v = np.fromfile(out / 'Vt.bin', np.float32).reshape(batch, k, n).astype(float)
    b = np.fromfile(out / 'B_rot.bin', np.float32).reshape(a.shape).astype(float)
    metrics = json.loads((out / 'metrics.json').read_text())
    assert metrics['qr_preprocess'] == expected_qr, metrics
    assert metrics['jacobi_rows'] == (k if expected_qr else m), metrics
    assert (metrics['rows'], metrics['cols']) == (m, n)
    err = dict(sigma=0., gram=0., reconstruction=0., q_orth=0., vt_orth=0., b_orth=0., eigen=0.)
    if compute_u:
        q = np.fromfile(out / 'Q.bin', np.float32).reshape(batch, m, m).astype(float)
        order = np.fromfile(out / 'Q_order.bin', np.int32).reshape(batch, k)
    else:
        assert not (out / 'Q.bin').exists() and not (out / 'Q_order.bin').exists()
    assert all(np.isfinite(x).all() for x in (s, v, b)), "nonfinite output"
    if compute_u: assert np.isfinite(q).all(), "nonfinite Q"
    for idx, ai in enumerate(a.astype(float)):
        scale = np.max(np.abs(ai)) or 1.
        aa, bb, ss = ai / scale, b[idx] / scale, s[idx] / scale
        ref = np.linalg.svd(aa, compute_uv=False)
        err['sigma'] = max(err['sigma'], np.max(np.abs(ss-ref)) / (ref[0] or 1.))
        err['gram'] = max(err['gram'], np.linalg.norm(bb.T@bb-aa.T@aa) / (np.linalg.norm(aa.T@aa) or 1.))
        bg=bb@bb.T
        err['b_orth']=max(err['b_orth'], np.max(np.abs(bg-np.diag(np.diag(bg)))) / (ref[0]**2 or 1.))
        active = ss > (ss[0] if k else 0.) * 1e-5
        if np.any(active):
            vv = v[idx, active]
            residual=aa.T@(aa@vv.T)-vv.T*(ss[active]**2)
            err['eigen']=max(err['eigen'], np.linalg.norm(residual,ord=2)/(ref[0]**2 or 1.))
            err['vt_orth'] = max(err['vt_orth'], np.max(np.abs(vv@vv.T-np.eye(sum(active)))))
        if compute_u:
            qi, oi = q[idx], order[idx]
            assert np.all((oi >= 0) & (oi < m)) and len(set(oi)) == k
            err['q_orth'] = max(err['q_orth'], np.max(np.abs(qi@qi.T-np.eye(m))))
            err['reconstruction'] = max(err['reconstruction'], np.linalg.norm(aa-(qi[oi].T*ss)@v[idx])/(np.linalg.norm(aa) or 1.), np.linalg.norm(bb-qi@aa)/(np.linalg.norm(aa) or 1.))
    assert all(np.isfinite(x).all() for x in (s, v, b)), err
    assert metrics['converged'], metrics
    assert max(err.values()) < 2e-3, err
    return {**err, 'ms': metrics['stream_ms'], 'sweeps': metrics['sweeps']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--block', type=int, choices=(16, 32, 64), default=32)
    p.add_argument('--artifacts', type=Path, default=Path('artifacts/rectangular-qr'))
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--large', action='store_true')
    p.add_argument('--case')
    args = p.parse_args()
    rng = np.random.default_rng(20261125)
    cases = [('tall', (2, 257, 33), 'random'), ('wide', (2, 33, 257), 'random')]
    if not args.smoke:
        cases += [('windows', (17, 129, 17), 'random'), ('zero', (2, 129, 17), 'zero'),
                  ('rank', (2, 17, 129), 'rank'), ('scaled', (5, 257, 33), 'scaled'),
                  ('column', (3, 129, 1), 'random'), ('row', (3, 1, 129), 'random'),
                  ('tall_multi_panel', (1, 513, 129), 'random'),
                  ('wide_multi_panel', (1, 129, 513), 'random')]
    if args.large:
        cases = [('tall4096', (1, 4096, 128), 'random'), ('wide4096', (1, 128, 4096), 'random')]
    results = []
    for name, shape, kind in cases:
        if args.case and name != args.case:
            continue
        a = rng.normal(size=shape).astype(np.float32)
        if kind == 'zero': a[:] = 0
        if kind == 'rank': a[:, 8:] = a[:, :1]
        if kind == 'scaled': a *= np.array([1e-38, 1e-20, 1, 1e20, 1e30], np.float32)[:, None, None]
        root = args.artifacts / name
        root.mkdir(parents=True, exist_ok=True)
        a.tofile(root / 'A_batch.bin')
        for compute_u in (False, True):
            out = root / ('u' if compute_u else 'sv')
            cmd = [str(args.exe.resolve()), str(args.device), str(shape[1]), str(shape[2]), str(shape[0]),
                   '0', '40', '--block', str(args.block), '--qr', 'on', '--repeat', '2',
                   '--input-dir', str(root.resolve()), '--output-dir', str(out.resolve())]
            if compute_u: cmd += ['--compute-u']
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
            (root / ('u.log' if compute_u else 'sv.log')).write_text(run.stdout + run.stderr)
            assert run.returncode == 0, run.stdout + run.stderr
            assert '[ERROR]' not in run.stdout and 'RegisterAscendBinary' not in run.stdout, run.stdout
            result = {'case': name, 'compute_u': compute_u, **check(a, out, compute_u)}
            results.append(result)
            print(json.dumps(result), flush=True)
            (args.artifacts / 'results.json').write_text(json.dumps(results, indent=2))
    assert results, 'no matching cases'


if __name__ == '__main__':
    main()
