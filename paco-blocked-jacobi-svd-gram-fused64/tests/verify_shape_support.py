#!/usr/bin/env python3
"""Validate the 8192 boundary and Q modes on the real NPU.

Singular values use a full independent FP64 SVD. Matrix identities use 16
deterministic Gaussian probes to avoid cubic full-Q products on every case.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from run_npu import log_path


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def relative(actual, expected):
    return float(np.linalg.norm(actual - expected) / (np.linalg.norm(expected) or 1.))


def validate(a, out, want_q, reference):
    m, n = a.shape
    k = min(m, n)
    b = np.fromfile(out / 'B_rot.bin', np.float32).reshape(m, n).astype(float)
    s = np.fromfile(out / 'sigma.bin', np.float32).astype(float)
    v = np.fromfile(out / 'Vt.bin', np.float32).reshape(k, n).astype(float)
    assert s.shape == (k,)
    assert all(np.isfinite(x).all() for x in (b, s, v))
    assert np.all(s[:-1] >= s[1:]) and np.all(s >= 0)
    scale = float(np.abs(a).max()) or 1.
    aa, b, s, reference = a.astype(float) / scale, b / scale, s / scale, reference / scale
    spectral = reference[0] or 1.
    rng = np.random.default_rng(2026112704)
    z = rng.normal(size=(n, 16)) / np.sqrt(n)
    left = rng.normal(size=(m, 16)) / np.sqrt(m)
    err = dict(sigma=float(np.max(np.abs(s - reference)) / spectral),
               gram_action=relative(b.T @ (b @ z), aa.T @ (aa @ z)),
               energy=abs(float(np.linalg.norm(b) - np.linalg.norm(aa))) / (np.linalg.norm(aa) or 1.))
    norms2 = np.sum(b * b, axis=1)
    err['b_orth_action'] = float(np.linalg.norm(b @ (b.T @ left) - norms2[:, None] * left)
                               / (spectral ** 2 * np.linalg.norm(left)))
    active = s > s[0] * 1e-5
    if np.any(active):
        va, sa = v[active], s[active]
        r = rng.normal(size=(sum(active), 16)) / np.sqrt(sum(active))
        vr = va.T @ r
        err['vt_orth_action'] = relative(va @ vr, r)
        err['eigen_action'] = float(np.linalg.norm(aa.T @ (aa @ vr) - va.T @ (sa[:, None] ** 2 * r))
                                    / (spectral ** 2 * np.linalg.norm(r)))
    if want_q:
        q = np.fromfile(out / 'Q.bin', np.float32).reshape(m, m).astype(float)
        order = np.fromfile(out / 'Q_order.bin', np.int32)
        assert np.isfinite(q).all()
        assert order.shape == (k,) and len(set(order.tolist())) == k
        assert np.all((order >= 0) & (order < m))
        err['q_orth_action'] = relative(q @ (q.T @ left), left)
        az = aa @ z
        err['q_a_action'] = relative(q @ az, b @ z)
        err['reconstruction_action'] = relative(q[order].T @ (s[:, None] * (v @ z)), az)
    else:
        assert not (out / 'Q.bin').exists() and not (out / 'Q_order.bin').exists()
    assert all(np.isfinite(x) for x in err.values()), err
    assert err['sigma'] < 5e-5 and max(err.values()) < 2e-4, err
    return err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--exe', type=Path, required=True)
    p.add_argument('--artifacts', type=Path, required=True)
    p.add_argument('--device', type=int, default=0)
    p.add_argument('--large', action='store_true', help='include dense large direct Jacobi')
    p.add_argument('--case', action='append', help='select named cases; may repeat')
    p.add_argument('--baseline', type=Path, help='compare <=4096 outputs byte for byte')
    p.add_argument('--reference', type=Path, help='reuse FP64 reference for one case with identical input SHA256')
    args = p.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    exe = args.exe.resolve()
    # name, rows, cols, block, QR mode, extra controls, input kind
    cases = [
        ('tall8192', 8192, 128, 16, 'auto', [], 'random'),
        ('wide8192', 128, 8192, 16, 'auto', [], 'random'),
        ('odd_tall', 8191, 129, 32, 'auto', [], 'random'),
        ('odd_wide', 129, 8191, 64, 'auto', [], 'random'),
        ('above4096', 4097, 65, 16, 'auto', [], 'random'),
        ('above4096_wide', 65, 4097, 16, 'auto', [], 'random'),
        ('direct_wide', 65, 8192, 16, 'off', [], 'random'),
        ('global_pack', 65, 8192, 32, 'off', ['--no-overlap'], 'random'),
        ('split_pack', 129, 8192, 64, 'off', ['--pipeline-jobs', '1'], 'random'),
        ('one_row', 1, 8192, 16, 'auto', [], 'random'),
        ('one_col', 8192, 1, 16, 'auto', [], 'random'),
        ('zero', 8192, 65, 16, 'auto', [], 'zero'),
        ('rank_deficient', 65, 8191, 16, 'auto', [], 'rank'),
        ('regression_tall', 4096, 128, 16, 'auto', [], 'random'),
        ('regression_wide', 128, 4096, 16, 'auto', [], 'random'),
        ('regression_direct', 257, 333, 32, 'auto', [], 'random')]
    if args.large:
        cases += [('square8192', 8192, 8192, 64, 'auto', [], 'random'),
                  ('square8192_block32', 8192, 8192, 32, 'auto', [], 'random'),
                  ('square8192_block16', 8192, 8192, 16, 'auto', [], 'random'),
                  ('defaults8192', 8192, 8192, 16, 'auto', [], 'random'),
                  ('general_large', 4097, 4103, 32, 'auto', [], 'random'),
                  ('general_block16', 4101, 4097, 16, 'auto', [], 'random')]
    if args.case:
        cases = [c for c in cases if c[0] in args.case]
        assert len(cases) == len(set(args.case)), args.case
    assert not args.reference or len(cases) == 1, '--reference requires one selected case'
    results = dict(seed=2026112703, executable_sha256=sha256(exe),
                   identity_probes=16, supported_samples=[], rejected_samples=[])

    def save():
        (args.artifacts / 'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')

    references = {}
    for name, m, n, block, qr, extra, kind in cases:
        root = (args.artifacts / name).resolve()
        root.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(2026112703 + m * 17 + n)
        a = rng.normal(size=(m, n)).astype(np.float32)
        if kind == 'zero':
            a[:] = 0
        if kind == 'rank':
            a[32:] = a[:1]
        a.tofile(root / 'A_batch.bin')
        reference = references.get((m, n, kind))
        if args.reference:
            assert sha256(root / 'A_batch.bin') == sha256(args.reference.parent / 'A_batch.bin')
            reference = np.load(args.reference)
        for want_q in (False, True):
            out = root / ('q' if want_q else 'no_q')
            cmd = [str(exe), str(args.device), str(m), str(n), '1', '0', '200',
                   '--repeat', '2', '--block', str(block), '--gram-partials', '--qr', qr,
                   '--input-dir', str(root), '--output-dir', str(out), *extra]
            if name == 'defaults8192':
                cmd = [str(exe), str(args.device), str(m), str(n), '1', '--repeat', '2',
                       '--input-dir', str(root), '--output-dir', str(out)]
            if want_q:
                cmd.append('--compute-u')
            print(json.dumps(dict(start=name, compute_q=want_q, command=cmd)), flush=True)
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            log_path(root, 'q.log' if want_q else 'no_q.log').write_text(run.stdout + run.stderr, encoding='utf-8')
            assert run.returncode == 0 and '[ERROR]' not in run.stdout, run.stdout + run.stderr
            metrics = json.loads((out / 'metrics.json').read_text(encoding='utf-8'))
            expected_qr = qr == 'on' or (qr == 'auto' and max(m, n) / min(m, n) >= 2)
            assert metrics['kernel_launches_per_run'] == 1 and metrics['compute_u'] == want_q
            assert metrics['converged'] and metrics['qr_preprocess'] == expected_qr, metrics
            if reference is None:
                print(json.dumps(dict(reference_svd=name, shape=[m, n])), flush=True)
                reference = np.linalg.svd(a.astype(float), compute_uv=False)
                references[m, n, kind] = reference
                np.save(root / 'reference_sigma.npy', reference)
            errors = validate(a, out, want_q, reference)
            result = dict(case=name, rows=m, cols=n, block=block, compute_q=want_q,
                          qr=expected_qr, controls=extra, **errors,
                          ms=metrics['stream_ms'], sweeps=metrics['sweeps'])
            if args.baseline and max(m, n) <= 4096:
                baseline_out = root / ('baseline_q' if want_q else 'baseline_no_q')
                baseline_cmd = cmd.copy()
                baseline_cmd[0] = str(args.baseline.resolve())
                baseline_cmd[baseline_cmd.index('--output-dir') + 1] = str(baseline_out)
                old = subprocess.run(baseline_cmd, capture_output=True, text=True, timeout=300)
                log_path(root, 'baseline_q.log' if want_q else 'baseline_no_q.log').write_text(
                    old.stdout + old.stderr, encoding='utf-8')
                assert old.returncode == 0, old.stdout + old.stderr
                files = ['B_rot.bin', 'sigma.bin', 'Vt.bin'] + (['Q.bin', 'Q_order.bin'] if want_q else [])
                assert all(sha256(out / f) == sha256(baseline_out / f) for f in files)
                result['bitwise_equal_to_baseline'] = True
            results['supported_samples'].append(result)
            save()
            print(json.dumps(result), flush=True)

    for m, n in [(8193, 128), (128, 8193), (8193, 8193)]:
        for want_q in (False, True):
            cmd = [str(exe), str(args.device), str(m), str(n), '1',
                   '--input-dir', str(args.artifacts / 'intentionally_absent')]
            if want_q:
                cmd.append('--compute-u')
            run = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            assert run.returncode != 0 and 'unsupported shape or invalid tuning argument' in run.stderr
            results['rejected_samples'].append(dict(rows=m, cols=n, compute_q=want_q, returncode=run.returncode))
            save()
    print(json.dumps(dict(passed_samples=len(results['supported_samples']),
                          confirmed_rejections=len(results['rejected_samples']))), flush=True)


if __name__ == '__main__':
    main()
