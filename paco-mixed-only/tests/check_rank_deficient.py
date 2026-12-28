"""Regression test for the thin SVD of nonzero rank-deficient matrices."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def matrix(m, n, kind):
    """Construct in the taller orientation so the exact rank is known."""
    h, k = max(m, n), min(m, n)
    rng = np.random.default_rng(37)
    if kind == 'ones':
        a, rank = np.ones((h, k), 'f'), 1
    elif kind in ('rank1', 'rank3'):
        rank = int(kind[-1])
        a = (rng.integers(-3, 4, (h, rank)) @ rng.integers(-3, 4, (rank, k))).astype('f')
    elif kind == 'hole':
        a, rank = np.eye(h, k, dtype='f'), k - 1
        a[1, 1] = 0
    elif kind == 'tiny':
        # Exactly representable by the six-digit projection, yet below
        # the QR trigger. Check the signs and order of both directions.
        rank = k
        a = np.eye(h, k, dtype='f')
        a[1, 1], a[2, 2] = -(2.0 ** -34), 2.0 ** -40
        a = a[:, rng.permutation(k)]
    else:
        a = rng.standard_normal((h, k), dtype='f')
        rank = k // 2
        if kind == 'zeros':
            a[:, rank:] = 0
        elif kind == 'repeat':
            a[:, rank:] = a[:, np.arange(k - rank) % rank]
        elif kind == 'duplicate':
            a[:, -1] = a[:, 0]
            rank = k - 1
        else:
            raise ValueError(kind)
    return (a if m >= n else a.T.copy()), rank


def validate(a, rank, kind, d, s, u, vt):
    m, n = a.shape
    k = min(m, n)
    assert d['converged'] and all(run['stage3_converged'] for run in d['runs'])
    assert s.size == k and np.isfinite(s).all() and np.all(s >= 0) and np.all(s[1:] <= s[:-1])
    if d['algorithm'] in ('aiv_ring', 'aiv_narrow', 'aiv_vector_norm'):
        repaired = u if m > n else vt
    else:
        repaired = u if m < n else vt
    count = d['basis_completion_vectors']
    assert 0 <= count <= k and d['basis_completion_ms'] >= 0
    if repaired is None:
        assert count == 0
    elif kind in ('hole', 'zeros', 'tiny'):
        assert count > 0
    a = a.astype('d')
    norm = np.linalg.norm
    scale = norm(a)
    ref = np.linalg.svd(a, compute_uv=False)
    # Relative error of a zero singular value is undefined.
    np.testing.assert_allclose(s[:rank], ref[:rank], rtol=1e-5, atol=0)
    errors = {'zero_spectrum': norm(s[rank:]) / scale}
    if u is not None:
        errors['ou'] = norm(u.T @ u - np.eye(k)) / np.sqrt(k)
        errors['left_null'] = norm(a.T @ u[:, rank:]) / scale
    if vt is not None:
        errors['ov'] = norm(vt @ vt.T - np.eye(k)) / np.sqrt(k)
        errors['right_null'] = norm(a @ vt[rank:].T) / scale
    if u is not None and vt is not None:
        errors['res'] = norm((u * s) @ vt - a) / scale
        if kind == 'tiny':
            np.testing.assert_allclose((a @ vt.T) / s, u, atol=1e-5, rtol=1e-5)
    assert all(e < 1e-5 for e in errors.values()), (m, n, kind, errors)
    return dict(m=m, n=n, kind=kind, rank=rank, u=int(u is not None), vt=int(vt is not None),
                completed=count, completion_ms=d['basis_completion_ms'], **errors)


def run(args, work, m, n, kind, want_u=True, want_vt=True):
    a, rank = matrix(m, n, kind)
    a.tofile(work / 'A_batch.bin')
    out = work / 'out'
    k = min(m, n)
    cmd = [str(args.binary.resolve()), str(args.device), str(m), str(n), str(work), str(out),
           '--compute-u', 'on' if want_u else 'off', '--compute-vt', 'on' if want_vt else 'off',
           '--repeat', str(args.repeat)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    d = json.loads((out / 'metrics.json').read_text())
    assert len(d['runs']) == args.repeat
    assert (out / 'Q.bin').exists() == want_u and (out / 'Vt.bin').exists() == want_vt
    assert (out / 'Q_order.bin').exists() == (want_u or want_vt)
    if want_u or want_vt:
        np.testing.assert_array_equal(np.fromfile(out / 'Q_order.bin', 'i'), np.arange(k))

    def read(name):
        return np.fromfile(out / (name + '.bin'), 'f').astype('d')

    u = read('Q').reshape(m, k) if want_u else None
    vt = read('Vt').reshape(k, n) if want_vt else None
    s = read('sigma')
    result = validate(a, rank, kind, d, s, u, vt)
    print(f'PASS {m}x{n} {kind} U={int(want_u)} Vt={int(want_vt)} '
          f"completed={result['completed']}", flush=True)
    return result, s


def scan_cases():
    """Full-vector cases, matching the device sweep including both orientations."""
    for h, k in [(2, 2), (3, 3), (5, 4), (8, 8), (16, 16), (24, 24), (32, 32),
                 (33, 33), (80, 31), (64, 48), (65, 32), (128, 48), (640, 63),
                 (640, 64), (640, 65), (640, 192), (640, 320), (640, 512),
                 (640, 513), (513, 513)]:
        kinds = ['ones', 'hole', 'zeros', 'repeat', 'duplicate']
        if k >= 8:
            kinds.extend(['rank1', 'rank3', 'tiny'])
        for m, n in ([(h, k), (k, h)] if h > k else [(h, k)]):
            for kind in kinds:
                yield m, n, kind


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('binary', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=2)
    parser.add_argument('--csv', type=Path)
    parser.add_argument('--scan', action='store_true',
                        help='Also run 244 full-vector cases in separate CLI processes.')
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O to enable output checks.')
    rows = []
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        for m, n, kind in [(8, 8, 'hole'), (16, 16, 'rank1'), (24, 24, 'zeros'),
                           (32, 32, 'rank1'), (80, 31, 'ones'), (32, 65, 'zeros'),
                           (640, 63, 'rank3'), (64, 640, 'ones'), (640, 64, 'repeat'),
                           (65, 129, 'hole'), (320, 320, 'duplicate'), (640, 320, 'ones'),
                           (320, 640, 'repeat'), (640, 512, 'zeros'), (640, 513, 'ones'),
                           (513, 513, 'rank3'), (128, 48, 'tiny'), (65, 129, 'tiny')]:
            rows.append(run(args, work, m, n, kind)[0])
        for m, n in [(128, 48), (48, 128)]:
            base, ref = run(args, work, m, n, 'repeat')
            rows.append(base)
            for want_u, want_vt in ((True, False), (False, True), (False, False)):
                record, s = run(args, work, m, n, 'repeat', want_u, want_vt)
                np.testing.assert_array_equal(s, ref)
                rows.append(record)
        if args.scan:
            for case in scan_cases():
                rows.append(run(args, work, *case)[0])
    if args.csv:
        with args.csv.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)


if __name__ == '__main__':
    main()
