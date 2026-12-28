"""Device regression tests. Only the Python test process needs NumPy."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def matrix(m, n, condition):
    rng = np.random.default_rng(37)
    if not condition:
        return rng.standard_normal((m, n), dtype=np.float32)
    k = min(m, n)
    left = np.linalg.qr(rng.standard_normal((m, k)))[0]
    right = np.linalg.qr(rng.standard_normal((n, k)))[0]
    return ((left * np.geomspace(1., 1. / condition, k)) @ right.T).astype('f')


def check(args, work, m, n, *, condition=0, u=True, vt=True, zero=False):
    k, length = min(m, n), max(m, n)
    a = np.zeros((m, n), 'f') if zero else matrix(m, n, condition)
    a.tofile(work / 'A_batch.bin')
    out = work / 'results'  # Reuse to catch stale files after disabling an output.
    cmd = [str(args.binary.resolve()), str(args.device), str(m), str(n), str(work), str(out),
           '--compute-u', 'on' if u else 'off', '--compute-vt', 'on' if vt else 'off',
           '--repeat', str(args.repeat)]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    d = json.loads((out / 'metrics.json').read_text())
    assert d['converged']
    if zero:
        assert d['algorithm'] == 'zero' and not d['stream_ms']
    elif d['algorithm'] in ('aiv_vector_norm', 'aiv_ring', 'aiv_narrow'):
        assert d['logical_k'] == d['working_k'] == k <= 32 and d['kernel_launches'] == 1
        assert len(d['runs']) == len(d['stream_ms']) == args.repeat
        assert all(run['stage3_converged'] for run in d['runs'])
        assert all(t > 0 for t in d['stream_ms'])
    else:
        active = m != n and k <= 512 and (k >= 32 or (max(m, n) > 64 and k >= 2))
        micro = active and k <= 64 and length > 64
        width = 64 if micro else k
        assert d['logical_k'] == k and d['working_k'] == width
        assert d['micro_finish'] == micro
        assert d['qr_seed'] == d['direct_factor'] == active
        assert d['packed_projection'] == (active and width % 32 == 0)
        assert d['band_passes'] == (4 if k >= 320 or (active and k >= 192) else 0)
        assert len(d['runs']) == len(d['stream_ms']) == args.repeat
        for run in d['runs']:
            assert run['stage3_sweeps'] > d['band_passes']
            if active:
                assert run['stage1_sweeps'] == 0 and len(run['projections']) == 1
            if k < width:
                assert run['guarded_qr_status'] == 0
    s = np.fromfile(out / 'sigma.bin', 'f').astype('d')
    assert s.size == k and np.isfinite(s).all() and np.all(s >= 0) and np.all(s[:-1] >= s[1:])
    assert (out / 'Q.bin').exists() == u and (out / 'Vt.bin').exists() == vt
    assert (out / 'Q_order.bin').exists() == (u or vt)
    if u or vt:
        np.testing.assert_array_equal(np.fromfile(out / 'Q_order.bin', 'i'), np.arange(k))
    a = a.astype('d')
    # Compare to the actual rounded input, including for geometric spectra.
    ref = np.linalg.svd(a, compute_uv=False)
    np.testing.assert_allclose(s, ref, rtol=1e-5, atol=0)
    errors = []
    if u:
        left = np.fromfile(out / 'Q.bin', 'f').reshape(m, k).astype('d')
        errors.append(np.linalg.norm(left.T @ left - np.eye(k)) / np.sqrt(k))
    if vt:
        right = np.fromfile(out / 'Vt.bin', 'f').reshape(k, n).astype('d')
        errors.append(np.linalg.norm(right @ right.T - np.eye(k)) / np.sqrt(k))
    if u and vt:
        errors.append(np.linalg.norm((left * s) @ right - a) / (np.linalg.norm(a) or 1.))
    assert all(e < 1e-5 for e in errors), (m, n, errors)
    print(f'PASS {m}x{n} U={int(u)} Vt={int(vt)} max_error={max(errors, default=0.):.3g}',
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('binary', type=Path)
    parser.add_argument('--device', type=int, default=0)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O to enable output checks.')
    with tempfile.TemporaryDirectory() as name:
        wd = Path(name)
        for rows, cols in [(1, 8192), (4096, 3), (71, 31), (64, 48), (65, 32), (4096, 48), (63, 1025), (4096, 64),
                           (64, 64), (129, 65), (511, 191), (192, 513), (1025, 319), (4096, 320),
                           (321, 1027), (320, 320), (1024, 512), (800, 513)]:
            check(args, wd, rows, cols, condition=1e7 if min(rows, cols) in (48, 63, 320) else 0)
        check(args, wd, 128, 63, vt=False)
        check(args, wd, 48, 320, u=False)
        check(args, wd, 4096, 321, u=False, vt=False)
        check(args, wd, 48, 128, zero=True)
