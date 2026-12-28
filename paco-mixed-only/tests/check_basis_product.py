"""Device checks for the triangular and symmetric basis products."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from check_rectangular import matrix
from check_rank_deficient import matrix as deficient, validate


def solve(args, work, a, mode, steps=None, u=True, vt=True):
    m, n = a.shape
    k = min(m, n)
    out = work / 'out'
    a.tofile(work / 'A_batch.bin')
    command = [str(args.binary.resolve()), str(args.device), str(m), str(n), str(work), str(out),
               '--plan', 'legacy', '--compute-u', 'on' if u else 'off', '--compute-vt', 'on' if vt else 'off',
               '--repeat', '2', '--basis-product', mode]
    if steps is not None:
        command += ['--basis-steps', str(steps)]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    d = json.loads((out / 'metrics.json').read_text())
    active = m != n and k <= 512 and (k >= 32 or (max(m, n) > 64 and k >= 2))
    backend = 'none' if active else ('fp32' if k < 512 or k % 128 else mode)
    count = steps or (1 if k < 512 else 3 if k < 2048 or k == 8192 else 4)
    assert d['basis_requested'] == mode and d['basis_product'] == backend
    assert d['basis_steps'] == (0 if active else count)
    assert d['converged'] and len(d['runs']) == 2
    for record in d['runs']:
        products = record['projections']
        if active:
            assert len(products) == 1 and products[0]['w_ms'] == 0
            continue
        assert len(products) == count
        for i, p in enumerate(products):
            if backend == 'fp32':
                assert 'pack_ms' not in p
                continue
            assert (p['pack_ms'] > 0) == (mode == 'rot128')
            assert p['cube_ms'] > 0 and (p['mirror_ms'] > 0) == (i > 0)
            parts = sum(p[x] for x in ('pack_ms', 'cube_ms', 'mirror_ms'))
            assert abs(parts - p['w_ms']) < .001
    assert (out / 'Q.bin').exists() == u and (out / 'Vt.bin').exists() == vt

    def read(name):
        return np.fromfile(out / (name + '.bin'), 'f').astype('d')

    return d, read('sigma'), read('Q').reshape(m, k) if u else None, read('Vt').reshape(k, n) if vt else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('binary', type=Path)
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--csv', type=Path)
    args = ap.parse_args()
    if not __debug__:
        raise SystemExit('Enable assertions by running Python without -O.')
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for m, n, kind, mode, steps in [
                (640, 320, 'dense', 'rot128', None), (512, 640, 'dense', 'rot128', None),
                (800, 513, 'dense', 'rot128', None), (512, 512, 'repeat', 'rot128', 1),
                (640, 640, 'dense', 'rot128', None), (896, 768, 'rank3', 'rot128', None),
                (640, 896, 'hole', 'structured-fp32', 2), (1024, 1024, 'geom', 'rot128', 3),
                (1024, 1024, 'geom', 'structured-fp32', 4), (1152, 1280, 'geom', 'rot128', 2),
                (2048, 2048, 'geom', 'rot128', 1), (2048, 2048, 'geom', 'rot128', 4)]:
            if kind in ('dense', 'geom'):
                a, rank = matrix(m, n, 1e7 if kind == 'geom' else 0), min(m, n)
            else:
                a, rank = deficient(m, n, kind)
            d, s, u, vt = solve(args, work, a, mode, steps)
            rec = validate(a, rank, kind, d, s, u, vt)
            rec.update(request=mode, actual=d['basis_product'], steps=d['basis_steps'],
                       max_srel=float(np.max(np.abs(s[:rank] / np.linalg.svd(
                           a.astype('d'), compute_uv=False)[:rank] - 1))))
            rows.append(rec)
            print(f"PASS {m}x{n} {kind} {rec['actual']} steps={rec['steps']} "
                  f"res={rec['res']:.3g} max_srel={rec['max_srel']:.3g}", flush=True)
        a = matrix(640, 896, 0)
        ref = None
        for u, vt in [(True, True), (False, True), (True, False), (False, False)]:
            d, s, *_ = solve(args, work, a, 'rot128', None, u, vt)
            if ref is None:
                ref = s
            np.testing.assert_array_equal(s, ref)
            print(f'PASS 640x896 flags U={int(u)} Vt={int(vt)}', flush=True)
    if args.csv:
        with args.csv.open('w', newline='') as f:
            w = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


if __name__ == '__main__':
    main()
