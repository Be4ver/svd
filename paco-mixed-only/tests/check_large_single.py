"""Optional high-memory smoke tests. Avoid a cubic reference SVD at order 8192."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np


def trial(args, root, m, n, dense):
    k = min(m, n)
    rng = np.random.default_rng(8201)
    a = np.memmap(root / 'A_batch.bin', 'f', 'w+', shape=(m, n))
    if dense:
        rng.standard_normal(a.shape, dtype='f', out=a)
    else:
        a[:] = 0.
        np.fill_diagonal(a, 2.)
    a.flush()
    subprocess.run([args.binary.resolve(), str(args.device), str(m), str(n), root, root,
                    '--compute-u', 'on', '--compute-vt', 'on'], check=True)
    d = json.loads((root / 'metrics.json').read_text())
    assert d['converged'] and d['kernel_launches'] == 1
    s = np.fromfile(root / 'sigma.bin', 'f')
    assert s.size == k and np.all(np.diff(s) <= 0) and s[-1] >= 0
    if not dense:
        np.testing.assert_allclose(s, 2., rtol=1e-5)
    u = np.memmap(root / 'Q.bin', 'f', 'r', shape=(m, k))
    vt = np.memmap(root / 'Vt.bin', 'f', 'r', shape=(k, n))
    # Eight Gaussian probes test reconstruction and both isometries in FP64.
    x = rng.standard_normal((n, 8))
    y = rng.standard_normal((k, 8))
    norm = np.linalg.norm
    ax = a @ x
    errors = (norm(u @ (s[:, None] * (vt @ x)) - ax) / norm(ax),
              norm(u.T @ (u @ y) - y) / norm(y), norm(vt @ (vt.T @ y) - y) / norm(y))
    assert all(err < 1e-5 for err in errors), errors
    print('PASS', m, n, 'normal' if dense else 'diagonal', *errors, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary', type=Path)
    p.add_argument('--device', type=int, default=1)
    args = p.parse_args()
    if not __debug__:
        p.error('enable assertions')
    with tempfile.TemporaryDirectory() as folder:
        for case in [(8192, 8192, False), (8191, 8192, False), (8192, 8192, True)]:
            trial(args, Path(folder), *case)


if __name__ == '__main__':
    main()
