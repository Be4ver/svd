"""Check orthogonal, clustered, rank-deficient and scaled inputs in a shared panel."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fp64 import validate
import paired


def inputs(n, batch):
    rng = np.random.default_rng(1215 + n)
    a = rng.standard_normal((batch, n, n))
    q = np.linalg.qr(a)[0]
    v = np.linalg.qr(rng.standard_normal(a.shape))[0]
    for index in range(batch):
        family = (index + index // 40) % 8
        if family == 0:
            a[index] = q[index]
        elif family == 1:
            spectrum = np.repeat([1, 1 - 1e-6, 0.1, 0.1 + 1e-6], n // 4)
            a[index] = (q[index] * spectrum) @ v[index]
        elif family == 2:
            # An exactly rank-deficient matrix with a leading block of zeros.
            a[index, :, : 1 + index % (n - 1)] = 0
        elif family == 3:
            a[index, 1:] = a[index, 0]
        elif family == 4:
            a[index, 1::2] = a[index, ::2]
        elif family == 5:
            a[index] = np.tril(a[index])
            a[index, n // 2] = 0
        elif family == 6:
            a[index] *= np.geomspace(1, 1e-8, n)
        else:
            a[index] = np.eye(n) + 1e-7 * a[index]
    a *= np.exp2(rng.integers(-85, 86, size=(batch, 1, 1)))
    return a.astype(np.float32)


def main():
    results = []
    paired.path.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=paired.path) as work:
        root = Path(work)
        for n in (16, 24, 32):
            batch = 641 if n == 16 else 321
            a = inputs(n, batch)
            a.tofile(root / "A_batch.bin")
            for reorder in (False, True):
                extra = () if reorder else ("--no-row-permutation",)
                for q in (False, True):
                    out = root / "out"
                    m = paired.run("final", root, out, n, batch, q, extra)
                    assert m["converged"] and m["schedule"] == "square_aiv"
                    assert m["compute_q"] == q and m["max_remaining_rotations"] == 0
                    errors = validate(a, out, q)
                    results.append(
                        dict(
                            n=n,
                            batch=batch,
                            withU=q,
                            row_permutation=reorder,
                            input_sha256=hashlib.sha256(a).hexdigest(),
                            converged=m["converged"],
                            sweeps=m["sweeps"],
                            errors=errors,
                        )
                    )
                    print(n, batch, reorder, q, m["sweeps"], errors, flush=True)
    Path("structured.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    try:
        main()
    finally:
        for proc in paired.proc.values():
            proc.stdin.close()
            assert proc.wait() == 0
