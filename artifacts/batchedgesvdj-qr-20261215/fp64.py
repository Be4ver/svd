"""Validate square outputs in FP64, with the same error definitions as benchmark_comparison."""

import numpy as np


def validate(a, out, with_u, tail=None):
    batch, n, _ = a.shape

    def load(name, cols=n, dtype=np.float32):
        v = np.fromfile(out / (name + ".bin"), dtype).reshape(batch, n, cols)
        assert np.isfinite(v).all(), name
        return v

    b = load("B_rot")
    s = load("sigma", 1)
    vt = load("Vt")
    assert (s >= 0).all() and (s[:, :-1] >= s[:, 1:]).all()
    if with_u:
        q = load("Q")
        order = load("Q_order", 1, np.int32)
        assert (np.sort(order[:, :, 0]) == np.arange(n)).all()
    errors = {}

    def check(metric, values):
        assert np.isfinite(values).all(), metric
        errors[metric] = max(errors.get(metric, 0.0), float(values.max()))

    def fro(x):
        return np.linalg.norm(x, axis=(1, 2))

    for start in range(0, batch, 256):
        r = slice(start, start + 256)
        aa = a[r].astype(np.float64)
        scale = np.abs(aa).max((1, 2), keepdims=True)
        scale[scale == 0.0] = 1.0
        aa /= scale
        bb, ss, vv = b[r] / scale, s[r] / scale, vt[r].astype(np.float64)
        ref = np.linalg.svd(aa, compute_uv=False)
        if tail is not None:
            tail.extend(
                (np.abs(ss[:, -1, 0] - ref[:, -1]) / np.maximum(ref[:, -1], 1e-300)).tolist()
            )
        spectral = np.maximum(1.0, ref[:, 0])
        check("sigma", np.abs(ss[:, :, 0] - ref).max(1) / spectral)
        gram = bb @ bb.transpose(0, 2, 1)
        gram[:, np.arange(n), np.arange(n)] = 0.0
        check("b_orth", fro(gram) / spectral**2)
        active = ss > ss[:, :1] * 1e-5
        mask = active & active.transpose(0, 2, 1)
        check("vt_orth", fro((vv @ vv.transpose(0, 2, 1) - np.eye(n)) * mask))
        if with_u:
            qq = q[r].astype(np.float64)
            norm = fro(aa)
            norm[norm == 0.0] = 1.0
            check("q_orth", fro(qq @ qq.transpose(0, 2, 1) - np.eye(n)))
            check("q_a", fro(qq @ aa - bb) / norm)
            left = np.take_along_axis(qq, order[r], axis=1).transpose(0, 2, 1)
            check("reconstruction", fro(left @ (ss * vv) - aa) / norm)

    assert errors["sigma"] < 5e-5 and max(errors.values()) < 2e-4, errors
    return errors
