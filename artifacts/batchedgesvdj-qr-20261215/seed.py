"""Ablate warm starts with row rotations. This is a CPU model, not device timing."""

import numpy as np
import csv


def solve(a, seed=False):
    n = a.shape[1]
    k = np.arange(n // 2)
    perm = np.r_[np.arange(n - 1) * (n // 2) % (n - 1), n - 1]
    done = np.zeros(len(a), np.int32)

    def quant(x):
        # Independently scaled half storage; float dot products
        scale = np.maximum(abs(x).max(2, keepdims=True), 1e-30)
        return (x / scale).astype("e").astype("f") * scale

    if seed:
        a = quant(a)
    for sweep in range(24):
        act = np.zeros(len(a))
        for r in range(n - 1):
            i = (r + k) % (n - 1)
            i[0] = n - 1
            i, j = perm[i], perm[(r - k) % (n - 1)]
            x, y = a[:, i], a[:, j]
            left_norm2, m, c = (x * x).sum(2), (y * y).sum(2), (x * y).sum(2)
            mask = abs(c) > (1e-3 if seed else 2**-23) * np.sqrt(left_norm2 * m) + 1e-30
            d = (m - left_norm2) * 0.5
            t = np.where(
                mask,
                c * np.where(d >= 0, 1.0, -1.0) / np.maximum(abs(d) + np.hypot(c, d), 1e-30),
                0,
            ).astype("f")
            cs = 1 / np.sqrt(1 + t * t)
            sn = (t * cs)[:, :, None]
            cs = cs[:, :, None]
            u, v = x * cs - y * sn, x * sn + y * cs
            a[:, i], a[:, j] = (quant(u), quant(v)) if seed else (u, v)
            act += mask.sum(1)
        if seed:
            norm = np.linalg.norm(a, axis=2)
            return np.take_along_axis(a / norm[:, :, None], np.argsort(-norm)[:, :, None], axis=1)
        done[(act == 0) & (done == 0)] = sweep + 1
        if done.all():
            break
    assert done.all()
    return round(done.mean(), 3), int(done.max())


def T(a):
    return a.transpose(0, 2, 1)


if __name__ == "__main__":
    out = csv.writer(open("seed.csv", "w", newline=""))
    out.writerow(["case", "n", "cond", "samples", "start", "mean_sweeps", "max_sweeps"])
    for n in [16, 24, 32]:
        for e in range(4):
            case = {16: 2181, 24: 2241, 32: 2301}[n] + 15 * e
            a = np.fromfile(f"data/i{case}/A_batch.bin", "f", count=64 * n * n).reshape(-1, n, n)
            a = np.take_along_axis(a, np.argsort(-(a * a).sum(2))[:, :, None], axis=1)
            q, b = np.linalg.qr(a)
            for label, start in [("direct", a), ("qr", b), ("gram", b), ("half_seed", b)]:
                if label in ("gram", "half_seed"):
                    v = solve(b.copy(), True) if label == "half_seed" else b
                    z = np.linalg.qr(b @ T(v))[0]
                    start = (T(q @ z).astype("d") @ a.astype("d")).astype("f")
                out.writerow([case, n, 100 ** (1 + e), len(a), label, *solve(start.copy())])
