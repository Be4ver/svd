"""Validate full thin SVDs, measure device samples and optionally compare a second build."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import threading
import time

import numpy as np


ROOT = Path(__file__).resolve().parent
BINARIES = {
    "gesvdj": "paco-mixed-only/build/jacobi_svd_main",
    "cgesvdj": "cgesvdj/build/cgesvdj_main",
    "batchedgesvdj": "BatchedGesvdj/build/batched_gesvdj_main",
    "batchedcgesvdj": "BatchedCgesvdj/build/batched_cgesvdj_main",
}


def cases(batched, suite):
    if suite == "all-stress":
        for m in range(1, 33):
            for n in range(1, 33):
                if batched:
                    # Batch size participates in the fixed seed. Include the
                    # 17x12x10 and 7x9x10 Gram underflow regression inputs.
                    for batch in (8, 10, 12):
                        yield m, n, batch, "stress"
                else:
                    for kind in STRESS:
                        yield m, n, 1, kind
    elif suite == "stress":
        if batched:
            # Run every matrix family in a single wave, then cross a wave
            # boundary on each specialized square path.
            for m, n in [(1, 32), (32, 1), (3, 7), (8, 8), (15, 16), (16, 16),
                         (17, 31), (31, 17), (23, 25), (24, 24), (31, 32), (32, 31), (32, 32)]:
                yield m, n, 321 if m == n else 41, "stress"
        else:
            for m, n in [(1, 32), (32, 1), (7, 7), (17, 31), (32, 32), (33, 32),
                         (63, 65), (127, 127), (193, 193), (256, 384), (512, 512),
                         (513, 513), (2048, 128), (193, 2049), (1024, 1024)]:
                for kind in STRESS:
                    yield m, n, 1, kind
    elif suite in ("all-batched", "all-small"):
        if batched == (suite == "all-batched"):
            for m in range(1, 33):
                for n in range(1, 33):
                    yield (m, n, 8, "mixed") if batched else (m, n, 1, "random")
    elif suite == "throughput":
        if batched:
            for m, n, batch in [(8, 8, 640), (16, 16, 640), (24, 24, 320),
                                (32, 8, 641), (32, 17, 321), (17, 32, 321),
                                (32, 32, 40), (32, 32, 160), (32, 32, 200),
                                (32, 32, 240), (32, 32, 320), (32, 32, 641)]:
                yield m, n, batch, "random"
        else:
            for m, n in [(16, 16), (32, 32), (192, 192), (511, 511), (2048, 128),
                         (128, 2048), (1024, 1024), (2049, 2049), (4096, 4095)]:
                yield m, n, 1, "random"
    elif suite == "vectors":
        if not batched:
            for length in (1, 2, 7, 8, 31, 32, 33, 63, 64, 65, 257, 1025, 4097, 8191, 8192):
                for m, n in ([(1, 1)] if length == 1 else [(1, length), (length, 1)]):
                    for kind in ("random", "zero", "tiny", "huge", "subnormal"):
                        yield m, n, 1, kind
    elif suite == "narrow":
        if not batched:
            # Include both sides of the resident-panel capacity boundaries.
            for k in range(2, 33):
                pad = (k + 7) // 8 * 8
                pair_rows = (k + 1) // 2 * 2
                heights = {33, 64, 65, 127, 129, 257, 8192}
                for limit in (33792 // k, 16896 // k, 10240 // pair_rows):
                    h = limit // 8 * 8 - pad
                    heights.update((h, h+1))
                for h in sorted(x for x in heights if 32 < x <= 8192):
                    for m, n in ((h, k), (k, h)):
                        yield m, n, 1, "random"
                for kind in ("zero", "rank-one", "duplicate-block", "scaled-columns",
                             "tiny", "huge", "subnormal"):
                    yield 129, k, 1, kind
                    yield k, 257, 1, kind
            # Cross-core convergence used to become inconsistent here
            # after repeated launches with different epoch counts.
            for h, k in ((2097, 16), (2192, 23)):
                for kind in ("duplicate-block", "hidden-repeat", "random"):
                    yield h, k, 1, kind
                    yield k, h, 1, kind
    elif suite == "rectangular":
        if not batched:
            for h, k in [(514, 513), (8192, 513), (1024, 832), (1152, 1024),
                         (1280, 1024), (2048, 1536), (6144, 3072), (8192, 4096)]:
                for m, n in ((h, k), (k, h)):
                    yield m, n, 1, "random"
            for m, n in [(1152, 1024), (1024, 1152), (192, 8192), (512, 8192),
                         (1024, 8192), (8192, 1024), (2048, 8192)]:
                yield m, n, 1, "rank-one"
            for m, n in [(8192, 513), (513, 8192), (1537, 1025), (1025, 1537)]:
                for kind in ("constant", "signs", "graded", "rank-one", "hidden", "scaled-columns"):
                    yield m, n, 1, kind
    elif suite == "dependent":
        if not batched:
            for m, n in [(514, 513), (1152, 1024), (1025, 1537), (2048, 1920),
                         (8192, 513), (767, 8192), (2048, 512), (256, 8192),
                         (513, 513), (1024, 1024), (1920, 1920), (2048, 2048)]:
                for kind in ("hidden-repeat", "hidden-rank", "carry"):
                    yield m, n, 1, kind
            for h, k in ((1024, 512), (1152, 1024), (1537, 1025), (2048, 1920)):
                yield h, k, 1, "sparse-tail"
                yield k, h, 1, "sparse-tail"
            for k in (63, 167, 169, 255, 513, 1024, 2048, 4095):
                yield k, k, 1, "missing-axis"
    elif suite == "collinear":
        if not batched:
            # Check both real and imaginary correlations, with and without
            # a small full-rank residual. A misleading sample must still
            # go through a complete Jacobi solve, including off-sample pairs.
            for h, k in ((512, 512), (514, 513), (1152, 1024), (1537, 1025),
                         (4096, 513), (2048, 2048)):
                for m, n in ([(h, k)] if h == k else [(h, k), (k, h)]):
                    for kind in ("proportional", "nearly-rank-one", "sample-copies", "rank-one"):
                        yield m, n, 1, kind
            for m, n in ((4096, 3968), (4096, 4096), (8191, 8192), (8192, 8191), (8192, 8192)):
                yield m, n, 1, "rank-one"
    elif suite == "completion":
        if not batched:
            # Exercise a second, square QR after a rectangular one. These
            # dependencies deliberately miss all sixteen probe columns.
            for h, k in [(2047, 512), (2048, 384), (2048, 385), (2048, 416),
                         (2048, 448), (2048, 456), (2048, 482), (2048, 501),
                         (2048, 510), (2048, 512), (2049, 512), (2050, 512),
                         (2304, 512), (2432, 512), (2560, 512), (2688, 512),
                         (4096, 512), (8192, 512), (8192, 1024)]:
                yield h, k, 1, "hidden-repeat"
                yield k, h, 1, "hidden-repeat"
    elif suite == "tiles":
        if not batched:
            for m, n in [(1025, 1025), (1152, 1025), (1025, 1185), (1088, 2049),
                         (1537, 1537), (2049, 2049), (4097, 4097), (8192, 8065),
                         (8128, 8192), (8192, 8129)]:
                yield m, n, 1, "random"
            for kind in ("rank-one", "duplicate-block", "graded", "scaled-columns"):
                yield 1025, 1090, 1, kind
    elif suite == "large":
        if not batched:
            for m, n in [(4096, 4096), (8192, 8192), (8191, 8192), (8192, 8191)]:
                yield m, n, 1, "random"
            yield 8192, 8192, 1, "hidden"
            yield 8192, 8192, 1, "graded"
    elif batched:
        shapes = [(1, 1, 8), (1, 32, 17), (32, 1, 17), (5, 7, 41), (8, 8, 41),
                  (16, 16, 81), (24, 24, 81), (31, 32, 41), (32, 31, 41), (32, 32, 161)]
        if suite == "bounds":
            shapes = [(m, n, b) for m, n in [(8, 8), (16, 16), (24, 24), (32, 32),
                                             (32, 17), (17, 32)]
                      for b in (1, 39, 40, 41, 159, 160, 161, 240, 241, 320, 321, 641, 2049)]
        for m, n, batch in shapes:
            yield m, n, batch, "mixed"
    elif suite == "bounds":
        for k in (1, 31, 32, 63, 64, 65, 127, 191, 192, 511, 512, 513):
            yield k, 8192, 1, "random"
            yield 8192, k, 1, "random"
        for k in (191, 192, 193, 511, 512, 513, 961, 1023, 1024, 2047, 4095):
            yield k, k, 1, "random"
        for k in (193, 512, 513, 1023):
            yield k, k, 1, "rank"
        yield 1024, 1024, 1, "graded"
        yield 4095, 4095, 1, "hidden"
    else:
        for m, n in [(1, 1), (17, 31), (32, 32), (65, 33), (191, 191),
                     (192, 192), (511, 511), (512, 513), (1024, 1024)]:
            yield m, n, 1, "random"
        yield 33, 31, 1, "zero"
        yield 193, 193, 1, "rank"
        yield 512, 512, 1, "hidden"


STRESS = ("rank-one", "duplicate-block", "tiny", "huge", "scaled-columns", "repeated")


def stress_input(x, kind):
    m, n = x.shape
    phase = 1j if np.iscomplexobj(x) else -1
    if kind == "rank-one":
        # Exact rank one, with non-real dependencies for complex matrices.
        x[:] = x[:, :1] * (phase ** (np.arange(n) % 4))
    elif kind == "duplicate-block":
        # Repeat both rows and columns to stress thin null-space completion.
        x[m-m//2:] = phase * x[:m//2]
        x[:, n-n//2:] = phase * x[:, :n//2]
    elif kind == "tiny":
        x *= np.float32(2.**-100)
    elif kind == "huge":
        x *= np.float32(2.**100)
    elif kind == "scaled-columns":
        x *= np.geomspace(1., 1e-15, n)
    elif kind == "repeated":
        x.fill(0)
        i = np.arange(min(m, n))
        x[(i + m//3) % m, i] = (phase ** (i % 4)) * (1. + i % 3)
    else:
        raise ValueError(kind)


def make_input(m, n, batch, kind, complex_input):
    dtype = np.complex64 if complex_input else np.float32
    if kind in ("hidden-repeat", "hidden-rank", "carry", "sparse-tail",
                "proportional", "nearly-rank-one", "sample-copies"):
        h, k = max(m, n), min(m, n)
        rng = np.random.default_rng(289 + 17*h + k)
        ix = (2*np.arange(16) + 1)*k//32

        def random_columns(cols):
            x = rng.standard_normal((h, cols), dtype=np.float32)
            if complex_input:
                x = x + 1j*rng.standard_normal((h, cols), dtype=np.float32)
            return x

        if kind == "hidden-repeat":
            # Keep every sampled column independent even though a third
            # of the actual columns share the same direction.
            work = random_columns(k)
            work[:, ::3] = work[:, 1:2]
            work[:, ix] = random_columns(len(ix))
        elif kind == "sparse-tail":
            # One repeated column. The unit vector at row K-1 lies
            # almost entirely in the span already computed by Jacobi.
            work = np.zeros((h, k), dtype=dtype)
            work[:k] = rng.standard_normal((k, k), dtype=np.float32)
            if complex_input:
                work[:k] += 1j*rng.standard_normal((k, k), dtype=np.float32)
            work[-1, 0] = 1
            work[:, -1] = work[:, 0]
        elif kind in ("proportional", "nearly-rank-one", "sample-copies"):
            phase = ((1j if complex_input else -1)**(np.arange(k) % 4)).astype(dtype)
            weights = np.exp2((np.arange(k) % 7)-3.).astype(np.float32) * phase
            work = random_columns(1) * weights
            if kind == "nearly-rank-one":
                work += np.float32(1.e-3) * random_columns(k)
            elif kind == "sample-copies":
                sample = work[:, ix]
                work = random_columns(k)
                work[:, ix] = sample
        elif kind == "hidden-rank":
            work = np.zeros((h, k), dtype=dtype)
            work[0] = 1j if complex_input else 1.
            work[0, ix] = 0
            work[ix, ix] = 1.
        else:
            # Half-integer ties, both signs and the neighbours of a radix
            # carry, including the largest binary32 value below two.
            pool = np.array([0., .5, -.5, .25, .125, .125-2.**-14, .125+2.**-14,
                             127.5/256, 127.5/256-2.**-24, 2.-2.**-23], np.float32)
            work = rng.choice(pool, (h, k))
            work *= rng.choice([-1., 1.], (h, k))
            if complex_input:
                work = work + 1j*rng.choice(pool, (h, k))
        return np.ascontiguousarray(work if m >= n else work.conj().T)[None]
    rng = np.random.default_rng(173 + 10007*m + 97*n + batch)
    a = np.empty((batch, m, n), dtype=dtype)
    if kind in ("constant", "signs"):
        # A dense column can have a QR diagonal close to sqrt(h) after
        # scaling. Its first radix digit must survive the QR projection.
        a.fill((1.+1.j if complex_input else 1.) * (1.-2.**-20))
        if kind == "signs":
            parts = a.view(np.float32)
            parts *= 2*rng.integers(0, 2, size=parts.shape, dtype=np.int8)-1
        return a
    if kind == "subnormal":
        # An exactly representable singular value, even after FP32 rounding.
        a.fill(0)
        a[0, -1, -1] = (1j if complex_input else -1.) * 2.**-145
        return a
    if kind in ("hidden", "zero", "graded", "missing-axis"):
        a.fill(0)
        if kind == "missing-axis":
            # The last canonical vector is already in the strong span.
            # A circular search must try all previous rows to find the hole.
            np.fill_diagonal(a[0], 1j if complex_input else 1.)
            k = min(m, n)
            a[0, k-2, k-2] = 0
        elif kind == "hidden":
            np.fill_diagonal(a[0], 1)
            # Neither endpoint is a sample centre. A full check is required.
            a[0, 0, -1] = .75j if complex_input else .75
        elif kind == "graded":
            # A row permutation and unit phases preserve this known spectrum.
            # A power-of-two row offset also exercises non-diagonal QR inputs.
            i = np.arange(min(m, n))
            phase = (1j if complex_input else -1) ** (i % 4)
            a[0, (i + m//2) % m, i] = phase * np.geomspace(1., 1.e-4, len(i))
        return a
    rng.standard_normal(a.view(np.float32).shape, dtype=np.float32, out=a.view(np.float32))
    if kind == "stress" or kind in STRESS:
        for i, x in enumerate(a):
            stress_input(x, STRESS[i % len(STRESS)] if kind == "stress" else kind)
    if kind == "rank":
        a[:, :, n//2:] = 0
    if kind == "mixed" and batch >= 8:
        a[1] = 0
        a[2] = np.eye(m, n)
        if m > 1:
            a[3, -1] = a[3, 0] * (1j if complex_input else 1)
        if n > 1:
            a[4, :, -1] = a[4, :, 0]
        a[5] *= np.float32(2.**-80)
        a[6] *= np.float32(2.**80)
        a[7] *= np.geomspace(1, 1e-4, n)
    return a


def require(condition, message):
    if not condition:
        raise ValueError(message)


def relative(x, ref):
    return float(np.linalg.norm(x - ref) / max(np.linalg.norm(ref), 1.e-300))


def adjoint_product(a, x):
    return (a.T @ x.conj()).conj()


def full_residuals(a, s, u, vh, tile=512):
    """Visit every entry using double precision and bounded product scratch."""
    dtype = np.complex128 if np.iscomplexobj(a) else np.float64
    a, u, vh = (np.asarray(x, dtype=dtype) for x in (a, u, vh))
    k = len(s)
    norm = max(float(np.linalg.norm(a)), 1.e-300)
    sums = dict(reconstruction=0., left_triplet=0., right_triplet=0., u_orth=0., vh_orth=0.)

    def accumulate(key, x):
        sums[key] += float(np.vdot(x, x).real)

    for i in range(0, a.shape[0], tile):
        sl = slice(i, i+tile)
        accumulate("reconstruction", (u[sl]*s) @ vh - a[sl])
    for i in range(0, k, tile):
        sl = slice(i, min(i+tile, k))
        v = vh[sl].conj().T
        accumulate("right_triplet", a @ v - u[:, sl]*s[sl])
        accumulate("left_triplet", u[:, sl].conj().T @ a - s[sl, None]*vh[sl])
        idx = np.arange(sl.stop-i)
        for key, gram in (("u_orth", u[:, sl].conj().T @ u), ("vh_orth", vh @ v)):
            if key == "u_orth":
                gram[idx, i+idx] -= 1.
            else:
                gram[i+idx, idx] -= 1.
            accumulate(key, gram)
    return {key: value**.5 / (k**.5 if key.endswith("_orth") else norm)
            for key, value in sums.items()}


def quality(a, s, u, vh, kind, full_large=False):
    """Check each batch member independently. Large cases default to 16 FP64 probes."""
    m, n = a.shape
    k = min(m, n)
    if k <= 512:
        dtype = np.complex128 if np.iscomplexobj(a) else np.float64
        a, u, vh = (x.astype(dtype) for x in (a, u, vh))
        v = vh.conj().T
        eye = np.eye(k)
        result = dict(spectrum=relative(s, np.linalg.svd(a, compute_uv=False)),
                      reconstruction=relative((u*s) @ vh, a),
                      right_triplet=relative(a @ v, u*s),
                      left_triplet=relative(a.conj().T @ u, v*s),
                      u_orth=float(np.linalg.norm(u.conj().T @ u - eye, 2)),
                      vh_orth=float(np.linalg.norm(vh @ v - eye, 2)))
    elif full_large:
        result = full_residuals(a, s, u, vh)
    else:
        # Cast the three operands once. A mixed FP32/FP64 matmul would
        # otherwise convert each multi-gigabyte operand on every probe.
        dtype = np.complex128 if np.iscomplexobj(a) else np.float64
        a, u, vh = (np.asarray(x, dtype=dtype) for x in (a, u, vh))
        rng = np.random.default_rng(2087)

        def probe(rows):
            x = rng.standard_normal((rows, 16))
            return x + 1j*rng.standard_normal(x.shape) if np.iscomplexobj(a) else x

        x, y, z = probe(n), probe(m), probe(k)
        h = adjoint_product
        result = dict(reconstruction_probe=relative(u @ (s[:, None]*(vh @ x)), a @ x),
                      adjoint_probe=relative(h(vh, s[:, None]*h(u, y)), h(a, y)),
                      right_probe=relative(a @ h(vh, z), u @ (s[:, None]*z)),
                      left_probe=relative(h(a, u @ z), h(vh, s[:, None]*z)),
                      u_orth=relative(h(u, u @ z), z), vh_orth=relative(vh @ h(vh, z), z))
    if k > 512:
        if kind == "hidden-rank":
            expected = np.zeros(k)
            expected[0] = np.sqrt(k-16)
            expected[1:17] = 1.
            result["spectrum"] = relative(s, expected)
        if kind == "hidden":
            expected = np.ones(k)
            if n > m:
                # The extra column is outside the k-by-k identity.
                expected[0] = np.hypot(1., abs(a[0, -1]))
            else:
                expected[[0, -1]] = np.linalg.svd([[1, a[0, -1]], [0, 1]], compute_uv=False)
            result["spectrum"] = relative(s, expected)
        if kind == "graded":
            result["spectrum"] = relative(s, np.geomspace(1., 1.e-4, k))
        if kind == "proportional":
            expected = np.zeros(k)
            expected[0] = np.linalg.norm(a)
            result["spectrum"] = relative(s, expected)
        if kind == "constant":
            expected = np.zeros(k)
            expected[0] = abs(complex(a[0, 0])) * (m*n)**.5
            result["spectrum"] = relative(s, expected)
        if kind == "rank-one":
            expected = np.zeros(k)
            expected[0] = np.linalg.norm(a[:, 0].astype(np.complex128)) * n**.5
            result["spectrum"] = relative(s, expected)
    for name, value in result.items():
        require(value < (5e-4 if name.endswith("_orth") else 8e-5), f"{name} failed, {result}")
    return result


def single_side(a, s, factor, left):
    """Check the requested eigenspace without comparing arbitrary phases."""
    dtype = np.complex128 if np.iscomplexobj(a) else np.float64
    a = np.asarray(a, dtype=dtype)
    x = np.asarray(factor, dtype=dtype)
    if not left:
        x = x.conj().T
    k = len(s)
    if k <= 512:
        probe = np.eye(k, dtype=dtype)
        q = x
        target = x * s**2
    else:
        rng = np.random.default_rng(7901)
        probe = rng.standard_normal((k, 16))
        if np.iscomplexobj(a):
            probe = probe + 1j*rng.standard_normal(probe.shape)
        q = x @ probe
        target = x @ (s[:, None]**2 * probe)
    product = a @ adjoint_product(a, q) if left else adjoint_product(a, a @ q)
    result = dict(side_orth=relative(adjoint_product(x, q), probe),
                  side_eigen=relative(product, target))
    require(result["side_orth"] < 5e-4 and result["side_eigen"] < 2e-4, f"one-sided error {result}")
    return result


def check_files(op, out, a, kind, expected=None, full_large=False, side=None):
    batch, m, n = a.shape
    k = min(m, n)

    def read(name, shape, dtype):
        path = out / (name + ".bin")
        require(path.stat().st_size == int(np.prod(shape))*np.dtype(dtype).itemsize, f"invalid {name} size")
        data = np.memmap(path, dtype=dtype, mode="r", shape=shape)
        require(np.isfinite(data).all(), f"nonfinite {name}")
        return data

    s = read("sigma", (batch, k), np.float32).astype(np.float64)
    require((s >= 0).all() and (np.diff(s, axis=-1) <= 0).all(), "invalid singular values")
    if side is not None:
        require(batch == 1 and op in ("gesvdj", "cgesvdj"), "unexpected one-sided layout")
        left = side == "left"
        u, v = ("U", "Vh") if np.iscomplexobj(a) else ("Q", "Vt")
        require(not (out / ((v if left else u) + ".bin")).exists(), "stale unrequested vectors")
        x = read(u if left else v, (m, k) if left else (k, n), a.dtype)
        diff = relative(s, expected)
        require(diff < 8e-5, f"one-sided spectrum difference {diff}")
        return s, dict(values_difference=diff, **single_side(a[0], s[0], x, left))
    if expected is not None:
        for name in ("U", "Q", "Q_order", "Vt", "Vh", "B_rot"):
            require(not (out / (name + ".bin")).exists(), f"stale {name} in values-only mode")
        diff = max(relative(row, ref) for row, ref in zip(s, expected))
        require(diff < 8e-5, f"values-only difference {diff}")
        return s, {"values_difference": diff}

    vh = read("Vh" if np.iscomplexobj(a) else "Vt", (batch, k, n), a.dtype)
    if op == "batchedgesvdj":
        q = read("Q", (batch, m, m), a.dtype)
        rotated = read("B_rot", (batch, m, n), a.dtype)
        order = read("Q_order", (batch, k), np.int32)
        require((order >= 0).all() and (order < m).all() and
                (np.diff(np.sort(order, axis=1), axis=1) > 0).all(), "invalid Q_order")
        u = q[np.arange(batch)[:, None], order].transpose(0, 2, 1)
    else:
        u = read("U" if np.iscomplexobj(a) else "Q", (batch, m, k), a.dtype)
    worst = {}
    for i in range(batch):
        try:
            errors = quality(a[i], s[i], u[i], vh[i], kind, full_large)
            if op == "batchedgesvdj":
                # Q contains m-k extra rows. Check the complete public row
                # transform, even when only the first k contribute to U.
                rows = q[i].astype(np.float64)
                errors["q_orth"] = float(np.linalg.norm(rows @ rows.T - np.eye(m)))
                errors["q_a"] = relative(rotated[i], rows @ a[i])
                require(errors["q_orth"] < 5e-4 and errors["q_a"] < 8e-5,
                        f"invalid Q or B_rot, {errors}")
        except ValueError as exc:
            raise ValueError(f"batch index {i}, {exc}") from exc
        for name, value in errors.items():
            worst[name] = max(worst.get(name, 0.), value)
    return s, worst


class Jobs:
    """Drive the same CLI parser repeatedly in one process and ACL context."""

    def __init__(self, exe):
        self.exe = exe

    def __enter__(self):
        self.p = subprocess.Popen([self.exe, "--jobs"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding="utf-8", errors="replace", bufsize=1)
        return self

    def run(self, cmd, timeout=1800):
        args = list(map(str, cmd[1:]))
        require(cmd[0] == self.exe and all(not any(c in a for c in "\r\n\t\0") for a in args),
                "invalid --jobs executable or argument")
        timer = threading.Timer(timeout, self.p.kill)
        timer.start()
        try:
            self.p.stdin.write("\t".join(args) + "\n")
            self.p.stdin.flush()
            for line in self.p.stdout:
                if line.startswith("SVD_RESULT\t"):
                    code = int(line.split()[1])
                    if code:
                        raise subprocess.CalledProcessError(code, cmd)
                    return
            raise RuntimeError(f"--jobs stopped before completing {cmd}")
        finally:
            timer.cancel()

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.p.stdin.close()
            code = self.p.wait(timeout=60)
            if exc_type is None and code:
                raise subprocess.CalledProcessError(code, self.p.args)
        finally:
            if self.p.poll() is None:
                self.p.kill()
                self.p.wait()
            self.p.stdout.close()


def solve(args, op, exe, folder, a, kind, reference, label, jobs, side=None):
    b, m, n = a.shape
    out = folder / label
    values = reference is not None
    if op.startswith("batched"):
        full = "--compute-q" if op == "batchedgesvdj" else "--compute-u"
        cmd = [exe, str(m), str(n), str(b), "--device", str(args.device), "--input-dir", folder,
               "--output-dir", out, "--values-only" if values else full]
    else:
        left = "on" if not values or side == "left" else "off"
        right = "on" if not values or side == "right" else "off"
        cmd = [exe, str(args.device), str(m), str(n), folder, out, "--compute-u", left,
               "--compute-vh" if op == "cgesvdj" else "--compute-vt", right]
    cmd += ["--repeat", str(args.warmup + args.repeat)]
    start = time.perf_counter()
    if jobs is None:
        subprocess.run(cmd, check=True, timeout=1800, stdout=subprocess.DEVNULL)
    else:
        jobs.run(cmd)
    wall = (time.perf_counter() - start) * 1000
    meta = json.loads((out / "metrics.json").read_text())
    require(meta["converged"], "did not converge")
    if label == "candidate":
        require(meta.get("kernel_launches") == 1, "a solve must issue exactly one kernel")
    times = meta.get("stream_ms", meta.get("kernel_ms"))
    if times is None:
        times = [r["kernel_ms"] for r in meta["runs"]]
    if meta.get("algorithm") == "zero" and not times:
        times = []
    else:
        require(len(times) == args.warmup + args.repeat and all(np.isfinite(t) and t >= 0 for t in times),
                "invalid timings")
        times = times[args.warmup:]
    s, errors = check_files(op, out, a, kind, reference, args.full_large, side)
    result = dict(samples_ms=times, median_ms=statistics.median(times) if times else None,
                  route=meta.get("schedule", meta.get("route", meta.get("algorithm"))), errors=errors)
    if "panel_width" in meta:
        result.update(route="aiv", panel_width=meta["panel_width"], tail_width=meta.get("tail_width", 0))
    for name in ("kernel_launches", "launch_ms", "basis_steps", "fp16_cap", "fp32_block",
                 "product_rows", "product_cols", "band_passes",
                 "completion_qr", "large_pipeline", "transposed_input", "project_r", "weak_pivots",
                 "refine_short", "micro_solver"):
        if name in meta:
            result[name] = meta[name]
    result["request_ms" if jobs else "process_ms"] = wall
    return s, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--baseline", type=Path, help="second source tree with the same build paths")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--ops", nargs="+", choices=BINARIES, default=list(BINARIES))
    p.add_argument("--suite", choices=("smoke", "bounds", "stress", "all-batched", "all-small",
                                      "all-stress", "vectors", "narrow", "tiles", "rectangular",
                                      "dependent", "completion", "collinear", "throughput", "large"),
                   default="smoke")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--warmup", type=int, default=0, help="discard this many leading device samples")
    p.add_argument("--reuse", action="store_true", help="reuse the candidate process for each operator")
    p.add_argument("--full-large", action="store_true", help="check all entries for K>512 in FP64 tiles")
    p.add_argument("--also-sides", action="store_true", help="check each thin factor alone on single matrices")
    p.add_argument("--also-values", action="store_true", help="compare values-only with each full result")
    p.add_argument("--scratch", type=Path, help="parent directory for temporary input and output")
    args = p.parse_args()
    if not 1 <= args.repeat <= 100 or args.device < 0 or not 0 <= args.warmup <= 100-args.repeat:
        p.error("expected a nonnegative device, warmup >= 0, repeat >= 1 and at most 100 total runs")
    count = 0
    for op in args.ops:
        if (args.suite == "all-batched" and not op.startswith("batched")) or (
                args.suite in ("large", "tiles", "rectangular", "vectors", "narrow",
                               "all-small", "dependent", "completion", "collinear") and op.startswith("batched")):
            continue
        context = Jobs((args.root / BINARIES[op]).resolve()) if args.reuse else nullcontext()
        with context as jobs:
            for m, n, b, kind in cases(op.startswith("batched"), args.suite):
                a = make_input(m, n, b, kind, op in ("cgesvdj", "batchedcgesvdj"))
                with tempfile.TemporaryDirectory(dir=args.scratch) as tmp:
                    folder = Path(tmp).resolve()
                    a.tofile(folder / "A_batch.bin")
                    row = dict(op=op, m=m, n=n, batch=b, kind=kind)
                    for label, tree in [("candidate", args.root), ("baseline", args.baseline)]:
                        if tree is None:
                            continue
                        exe = (tree / BINARIES[op]).resolve()
                        try:
                            runner = jobs if label == "candidate" else None
                            ref, row[label] = solve(args, op, exe, folder, a, kind, None, label, runner)
                            if args.also_sides and not op.startswith("batched"):
                                for side in ("left", "right"):
                                    _, row[label + "_" + side] = solve(
                                        args, op, exe, folder, a, kind, ref, label, runner, side)
                            if args.also_values:
                                _, row[label + "_values"] = solve(args, op, exe, folder, a, kind, ref, label, runner)
                        except Exception as exc:
                            raise RuntimeError(f"{op} {m}x{n} batch {b} {kind} {label}") from exc
                    if args.baseline:
                        for suffix in ("", "_values") if args.also_values else ("",):
                            old = row["baseline" + suffix]["median_ms"]
                            new = row["candidate" + suffix]["median_ms"]
                            if old and new:
                                row["speedup" + suffix] = old / new
                    print(json.dumps(row, allow_nan=False), flush=True)
                    count += 1
    if not count:
        p.error("selected operators have no cases in this suite")


if __name__ == "__main__":
    main()
