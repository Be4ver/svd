"""Independent complex row-Jacobi model for the blocked device path."""
import unittest

import numpy as np

from reference import pairs, rotation


def local_transform(x, sweeps=8):
    h = x @ x.conj().T
    q = np.eye(len(x), dtype=np.complex128)
    for _ in range(sweeps):
        for round_id in range(len(x) - 1):
            for p, r in pairs(len(x), round_id):
                c, u = rotation(h[p, p].real, h[r, r].real, h[p, r])
                if abs(h[p, r]) < 1e-14:
                    continue
                j = np.eye(len(x), dtype=np.complex128)
                j[p, p] = j[r, r] = c
                j[p, r], j[r, p] = -u, u.conjugate()
                h = j @ h @ j.conj().T
                q = j @ q
    return h, q


class TestBlockedMath(unittest.TestCase):
    def test_restricted_qr_completion(self):
        # H > K needs no H-by-H identity. The projected submatrix may
        # even be rank deficient if the leading singular vectors have
        # support only outside the selected rows.
        rng = np.random.default_rng(207)
        for h, k in [(64, 64), (79, 65), (197, 65), (2051, 127)]:
            first = k // 2
            kp = (k+63)//64*64
            for skip in (0, kp if h-kp >= first else 0):
                a = rng.standard_normal((h-skip, first)) + 1j*rng.standard_normal((h-skip, first))
                strong = np.pad(np.linalg.qr(a)[0], ((skip, 0), (0, 0)))
                x = np.zeros((kp, kp), dtype=np.complex128)
                x[:min(h, kp), :first] = strong[:kp]
                q = np.linalg.qr(x)[0]
                u = np.zeros((h, k), dtype=x.dtype)
                u[:, :first] = strong
                u[:min(h, kp), first:] = q[:h, first:k]
                np.testing.assert_array_equal(strong, u[:, :first])
                np.testing.assert_allclose(u.conj().T @ u, np.eye(k), atol=2e-13)

    def test_scaled_complex_tangent(self):
        # Compare the division-free phase recovery with the independent
        # scalar complex128 formula. Include equal norms and both delta signs.
        for exponent in (-47, -32, -1, 0, 13, 25):
            for ratio in (0.5, 1., 2.):
                for phase in (1j, -1j, 1., -1., .6+.8j, .8-.6j):
                    x = np.float32(2.**exponent)
                    y = np.float32(ratio*x)
                    g = np.complex64(.35*x*phase)
                    ref = rotation(float(x), float(y), complex(g))
                    delta = (y-x)*np.float32(2.**15)
                    z = g*np.float32(2.**16)
                    mag2 = z.real*z.real+z.imag*z.imag
                    den = abs(delta)+np.sqrt(delta*delta+mag2)
                    t = z*(np.float32(-1 if delta < 0 else 1)/den)
                    c = np.float32(1)/np.sqrt(np.float32(1)+t.real*t.real+t.imag*t.imag)
                    np.testing.assert_allclose([c, c*t], ref, rtol=4e-7, atol=1e-8)

    def test_large_pipeline_dependencies(self):
        def jobs(count, mask, high):
            low = mask & -mask
            bit = 1 << (mask.bit_length() - 1) if high else low
            for i in range(count):
                x = i + (i & -bit)
                if x & low:
                    x ^= mask
                yield x, x ^ mask

        for count in (64, 128):
            cores = 20
            for mask in range(1, 2 * count):
                pairs = list(jobs(count, mask, True))
                self.assertCountEqual(pairs, jobs(count, mask, False))
                owners = {x: i for i, pair in enumerate(pairs) for x in pair}
                self.assertEqual(len(owners), 2 * count)
                if (mask + 1) % 8 == 0:
                    continue  # prefetch requires a nonblocking version check here
                for i, pair in enumerate(jobs(count, mask + 1, True)):
                    if i >= 2 * cores:
                        break
                    # Every producer runs before this drain step, even on
                    # cores with one fewer slot. No circular wait is possible.
                    frontier = count - 2 * cores + (i // cores) * cores
                    self.assertLess(i, frontier)
                    for x in pair:
                        self.assertLess(owners[x], frontier)

    def test_disjoint_complex_pivots(self):
        g = np.diag(np.linspace(1, 3, 64)).astype(np.complex128)
        g[63, 63] = g[0, 0]
        q = np.eye(64, dtype=np.complex128)
        for i, j, z in [(0, 63, 0.5j), (7, 32, -0.31 + 0.4j), (20, 48, 0.12 - 0.01j)]:
            g[i, j], g[j, i] = z, z.conjugate()
            d = (g[j, j].real - g[i, i].real) * 0.5
            m = abs(z)
            t = (-m if d < 0 else m) / (abs(d) + np.hypot(d, m))
            c = 1.0 / np.sqrt(1 + t * t)
            s = c * t * z / m
            q[i, i] = q[j, j] = c
            q[i, j], q[j, i] = -s, s.conjugate()
        y = q @ g @ q.conj().T
        np.testing.assert_allclose(q @ q.conj().T, np.eye(64), atol=1e-14)
        np.testing.assert_allclose(y, np.diag(np.diag(y)), atol=1e-14)

    def test_coarse_cache_certificate_requires_matching_stage(self):
        for cached_coarse in [False, True]:
            for full in [False, True]:
                certificate = (1 if full else 2) + (4 if cached_coarse else 0)
                for coarse in [False, True]:
                    for require_full in [False, True]:
                        mode = certificate & 3
                        usable = (certificate >> 2) == int(coarse) and (
                            mode == 1 or (mode == 2 and not require_full))
                        self.assertEqual(usable, coarse == cached_coarse and
                                         (full or not require_full))

    def test_repeated_local_schedules_restore_row_order(self):
        dimension, half = 64, 32
        for cross in [False, True]:
            def next_row(i):
                if cross:
                    return i if i < half else half if i == dimension - 1 else i + 1
                if i == 0:
                    return 0
                if i == 1:
                    return half
                if i == dimension - 1:
                    return half - 1
                return i - 1 if i < half else i + 1

            order = list(range(dimension))
            rounds = half if cross else dimension - 1
            for _ in range(4):
                edges = set()
                for _ in range(rounds):
                    for i in range(half):
                        edge = tuple(sorted((order[i], order[i + half])))
                        self.assertNotIn(edge, edges)
                        edges.add(edge)
                        if cross:
                            self.assertLess(edge[0], half)
                            self.assertGreaterEqual(edge[1], half)
                    order = [order[next_row(i)] for i in range(dimension)]
                self.assertEqual(order, list(range(dimension)))
                self.assertEqual(len(edges), half * rounds)

    def test_xor_matching_and_cycled_prefix(self):
        for blocks in [2, 4, 8, 16, 32, 128, 256]:
            edges = set()
            for mask in range(1, blocks):
                bit = mask & -mask
                used = []
                for pair in range(blocks // 2):
                    first = pair + (pair & -bit)
                    second = first ^ mask
                    used += [first, second]
                    edge = tuple(sorted((first, second)))
                    self.assertNotIn(edge, edges)
                    edges.add(edge)
                self.assertEqual(sorted(used), list(range(blocks)))
            self.assertEqual(len(edges), blocks * (blocks - 1) // 2)
            rounds = max(1, blocks // 16)
            masks = [(sweep * rounds + turn) % (blocks - 1) + 1
                     for sweep in range(8) for turn in range(rounds)]
            self.assertTrue(all(1 <= mask < blocks for mask in masks))

    def test_native_complex_transform(self):
        rng = np.random.default_rng(731)
        x = rng.normal(size=(8, 13)) + 1j * rng.normal(size=(8, 13))
        h, q = local_transform(x)
        y = q @ x
        np.testing.assert_allclose(h, y @ y.conj().T, atol=2e-12)
        np.testing.assert_allclose(q @ q.conj().T, np.eye(8), atol=2e-14)
        self.assertLess(np.linalg.norm(h - np.diag(h.diagonal())), 1e-10)
        np.testing.assert_allclose(np.sqrt(np.sort(h.diagonal().real)),
                                   np.sort(np.linalg.svd(x, compute_uv=False)), atol=2e-13)

    def test_three_product_gram(self):
        rng = np.random.default_rng(91)
        x = rng.normal(size=(16, 37)) + 1j * rng.normal(size=(16, 37))
        cross = x.imag @ x.real.T
        h = x.real @ x.real.T + x.imag @ x.imag.T + 1j * (cross - cross.T)
        np.testing.assert_allclose(h, x @ x.conj().T, atol=2e-14)

    def test_seed_cross_projection(self):
        # A rotated copy is no longer interchangeable with the original.
        # The two imaginary cross products must be computed independently.
        rng = np.random.default_rng(482)
        x = rng.normal(size=(16, 35)) + 1j * rng.normal(size=(16, 35))
        p, _ = np.linalg.qr(x[:, :16])
        y = p @ x
        yr, yi = (part.astype(np.float16).astype(np.float64) for part in (y.real, y.imag))
        physical = yr @ x.real.T + yi @ x.imag.T + 1j * (yr @ x.imag.T - yi @ x.real.T)
        w = x @ (yr - 1j * yi).T
        np.testing.assert_allclose(physical.T, w, atol=1e-13)
        self.assertGreater(np.linalg.norm(w - w.conj().T), 1)
        q, _ = np.linalg.qr(physical.T)
        v = q.conj()
        np.testing.assert_allclose((x.T @ v).T, q.conj().T @ x, atol=1e-13)
        np.testing.assert_allclose(v.conj().T @ v, np.eye(16), atol=1e-13)

    def test_complex_apply(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(8, 19)) + 1j * rng.normal(size=(8, 19))
        _, q = local_transform(x)
        y = q.real @ x.real - q.imag @ x.imag
        y = y + 1j * (q.real @ x.imag + q.imag @ x.real)
        np.testing.assert_allclose(y, q @ x, atol=2e-14)

    def test_augmented_qr_basis_orientation(self):
        rng = np.random.default_rng(491)
        x = rng.normal(size=(16, 29)) + 1j * rng.normal(size=(16, 29))
        h = x @ x.conj().T
        physical = np.concatenate((h.T, np.eye(16)), axis=0)
        q, r = np.linalg.qr(physical[:16].T)
        augmented = q.conj().T @ physical.T
        np.testing.assert_allclose(augmented[:, :16], r, atol=3e-14)
        row_basis = augmented[:, 16:].T.copy().T
        y = row_basis @ x
        np.testing.assert_allclose(row_basis, q.conj().T, atol=0)
        np.testing.assert_allclose(y @ y.conj().T, q.conj().T @ h @ q, atol=7e-14)


if __name__ == "__main__":
    unittest.main()
