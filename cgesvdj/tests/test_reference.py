import itertools
import unittest
import numpy as np
from reference import pairs, rotation, solve


class Contracts(unittest.TestCase):
    def test_every_pair_once_and_disjoint_rounds(self):
        for k in list(range(1, 80)) + [127, 128, 129, 511]:
            seen = []
            for r in range(k + k % 2 - 1):
                matching = list(pairs(k, r))
                flat = list(itertools.chain.from_iterable(matching))
                self.assertEqual(len(flat), len(set(flat)))
                seen += [tuple(sorted(p)) for p in matching]
            self.assertEqual(set(seen), set(itertools.combinations(range(k), 2)))
            self.assertEqual(len(seen), k * (k - 1) // 2)

    def test_complex_phase_sign_and_equal_norms(self):
        for g in [1j, -1j, 0.3 + 0.8j, -0.3 - 0.8j, 0]:
            for alpha, beta in [(1, 1), (2, 1), (1, 3)]:
                c, z = rotation(alpha, beta, g)
                j = np.array([[c, z], [-z.conjugate(), c]])
                gram = np.array([[alpha, g], [np.conj(g), beta]])
                self.assertLess(abs((j.conj().T @ gram @ j)[0, 1]), 2e-15)
                np.testing.assert_allclose(j.conj().T @ j, np.eye(2), atol=5e-16)

    def test_tall_wide_odd_and_singleton(self):
        rng = np.random.default_rng(581)
        for shape in [(1, 1), (1, 7), (7, 1), (7, 5), (5, 7), (17, 17), (65, 33)]:
            a = rng.normal(size=shape) + 1j * rng.normal(size=shape)
            u, s, vh = solve(a)
            np.testing.assert_allclose((u * s) @ vh, a, rtol=2e-12, atol=2e-12)
            np.testing.assert_allclose(s, np.linalg.svd(a, compute_uv=False), rtol=2e-12)
            np.testing.assert_allclose(u.conj().T @ u, np.eye(min(shape)), atol=3e-7)
            np.testing.assert_allclose(vh @ vh.conj().T, np.eye(min(shape)), atol=3e-7)

    def test_dense_one_dimensional_complement(self):
        h = 81
        indices = np.arange(h)
        fourier = np.exp(2j * np.pi * np.outer(indices, indices) / h) / np.sqrt(h)
        prefix = fourier[:, :-1]
        residuals = np.linalg.norm(np.eye(h) - prefix @ prefix.conj().T, axis=0)
        self.assertLess(residuals.max(), 0.25)
        self.assertGreater(residuals.min(), 0.5 / np.sqrt(h))


if __name__ == "__main__":
    unittest.main()
