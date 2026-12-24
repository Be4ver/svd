"""CPU checks for reproducible controlled spectra and probe diagnostics."""
import unittest

import numpy as np

from benchmark_compare import accuracy, bases, controlled_matrix


class ComparisonContracts(unittest.TestCase):
    def test_controlled_spectrum_and_reproducibility(self):
        left, right = bases(16, 76)
        left2, right2 = bases(16, 76)
        np.testing.assert_array_equal(left, left2)
        np.testing.assert_array_equal(right, right2)
        for complex_input in [False, True]:
            left, right = bases(16, 76, complex_input)
            for condition in [1, 100, 10000, 1000000]:
                a, intended, rounding = controlled_matrix(left, right, condition)
                dtype = np.complex128 if complex_input else np.float64
                actual = np.linalg.svd(a.astype(dtype), compute_uv=False)
                self.assertEqual(a.dtype, np.complex64 if complex_input else np.float32)
                if complex_input:
                    self.assertGreater(np.linalg.norm(a.imag), 0.1 * np.linalg.norm(a))
                self.assertLess(rounding, 5e-8)
                self.assertLess(np.linalg.norm(actual - intended) / np.linalg.norm(intended), 5e-8)

    def test_probes_detect_bad_real_and_complex_factors(self):
        left, right = bases(16, 42)
        a, _, _ = controlled_matrix(left, right, 1000)
        u, s, vh = np.linalg.svd(a.astype(np.float64))
        for dtype in [np.float64, np.complex128]:
            result = accuracy(a, s, u.astype(dtype), s, vh.astype(dtype))
            self.assertTrue(result["finite"] and result["sorted_nonnegative"])
            for key, value in result.items():
                if key.endswith("_probe"):
                    self.assertLess(value, 1e-12, key)
        broken = u.copy()
        broken[:, 0] *= 1.01
        result = accuracy(a, s, broken, s, vh)
        self.assertGreater(result["reconstruction_probe"], 1e-3)
        self.assertGreater(result["u_isometry_probe"], 1e-3)
        left, right = bases(16, 42, complex_input=True)
        a, _, _ = controlled_matrix(left, right, 1000)
        u, s, vh = np.linalg.svd(a.astype(np.complex128))
        result = accuracy(a, s, u, s, vh)
        for key, value in result.items():
            if key.endswith("_probe"):
                self.assertLess(value, 1e-12, key)


if __name__ == "__main__":
    unittest.main()
