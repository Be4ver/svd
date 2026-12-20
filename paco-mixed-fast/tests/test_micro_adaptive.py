"""Check adaptive-QR stress inputs and counter validation without a device."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_micro_adaptive import fixtures, validate_runs


class GuardedTests(unittest.TestCase):
    def test_misleading_pivots(self):
        for n in (24, 32):
            a = fixtures(n)
            self.assertEqual(a.shape, (241, n, n))
            self.assertEqual(a.dtype, np.float32)
            self.assertFalse(a[0].any())
            for i in (1, 83):
                x = a[i].astype('f8')
                x /= np.max(abs(x))
                self.assertGreater(abs(np.diag(np.linalg.qr(x)[1])).min(), .016)
                self.assertGreater(np.linalg.cond(x), 1000)
            self.assertLess(np.linalg.cond(a[3]), 10)
            self.assertGreater(np.linalg.cond(a[2]), 1e6)
            self.assertGreater(np.max(abs(a)), 1e16)

    def test_retry_count(self):
        run = dict(qr_direct_matrices=81, qr_retried_matrices=100,
                   stage3_total_sweeps=600, discarded_sweeps=400)
        meta = dict(adaptive_projection=True, grouped_matrices=241,
                    refresh_backend='guarded_two_product_two_sum', runs=[run])
        self.assertEqual(validate_runs(meta), ((600, 400),))
        for field in ('qr_direct_matrices', 'qr_retried_matrices', 'discarded_sweeps'):
            with self.assertRaises((AssertionError, ValueError, RuntimeError)):
                validate_runs(dict(meta, runs=[dict(run, **{field: 0})]))


if __name__ == '__main__':
    unittest.main()
