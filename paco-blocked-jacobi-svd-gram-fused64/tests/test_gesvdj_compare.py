import csv
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_gesvdj_compare as bench


class GesvdjCompareTests(unittest.TestCase):
    def test_selects_gesvdj_rows_but_not_batched_sibling(self):
        rows = [
            dict(api='gesvdj', case_id='ok', m='32', n='16', dtype='f32', mode='econ', batch='1',
                 kappa_eff='100', spectrum='geometric', tol='default', max_sweeps='100', warmup='3', repeat='5'),
            dict(api='gesvdjBatched', case_id='batched', m='8', n='8', dtype='f32', mode='full', batch='4096'),
            dict(api='gesvdp', case_id='other', m='32', n='16', dtype='f32', mode='econ', batch='1'),
        ]
        self.assertEqual([r['case_id'] for r in bench.select_cases(rows)], ['ok'])

    def test_seeded_dense_matrix_has_requested_geometric_spectrum(self):
        matrix = bench.build_matrix(16, 8, 100.0, 20261127)
        self.assertEqual(matrix.dtype, np.float32)
        self.assertEqual(matrix.shape, (16, 8))
        sigma = np.linalg.svd(matrix.astype(np.float64), compute_uv=False)
        self.assertAlmostEqual(float(sigma[0] / sigma[-1]), 100.0, delta=0.02)
        self.assertGreater(np.count_nonzero(matrix), matrix.size // 2)
        self.assertTrue(np.array_equal(matrix, bench.build_matrix(16, 8, 100.0, 20261127)))

    def test_unit_condition_number_keeps_dense_float32_roundoff(self):
        matrix = bench.build_matrix(128, 128, 1.0, 20261127).astype(np.float64)
        gram = matrix @ matrix.T
        gram.flat[::129] -= 1.0
        self.assertGreater(float(np.max(np.abs(gram))), float(np.finfo(np.float32).eps))

    def test_current_binary_limit_reports_unsupported_shape_and_tolerance(self):
        row = dict(api='gesvdj', dtype='f32', mode='econ', batch='1', m='16384', n='2048',
                   tol='default', kappa_eff='1000')
        self.assertIn('16384x2048', bench.support_reason(row))
        row.update(m='1024', n='1024', tol='1e-10')
        self.assertIn('below current CLI tolerance minimum', bench.support_reason(row))
        row['tol'] = '1e-8'
        self.assertEqual(bench.support_reason(row), '')

    def test_speedup_is_gpu_min_over_npu_min(self):
        self.assertAlmostEqual(bench.speedup(12.0, 4.0), 3.0)
        self.assertEqual(bench.case_seed('t2-f32-512x512-s20261127-gesvdj'), 20261127)


if __name__ == '__main__':
    unittest.main()
