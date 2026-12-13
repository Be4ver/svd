import sys
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import json

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_vlow_pipeline import dct_basis, make_matrix, spectrum_values, stage_fields
import benchmark_vlow_pipeline as campaign


class VlowCampaignTest(unittest.TestCase):
    def test_completed_campaign_returns_failure_for_failed_gates(self):
        for status in ('passed', 'not_converged', 'accuracy_failed', 'failed'):
            with self.subTest(status=status), tempfile.TemporaryDirectory() as tmp:
                base=Path(tmp); binary=base/'solver'; binary.write_bytes(b'unchanged build')
                campaign.check_campaign_identity(base,binary,3,200,None)
                (base/'results.json').write_text(json.dumps([
                    dict(n=1,spectrum='gaussian',mode='qr1_fp16',status=status)]))
                argv=['benchmark','--sizes','1','--spectra','gaussian',
                      '--modes','qr1_fp16','--binary',str(binary),'--output',str(base)]
                with patch.object(sys,'argv',argv), patch('builtins.print'):
                    code=campaign.main()
                self.assertEqual(code,0 if status=='passed' else 1)

    def test_resume_rejects_changed_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp); binary=base/'solver'; binary.write_bytes(b'build one')
            campaign.check_campaign_identity(base,binary,3,200,None)
            campaign.check_campaign_identity(base,binary,3,200,None)
            binary.write_bytes(b'build two')
            with self.assertRaisesRegex(ValueError,'identity'):
                campaign.check_campaign_identity(base,binary,3,200,None)

    def test_fp32_report_separates_qr_from_jacobi_time(self):
        metrics = {"precision": "fp32", "sweeps": 9, "stream_ms": [15.0],
                   "qr_row_norm_ms": [0.1], "qr_sort_ms": [0.2],
                   "qr_permutation_ms": [0.3], "qr_core_ms": [3.0],
                   "qr_extract_ms": [0.4], "jacobi_ms": [10.0],
                   "recovery_ms": [0.5]}
        row = stage_fields(metrics)[0]
        self.assertAlmostEqual(row["stage1_sort_ms"], 0.6)
        self.assertAlmostEqual(row["stage1_qr1_ms"], 3.4)
        self.assertEqual(row["stage3_fp32_ms"], 10.0)
        self.assertEqual(row["stage3_sweeps"], 9)
        self.assertEqual(row["total_stream_ms"], 15.0)

    def test_condition_spectra_are_descending_and_cover_requested_range(self):
        for kind, condition in (("dct_k100", 100), ("kappa1e4", 1e4),
                                ("kappa1e8", 1e8)):
            values = spectrum_values(64, kind)
            self.assertTrue(np.all(values[:-1] >= values[1:]))
            self.assertAlmostEqual(values[0] / values[-1], condition, delta=condition * 1e-12)

    def test_clustered_spectrum_contains_repeated_levels(self):
        values = spectrum_values(64, "clustered")
        self.assertEqual(len(np.unique(values)), 8)
        self.assertAlmostEqual(values[0] / values[-1], 1e8, delta=1e-5)

    def test_dct_basis_columns_are_orthonormal(self):
        q = dct_basis(24, 12, np.random.default_rng(7))
        np.testing.assert_allclose(q.T @ q, np.eye(12), atol=2e-14, rtol=0)

    def test_synthetic_spectrum_matrix_shape_and_repeatability(self):
        a = make_matrix(24, 16, "kappa1e4", 99)
        b = make_matrix(24, 16, "kappa1e4", 99)
        self.assertEqual(a.shape, (24, 16))
        self.assertEqual(a.dtype, np.float32)
        np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
