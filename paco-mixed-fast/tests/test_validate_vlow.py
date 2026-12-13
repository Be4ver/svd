import sys
import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
import scipy.linalg as la

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validate_mixed import verify


class VlowValidationTest(unittest.TestCase):
    def test_tall_thin_u_and_inverse_row_map_pass_strict_gate(self):
        rng = np.random.default_rng(812)
        m, n = 9, 6
        u = la.qr(rng.standard_normal((m, n)), mode="economic")[0]
        v = la.qr(rng.standard_normal((n, n)), mode="economic")[0]
        sigma = np.linspace(3.0, 0.5, n)
        vt = v.T
        a = (u * sigma) @ vt
        brot = (u * sigma) @ vt
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            sigma.astype(np.float32).tofile(output / "sigma.bin")
            vt.astype(np.float32).tofile(output / "Vt.bin")
            u.astype(np.float32).tofile(output / "Q.bin")
            brot.astype(np.float32).tofile(output / "B_rot.bin")
            np.arange(n, dtype=np.int32).tofile(output / "Q_order.bin")
            (output / "metrics.json").write_text(json.dumps({
                "precision": "mixed-toms25", "qr1_precision": "fp16"}))
            metrics = verify(a.astype(np.float32), output,
                             np.linalg.svd(a, compute_uv=False), limit=1e-5)
        self.assertLess(metrics["rel_s"], 1e-5)
        self.assertLess(metrics["recon"], 1e-5)
        self.assertLess(metrics["orth_u"], 1e-5)
        self.assertLess(metrics["orth_v"], 1e-5)

    def test_square_legacy_q_is_not_mistaken_for_thin_u(self):
        rng = np.random.default_rng(913)
        n = 7
        u = la.qr(rng.standard_normal((n, n)))[0]
        v = la.qr(rng.standard_normal((n, n)))[0]
        sigma = np.linspace(2.0, 0.4, n)
        vt = v.T
        a = (u * sigma) @ vt
        q_legacy = u.T
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            sigma.astype(np.float32).tofile(output / "sigma.bin")
            vt.astype(np.float32).tofile(output / "Vt.bin")
            q_legacy.astype(np.float32).tofile(output / "Q.bin")
            (q_legacy @ a).astype(np.float32).tofile(output / "B_rot.bin")
            np.arange(n, dtype=np.int32).tofile(output / "Q_order.bin")
            metrics = verify(a.astype(np.float32), output,
                             np.linalg.svd(a, compute_uv=False), limit=1e-5)
            # Historical mixed-auto also records precision=mixed-toms25,
            # but its public Q is still the accumulated transposed factor.
            (output / "metrics.json").write_text(json.dumps({
                "precision": "mixed-toms25", "requested_precision": "mixed-auto"}))
            metrics = verify(a.astype(np.float32), output,
                             np.linalg.svd(a, compute_uv=False), limit=1e-5)
        self.assertLess(metrics["recon"], 1e-5)
        self.assertLess(metrics["qa_b_rot"], 1e-5)


if __name__ == "__main__":
    unittest.main()
